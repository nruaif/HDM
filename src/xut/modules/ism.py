"""
Improved Training Technique for Shortcut Models (iSM, arXiv:2510.21250v1 / NeurIPS 2025)
adapted to HDM's Rectified Flow convention (`t = 1` pure noise, `t = 0` clean data).

Implements all four core components of iSM:
  1. Intrinsic Guidance + Interval Guidance (Sec. 3, Eqs. 7-12):
     - Explicit step size `d` and guidance scale `w in [0, w_max]` (step 0.25) via AdaLN-Zero.
     - Interval guidance disables CFG at high noise `t > 1 - t_interval` (default `t > 0.7`,
       corresponding to paper's `t_paper < 0.3`).
     - Unified objective `L_total = alpha * L_velocity + beta * L_guidance + gamma * L_consistency`.
  2. Multi-Level Wavelet Loss (Sec. 4 & Algorithm 1):
     - Pure-PyTorch recursive 2D Haar DWT packet decomposition for `L = 5` levels.
     - Defaults to scale-matched Pseudo-Huber distance so the loss genuinely breaks Parseval's
       orthogonal invariance (which makes plain L2 invariant to orthogonal Haar DWT) and focuses
       gradients on sparse high-frequency details; also supports `l1`, `mse_hf`, and literal `mse`.
  3. Scaling Optimal Transport (sOT, Sec. 5):
     - Pools `K` mini-batches (`K * M` samples) of uniform square crops, computes GPU pairwise
       squared L2 cost via `torch.cdist`, solves exact linear sum assignment (`scipy`), and splits
       the OT-matched `(x0, eps)` pairs back into `K` mini-batches.
  4. Twin EMA (Sec. 6):
     - Fast target EMA `ema_target` (`decay = 0.95`) for `s_guidance` & `s_consistency` targets.
     - Slow inference EMA `ema_infer` (`decay = 0.9999`, FP32) for evaluation & checkpointing.
"""

from __future__ import annotations

import contextlib
import copy
import math
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
except ImportError:
    _scipy_lsa = None


# ---------------------------------------------------------------------------
# 1. Pure-PyTorch Orthonormal 2D Haar DWT & Multi-Level Wavelet Loss (Alg. 1)
# ---------------------------------------------------------------------------
def haar_dwt2d(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Orthonormal 1-level 2D Haar DWT: `[B, C, H, W]` -> `(LL, LH, HL, HH)` `[B, C, H/2, W/2]`."""
    h, w = x.shape[-2], x.shape[-1]
    pad_h = h & 1
    pad_w = w & 1
    if pad_h or pad_w:
        mode = "reflect" if (h > 1 and w > 1) else "replicate"
        x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]
    xll = 0.5 * (x00 + x01 + x10 + x11)
    xlh = 0.5 * (x00 + x01 - x10 - x11)
    xhl = 0.5 * (x00 - x01 + x10 - x11)
    xhh = 0.5 * (x00 - x01 - x10 + x11)
    return xll, xlh, xhl, xhh


def haar_idwt2d(
    xll: torch.Tensor,
    xlh: torch.Tensor,
    xhl: torch.Tensor,
    xhh: torch.Tensor,
) -> torch.Tensor:
    """Exact inverse of `haar_dwt2d`: 4 subbands `[B, C, H/2, W/2]` -> `[B, C, H, W]`."""
    b, c, h2, w2 = xll.shape
    out = xll.new_empty(b, c, h2 * 2, w2 * 2)
    out[:, :, 0::2, 0::2] = 0.5 * (xll + xlh + xhl + xhh)
    out[:, :, 0::2, 1::2] = 0.5 * (xll + xlh - xhl - xhh)
    out[:, :, 1::2, 0::2] = 0.5 * (xll - xlh + xhl - xhh)
    out[:, :, 1::2, 1::2] = 0.5 * (xll - xlh - xhl + xhh)
    return out


class MultiLevelWaveletLoss(nn.Module):
    """
    Algorithm 1 of iSM (arXiv:2510.21250v1): recursive L-level concatenated 2D Haar DWT loss.

    Note on Parseval's Theorem:
      For an orthonormal Haar DWT `H` (`H^T H = I`), pure L2 satisfies `MSE(H(a), H(b)) == MSE(a, b)`
      exactly at every level. Using `diff_type="pseudo_huber"` (scale-matched `2c*(sqrt(e^2+c^2)-c)`,
      which equals `e^2` for small residuals and `2c|e|` for large/edge residuals), `"l1"`, or
      `"mse_hf"` breaks orthogonal invariance so recursive wavelet levels genuinely boost
      high-frequency details. `"mse"` reproduces literal Algorithm 1 for ablations.
    """

    def __init__(
        self,
        num_levels: int = 5,
        diff_type: str = "pseudo_huber",
        huber_c: float = 0.5,
        hf_weight: float = 1.5,
    ):
        super().__init__()
        if diff_type not in ("pseudo_huber", "l1", "mse_hf", "mse"):
            raise ValueError(f"Unsupported diff_type: {diff_type}")
        self.num_levels = int(num_levels)
        self.diff_type = diff_type
        self.huber_c = float(huber_c)
        self.hf_weight = float(hf_weight)

    def _diff(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        if self.diff_type == "pseudo_huber":
            c = self.huber_c
            return (2.0 * c) * (torch.sqrt(diff.square() + (c * c)) - c)
        if self.diff_type == "l1":
            return diff.abs()
        return diff.square()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_f = pred.float()
        tgt_f = target.float()
        total = self._diff(pred_f, tgt_f).mean()
        if self.num_levels <= 0:
            return total

        pred_curr = pred_f
        tgt_curr = tgt_f
        levels_done = 0
        for _ in range(self.num_levels):
            if pred_curr.shape[-2] < 2 or pred_curr.shape[-1] < 2:
                break
            p_ll, p_lh, p_hl, p_hh = haar_dwt2d(pred_curr)
            t_ll, t_lh, t_hl, t_hh = haar_dwt2d(tgt_curr)
            pred_bands = torch.cat([p_ll, p_lh, p_hl, p_hh], dim=1)
            tgt_bands = torch.cat([t_ll, t_lh, t_hl, t_hh], dim=1)

            if self.diff_type == "mse_hf":
                # Weight high-frequency detail bands (LH, HL, HH) relative to LL, normalized to mean 1.0
                c_sub = p_ll.shape[1]
                sq = (pred_bands - tgt_bands).square()
                ll_loss = sq[:, :c_sub].mean()
                hf_loss = sq[:, c_sub:].mean()
                norm = 1.0 + 3.0 * self.hf_weight
                total = total + (ll_loss + 3.0 * self.hf_weight * hf_loss) / norm
            else:
                total = total + self._diff(pred_bands, tgt_bands).mean()

            pred_curr = pred_bands
            tgt_curr = tgt_bands
            levels_done += 1

        return total / float(levels_done + 1)


# ---------------------------------------------------------------------------
# 2. Scaling Optimal Transport (sOT, Sec. 5)
# ---------------------------------------------------------------------------
def _greedy_sinkhorn_assignment(cost: torch.Tensor, n_iters: int = 20) -> torch.Tensor:
    """Fallback bijection solver when `scipy` is unavailable (log-domain Sinkhorn + greedy match)."""
    n = cost.shape[0]
    scale = cost.std().clamp_min(1e-6)
    log_p = -cost / (0.1 * scale)
    for _ in range(n_iters):
        log_p = log_p - torch.logsumexp(log_p, dim=1, keepdim=True)
        log_p = log_p - torch.logsumexp(log_p, dim=0, keepdim=True)
    # Greedy bijection by descending transport mass
    scores = log_p.detach().cpu()
    used_cols = torch.zeros(n, dtype=torch.bool)
    col_for_row = torch.empty(n, dtype=torch.long)
    # Process rows in order of highest peak confidence
    row_order = scores.max(dim=1).values.argsort(descending=True)
    for r in row_order.tolist():
        row_s = scores[r].masked_fill(used_cols, -1e9)
        c = int(row_s.argmax().item())
        used_cols[c] = True
        col_for_row[r] = c
    return col_for_row


@torch.no_grad()
def solve_ot_noise_pairing(
    x0: torch.Tensor,
    noise: torch.Tensor | None = None,
    use_scipy: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Compute exact mini-batch / sOT pairing between Gaussian noise `eps` and clean latents `x0`
    minimizing mean squared L2 transport distance `sum_i ||eps_pi(i) - x0_i||_2^2`.

    Args:
        x0: Clean latents `[N, C, H, W]` (e.g. `N = K * M` pooled batches).
        noise: Optional pre-sampled Gaussian noise `[N, C, H, W]`. Drawn fresh if None.

    Returns:
        `eps_matched [N, C, H, W]` aligned 1:1 with `x0`, plus diagnostic stats dict.
    """
    n = x0.shape[0]
    if noise is None:
        noise = torch.randn_like(x0, dtype=torch.float32)
    else:
        noise = noise.to(device=x0.device, dtype=torch.float32)

    if n <= 1:
        return noise, {"rand_l2": 0.0, "ot_l2": 0.0, "ot_gain_pct": 0.0}

    x0_f = x0.to(dtype=torch.float32)
    flat_dim = float(x0_f[0].numel())
    x0_flat = x0_f.reshape(n, -1)
    eps_flat = noise.reshape(n, -1)

    # Exact squared Euclidean cost normalized per element (O(1) scale, ~0.8ms on GPU for N=512)
    cost = torch.cdist(eps_flat, x0_flat, p=2.0).square() / flat_dim
    rand_l2 = float(cost.diagonal().mean().item())

    if use_scipy and _scipy_lsa is not None:
        cost_np = cost.detach().cpu().numpy()
        row_ind, col_ind = _scipy_lsa(cost_np)
        row_t = torch.as_tensor(row_ind, dtype=torch.long, device=noise.device)
        col_t = torch.as_tensor(col_ind, dtype=torch.long, device=noise.device)
        # We want eps_matched[j] = eps[row] where col_ind assigns row -> col=j
        eps_matched = torch.empty_like(noise)
        eps_matched[col_t] = noise[row_t]
        ot_l2 = float(cost_np[row_ind, col_ind].mean())
    else:
        col_t = _greedy_sinkhorn_assignment(cost).to(device=noise.device)
        row_t = torch.arange(n, dtype=torch.long, device=noise.device)
        eps_matched = torch.empty_like(noise)
        eps_matched[col_t] = noise[row_t]
        ot_l2 = float(cost[row_t, col_t].mean().item())

    gain_pct = 100.0 * (rand_l2 - ot_l2) / max(rand_l2, 1e-8)
    return eps_matched, {"rand_l2": rand_l2, "ot_l2": ot_l2, "ot_gain_pct": gain_pct}


# ---------------------------------------------------------------------------
# 3. Twin EMA (Sec. 6): Fast Target EMA (0.95) + Slow Inference EMA (0.9999)
# ---------------------------------------------------------------------------
def _strip_orig_mod(name: str) -> str:
    if name.startswith("model."):
        name = name[len("model."):]
    if name.startswith("xudit."):
        name = name[len("xudit."):]
    return name.replace("._orig_mod.", ".").removeprefix("_orig_mod.")


def clean_model_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {_strip_orig_mod(k): v for k, v in sd.items()}


class TwinEMA:
    """
    Maintains two distinct EMA parameter sets (iSM Sec. 6, Table 6):
      - `ema_target` (`decay = 0.95`): live GPU `nn.Module` copy used on every training step
        to compute `s_guidance` and `s_consistency` targets with low temporal lag.
      - `ema_infer` (`decay = 0.9999`): FP32 shadow parameter dictionary used exclusively for
        validation and inference checkpoints without allocating a 3rd live model in VRAM.
    """

    def __init__(
        self,
        online_model: nn.Module,
        target_decay: float = 0.95,
        infer_decay: float = 0.9999,
        infer_on_cpu: bool = False,
        warmup_ramp: bool = True,
    ):
        self.target_decay = float(target_decay)
        self.infer_decay = float(infer_decay)
        self.infer_on_cpu = bool(infer_on_cpu)
        self.warmup_ramp = bool(warmup_ramp)

        # Build live uncompiled target clone in FP32 on online_model's device
        device = next(online_model.parameters()).device
        self.ema_target: nn.Module = copy.deepcopy(online_model)
        self.ema_target.to(device=device, dtype=torch.float32).eval().requires_grad_(False)

        # Map canonical parameter names -> tensors for fast synchronized updates
        self._target_named: dict[str, torch.Tensor] = {
            _strip_orig_mod(k): p for k, p in self.ema_target.named_parameters()
        }
        infer_dev = torch.device("cpu") if self.infer_on_cpu else device
        self.infer_shadow: dict[str, torch.Tensor] = {
            k: p.detach().to(device=infer_dev, dtype=torch.float32).clone()
            for k, p in self._target_named.items()
        }

    def compile_target_blocks(self, mode: str = "default", dynamic: bool = True):
        """Optionally compile `ema_target` transformer blocks for faster teacher target eval."""
        if hasattr(self.ema_target, "compile_blocks"):
            self.ema_target.compile_blocks(mode=mode, dynamic=dynamic)
            self._target_named = {
                _strip_orig_mod(k): p for k, p in self.ema_target.named_parameters()
            }

    @torch.no_grad()
    def sync_from_online(self, online_model: nn.Module, sync_infer: bool = False):
        """Hard-copy online parameters into `ema_target` (and optionally `ema_infer`)."""
        online_named = {_strip_orig_mod(k): p for k, p in online_model.named_parameters()}
        for k, tgt_p in self._target_named.items():
            src = online_named[k].detach()
            tgt_p.copy_(src.to(device=tgt_p.device, dtype=tgt_p.dtype))
            if sync_infer:
                inf_p = self.infer_shadow[k]
                inf_p.copy_(src.to(device=inf_p.device, dtype=inf_p.dtype))

    @torch.no_grad()
    def update(self, online_model: nn.Module, step: int):
        """Update both `ema_target` (fast) and `ema_infer` (slow) from `online_model`."""
        if self.warmup_ramp and step >= 0:
            d_tgt = min(self.target_decay, (1.0 + step) / (10.0 + step))
            d_inf = min(self.infer_decay, 1.0 - 1.0 / (10.0 + step))
        else:
            d_tgt = self.target_decay
            d_inf = self.infer_decay

        w_tgt = 1.0 - d_tgt
        w_inf = 1.0 - d_inf
        online_named = {_strip_orig_mod(k): p for k, p in online_model.named_parameters()}

        # Fast vectorized _foreach_lerp_ for GPU tensors
        tgt_dst: list[torch.Tensor] = []
        tgt_src: list[torch.Tensor] = []
        inf_dst: list[torch.Tensor] = []
        inf_src: list[torch.Tensor] = []

        for k, tgt_p in self._target_named.items():
            src_p = online_named[k].detach()
            if src_p.dtype == tgt_p.dtype and src_p.device == tgt_p.device:
                tgt_dst.append(tgt_p)
                tgt_src.append(src_p)
            else:
                tgt_p.lerp_(src_p.to(device=tgt_p.device, dtype=tgt_p.dtype), w_tgt)

            inf_p = self.infer_shadow[k]
            if not self.infer_on_cpu and src_p.dtype == inf_p.dtype and src_p.device == inf_p.device:
                inf_dst.append(inf_p)
                inf_src.append(src_p)
            else:
                inf_p.lerp_(src_p.to(device=inf_p.device, dtype=inf_p.dtype), w_inf)

        if tgt_dst:
            torch._foreach_lerp_(tgt_dst, tgt_src, w_tgt)
        if inf_dst:
            torch._foreach_lerp_(inf_dst, inf_src, w_inf)

    @contextlib.contextmanager
    def eval_infer_model(self) -> Iterator[nn.Module]:
        """
        Temporarily swap `ema_infer` weights into `ema_target` for evaluation, then restore
        `ema_target` cleanly. Zero extra model memory!
        """
        backup: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for k, tgt_p in self._target_named.items():
                backup[k] = tgt_p.detach().clone()
                tgt_p.copy_(self.infer_shadow[k].to(device=tgt_p.device, dtype=tgt_p.dtype))
        try:
            self.ema_target.eval()
            yield self.ema_target
        finally:
            with torch.no_grad():
                for k, tgt_p in self._target_named.items():
                    tgt_p.copy_(backup[k])

    def state_dict_target(self) -> dict[str, torch.Tensor]:
        return clean_model_state_dict(self.ema_target.state_dict())

    def state_dict_infer(self) -> dict[str, torch.Tensor]:
        # Include non-parameter buffers (e.g. AxialRoPE / TimestepEmbedding freqs) from ema_target
        sd = clean_model_state_dict(self.ema_target.state_dict())
        for k, v in self.infer_shadow.items():
            sd[k] = v.detach().cpu()
        return sd

    @torch.no_grad()
    def load_target_state_dict(self, sd: dict[str, torch.Tensor], strict: bool = False):
        clean_sd = clean_model_state_dict(sd)
        for k, tgt_p in self._target_named.items():
            if k in clean_sd:
                tgt_p.copy_(clean_sd[k].to(device=tgt_p.device, dtype=tgt_p.dtype))
            elif strict:
                raise KeyError(f"Missing target EMA key: {k}")

    @torch.no_grad()
    def load_infer_state_dict(self, sd: dict[str, torch.Tensor], strict: bool = False):
        clean_sd = clean_model_state_dict(sd)
        for k, inf_p in self.infer_shadow.items():
            if k in clean_sd:
                inf_p.copy_(clean_sd[k].to(device=inf_p.device, dtype=inf_p.dtype))
            elif strict:
                raise KeyError(f"Missing infer EMA key: {k}")


# ---------------------------------------------------------------------------
# 4. iSM Batch Construction, Target Computation, and 1-to-Many Step Sampler
# ---------------------------------------------------------------------------
def _sample_discrete_w(
    n: int,
    w_max: float,
    w_step: float,
    device: torch.device,
    include_zero: bool = True,
) -> torch.Tensor:
    """Sample discrete CFG scale `w` in `{0, w_step, ..., w_max}` (or `{w_step, ..., w_max}`)."""
    n_steps = max(1, int(round(w_max / w_step)))
    low = 0 if include_zero else 1
    idx = torch.randint(low, n_steps + 1, (n,), device=device)
    return idx.to(torch.float32) * w_step


def _sample_consistency_dt_and_t(
    n: int,
    base_steps: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample dyadic target step sizes `two_d in {1/N, 2/N, ..., 1/2, 1}` (HDM convention:
    `t = 1` noise -> `t = 0` data), half-step `d = two_d / 2`, conditioning `d_in` (`0` when
    `two_d == 1/N`, else `d`), and exact grid timesteps `t = m * two_d in [two_d, 1]`.
    """
    max_pow = int(round(math.log2(base_steps)))
    assert (1 << max_pow) == base_steps, f"base_steps must be power of 2, got {base_steps}"
    # k in {0, 1, ..., max_pow} -> two_d = 2^(-k) in {1, 1/2, ..., 1/base_steps}
    k = torch.randint(0, max_pow + 1, (n,), device=device)
    two_d = torch.pow(2.0, -k.to(torch.float32))
    d = 0.5 * two_d
    min_two_d = 1.0 / float(base_steps)
    d_in = torch.where(two_d <= min_two_d + 1e-7, torch.zeros_like(d), d)

    # Number of grid cells = 1 / two_d = 2^k; m in {1, ..., 2^k} -> t = m * two_d in [two_d, 1.0]
    num_cells = torch.pow(2.0, k.to(torch.float32))
    u = torch.rand(n, device=device, dtype=torch.float32)
    m = torch.floor(u * num_cells) + 1.0
    t = (m * two_d).clamp(max=1.0)
    return two_d, d, d_in, t


def compute_ism_batch_step(
    online_model: nn.Module,
    ema_target: nn.Module,
    wavelet_loss_fn: MultiLevelWaveletLoss,
    x0: torch.Tensor,
    eps: torch.Tensor,
    ctx_cond: torch.Tensor,
    ctx_null: torch.Tensor,
    pos_map: torch.Tensor,
    log_ar: torch.Tensor,
    amp_dtype: torch.dtype,
    *,
    enable_consistency: bool = True,
    consistency_ratio: float = 0.25,
    guidance_ratio: float = 0.25,
    cond_drop_prob: float = 0.10,
    w_max: float = 3.5,
    w_step: float = 0.25,
    t_interval: float = 0.3,
    base_steps: int = 128,
    t_sampling: str = "uniform",
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Execute one unified static-shape iSM forward & loss computation on a square-cropped batch!

    Partitions batch `B` into up to 3 disjoint slices:
      - `vel` (`~50%` or `~75%` when consistency warmup off): `L_velocity` (`d=0, w=0`, 10% null drop)
      - `guid` (`~25%`): `L_guidance` (`d=0, w > 0`, Eq. 9 + Interval Guidance Eq. 12: `w=0` for `t > 1 - t_interval`)
      - `cons` (`~25%` when `enable_consistency`): `L_consistency` (`2d` vs 2 half-steps of `d` via `ema_target`, Eq. 10)

    All 3 slices share the exact same square latent shape `[B, C, H, W]` and execute in ONE
    single student forward pass!
    """
    device = x0.device
    b = x0.shape[0]
    x0_f = x0.float()
    eps_f = eps.float()

    # Determine slice sizes cleanly for any batch size >= 2
    if enable_consistency and b >= 4:
        b_cons = max(1, int(round(b * consistency_ratio)))
    else:
        b_cons = 0
    if b >= 2:
        b_guid = max(1, int(round(b * guidance_ratio)))
    else:
        b_guid = 0
    b_vel = b - b_guid - b_cons
    if b_vel < 1:
        b_vel = 1
        b_guid = max(0, b - b_vel - b_cons)

    s_vel = slice(0, b_vel)
    s_guid = slice(b_vel, b_vel + b_guid)
    s_cons = slice(b_vel + b_guid, b)

    # Expand null context to match any slice batch size cleanly
    # ctx_null: [1, L_txt, D] -> broadcastable to [k, L_txt, D] (pad/slice seq dim to match ctx_cond)
    l_txt = ctx_cond.shape[1]
    ctx_null_cast = ctx_null.to(device=ctx_cond.device, dtype=ctx_cond.dtype)
    if ctx_null_cast.shape[1] < l_txt:
        ctx_null_aligned = F.pad(ctx_null_cast, (0, 0, 0, l_txt - ctx_null_cast.shape[1]))
    else:
        ctx_null_aligned = ctx_null_cast[:, :l_txt]

    def _sample_emp_t(n: int) -> torch.Tensor:
        if t_sampling == "logit_normal":
            return torch.sigmoid(torch.randn(n, device=device, dtype=torch.float32))
        return torch.rand(n, device=device, dtype=torch.float32)

    # --- Build per-slice inputs (x_t, t, d, w, ctx) and stop-grad targets ---
    t_all = torch.empty(b, device=device, dtype=torch.float32)
    d_all = torch.zeros(b, device=device, dtype=torch.float32)
    w_all = torch.zeros(b, device=device, dtype=torch.float32)
    ctx_student = ctx_cond.clone()
    target_all = torch.empty_like(x0_f)

    # 1) Velocity slice (Eq. 7): d=0, w=0, stochastic 10% caption dropout -> null context (0 CPU sync)
    t_vel = _sample_emp_t(b_vel)
    t_all[s_vel] = t_vel
    drop_mask = (torch.rand(b_vel, device=device) < cond_drop_prob).view(b_vel, 1, 1)
    ctx_student[s_vel] = torch.where(drop_mask, ctx_null_aligned.expand(b_vel, -1, -1), ctx_student[s_vel])
    target_all[s_vel] = eps_f[s_vel] - x0_f[s_vel]

    # 2) Intrinsic Guidance slice (Eq. 9 & Eq. 12 Interval Guidance)
    if b_guid > 0:
        t_guid = _sample_emp_t(b_guid)
        w_guid = _sample_discrete_w(b_guid, w_max=w_max, w_step=w_step, device=device, include_zero=False)
        t_all[s_guid] = t_guid
        w_all[s_guid] = w_guid

        x_t_guid = t_guid.view(-1, 1, 1, 1) * eps_f[s_guid] + (1.0 - t_guid.view(-1, 1, 1, 1)) * x0_f[s_guid]
        v_guid = eps_f[s_guid] - x0_f[s_guid]

        # HDM interval guidance: t = 1 is noise, t = 0 is data -> active when t <= 1 - t_interval
        t_active_max = 1.0 - t_interval
        active = t_guid <= t_active_max
        target_guid = v_guid
        if active.any():
            act_idx = active.nonzero(as_tuple=False).squeeze(-1)
            n_act = act_idx.numel()
            x_act = x_t_guid[act_idx]
            t_act = t_guid[act_idx]
            pos_act = pos_map[s_guid][act_idx]
            ar_act = log_ar[s_guid][act_idx]
            c_act = ctx_cond[s_guid][act_idx]
            u_act = ctx_null_aligned.expand(n_act, -1, -1)

            z0 = torch.zeros(n_act * 2, device=device, dtype=amp_dtype)
            with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                s_both = ema_target(
                    torch.cat([x_act, x_act], dim=0).to(amp_dtype),
                    torch.cat([t_act, t_act], dim=0).to(amp_dtype),
                    ctx=torch.cat([c_act, u_act], dim=0),
                    pos_map=torch.cat([pos_act, pos_act], dim=0),
                    addon_info=torch.cat([ar_act, ar_act], dim=0),
                    tread_rate=0.0,
                    d=z0,
                    w=z0,
                ).float()
            s_c, s_u = s_both.chunk(2, dim=0)
            s_guidance = s_c - s_u  # stop-grad via torch.no_grad()
            w_act = w_guid[act_idx].view(-1, 1, 1, 1)
            target_guid = target_guid.clone()
            target_guid[act_idx] = v_guid[act_idx] + w_act * s_guidance
        target_all[s_guid] = target_guid

    # 3) Guided Self-Consistency slice (Eq. 10)
    if b_cons > 0:
        two_d, d_half, d_in, t_cons = _sample_consistency_dt_and_t(b_cons, base_steps=base_steps, device=device)
        w_cons = _sample_discrete_w(b_cons, w_max=w_max, w_step=w_step, device=device, include_zero=True)
        t_all[s_cons] = t_cons
        d_all[s_cons] = two_d
        w_all[s_cons] = w_cons

        x_t_cons = t_cons.view(-1, 1, 1, 1) * eps_f[s_cons] + (1.0 - t_cons.view(-1, 1, 1, 1)) * x0_f[s_cons]
        c_cons = ctx_cond[s_cons]
        pos_cons = pos_map[s_cons]
        ar_cons = log_ar[s_cons]

        with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            s1 = ema_target(
                x_t_cons.to(amp_dtype),
                t_cons.to(amp_dtype),
                ctx=c_cons,
                pos_map=pos_cons,
                addon_info=ar_cons,
                tread_rate=0.0,
                d=d_in.to(amp_dtype),
                w=w_cons.to(amp_dtype),
            ).float()
            x_mid = x_t_cons - d_half.view(-1, 1, 1, 1) * s1
            t_mid = (t_cons - d_half).clamp(min=0.0)
            s2 = ema_target(
                x_mid.to(amp_dtype),
                t_mid.to(amp_dtype),
                ctx=c_cons,
                pos_map=pos_cons,
                addon_info=ar_cons,
                tread_rate=0.0,
                d=d_in.to(amp_dtype),
                w=w_cons.to(amp_dtype),
            ).float()
        target_all[s_cons] = 0.5 * (s1 + s2)

    # Construct full x_t and run ONE unified static-shape student forward pass
    x_t_all = t_all.view(-1, 1, 1, 1) * eps_f + (1.0 - t_all.view(-1, 1, 1, 1)) * x0_f
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        pred_all = online_model(
            x_t_all.to(amp_dtype),
            t_all.to(amp_dtype),
            ctx=ctx_student,
            pos_map=pos_map,
            addon_info=log_ar,
            d=d_all.to(amp_dtype),
            w=w_all.to(amp_dtype),
        )

    l_vel = wavelet_loss_fn(pred_all[s_vel], target_all[s_vel])
    total_loss = alpha * l_vel
    zero = l_vel.new_zeros(())

    if b_guid > 0:
        l_guid = wavelet_loss_fn(pred_all[s_guid], target_all[s_guid])
        total_loss = total_loss + beta * l_guid
    else:
        l_guid = zero

    if b_cons > 0:
        l_cons = wavelet_loss_fn(pred_all[s_cons], target_all[s_cons])
        total_loss = total_loss + gamma * l_cons
    else:
        l_cons = zero

    metrics = {
        "loss": total_loss.detach(),
        "l_vel": l_vel.detach(),
        "l_guid": l_guid.detach(),
        "l_cons": l_cons.detach(),
    }
    return total_loss, metrics


@torch.no_grad()
def sample_ism_euler(
    model: nn.Module,
    z: torch.Tensor,
    ctx: torch.Tensor,
    pos_map: torch.Tensor,
    log_ar: torch.Tensor,
    *,
    num_steps: int = 4,
    w: float = 2.5,
    base_steps: int = 128,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """
    1-to-many step Intrinsic-Guidance iSM sampler (1 NFE per step, ~50% faster than CFG!).

    Starts from `z ~ N(0, I)` at `t = 1.0` and integrates down to `t = 0.0` in `num_steps`
    uniform steps of size `dt = 1.0 / num_steps`.
    """
    device = z.device
    b = z.shape[0]
    x = z.float().clone()
    dt = 1.0 / float(num_steps)
    d_val = 0.0 if num_steps >= base_steps else dt
    d_tensor = torch.full((b,), d_val, device=device, dtype=amp_dtype)
    w_tensor = torch.full((b,), float(w), device=device, dtype=amp_dtype)

    t_val = 1.0
    for _ in range(num_steps):
        t_tensor = torch.full((b,), t_val, device=device, dtype=amp_dtype)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            v = model(
                x.to(amp_dtype),
                t_tensor,
                ctx=ctx,
                pos_map=pos_map,
                addon_info=log_ar,
                tread_rate=0.0,
                d=d_tensor,
                w=w_tensor,
            ).float()
        x = x - dt * v
        t_val -= dt
    return x
