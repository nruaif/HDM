#!/usr/bin/env python3
"""
HDM-LatentMoE (3B-A300M) Training Script:
  - LatentMoE DiT-3B-A300M (arXiv:2601.18089): 24 LatentMoE blocks, d=1024, ell=512,
    128 routed experts (top_k=6, m=576) + 1 full-width shared expert (m_s=512), AdaLN-Single
  - FLUX.2 VAE 128ch p=1 BN-normalized precached latents (~250 GB cache)
  - HDM Shifted Square Crop (`pos_map` + `log_ar`) + 2D Axial RoPE
  - 3-scale Qwen3-0.6B Text Embeddings (`te_layers="10,19,28"`, 3072 -> 1024)
  - Hybrid PyTorch `torch.optim.Muon` (2D matrices + batched 3D expert Muon) + `AdamW`
    with Moonlight RMS-aligned LR scaling (`0.2 * sqrt(max(out, in))`)
  - Auxiliary-loss-free FP32 load-balancing bias (`gamma=1e-3`, decayed final 10%)
  - Multi-GPU DDP (`torchrun --nproc_per_node=2`), 24-step Euler CFG validation, W&B & auto-resume.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2
from PIL import Image
from safetensors.torch import load_file
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from xut.modules.axial_rope import make_axial_pos  # noqa: E402
from xut.modules.latent_moe_hdm import LatentMoEConfig, LatentMoEHDM  # noqa: E402
from xut.train_helpers import (  # noqa: E402
    VAL_NEG_PROMPT,
    MultiLayerTextEncoder,
    atomic_save_safetensors,
    cast_state_dict_floating,
    load_val_prompts,
    normalize_anima_caption,
    parse_te_layers,
    prune_old_checkpoints,
    shifted_square_crop_latent,
)


def parse_args():
    p = argparse.ArgumentParser(description="Train HDM-LatentMoE-3B-A300M on FLUX.2 precached latents.")
    p.add_argument("--cache_dir", type=str, required=True, help="Directory with shard_XXXXX.safetensors + .meta.json")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--flux2_repo", type=str, default="black-forest-labs/FLUX.2-dev")
    p.add_argument("--te_repo", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--te_layers", type=str, default="10,19,28")
    p.add_argument("--max_txt_len", type=int, default=128)
    p.add_argument("--crop_lat_size", type=int, default=16, help="16 for 256px, 32 for 512px")
    p.add_argument("--hf_token", type=str, default=None)

    # Optimization: Hybrid Muon + AdamW
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--batch_size", type=int, default=64, help="Per-GPU batch size")
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--muon_lr", type=float, default=3e-4, help="Base LR for Muon (scaled by 0.2*sqrt(max(out,in)))")
    p.add_argument("--adamw_lr", type=float, default=3e-4, help="LR for 1D/AdaLN/out_proj AdamW params")
    p.add_argument("--router_lr", type=float, default=1e-4, help="Lower LR for FP32 router weights")
    p.add_argument("--expert_lr_mult", type=float, default=1.0, help="Optional multiplier for routed expert Muon LR")
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--muon_wd", type=float, default=0.01)
    p.add_argument("--warmup_steps", type=int, default=2000)
    p.add_argument("--lr_schedule", type=str, default="cosine", choices=["cosine", "constant"])
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--timestep_schedule", type=str, default="logit_normal", choices=["logit_normal", "moss"])
    p.add_argument("--val_shift", type=float, default=1.0, help="Inference Euler timestep shift (3.0 for MOSS-Image)")
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--bias_gamma", type=float, default=1e-3, help="Aux-loss-free expert_bias update rate")
    p.add_argument("--logit_qb", action="store_true", help="Use Logit-Space Quantile Balancing with asymmetric load slack")
    p.add_argument("--qb_low_mult", type=float, default=0.8, help="Lower load bound multiplier for QB slack")
    p.add_argument("--qb_high_mult", type=float, default=1.6, help="Upper load bound multiplier for QB slack")
    p.add_argument("--qb_alpha", type=float, default=0.1, help="Moving QB EMA smoothing rate")
    p.add_argument("--reset_expert_bias", action="store_true", help="Reset loaded expert_bias to 0 (e.g. when hot-switching from sigmoid to logit QB)")
    p.add_argument("--tread_rate", type=float, default=0.0, help="TREAD visual token drop rate across middle blocks (e.g. 0.5)")
    p.add_argument("--tread_start", type=int, default=2)
    p.add_argument("--tread_end", type=int, default=22)
    p.add_argument("--top_k", type=int, default=6, help="Number of active routed experts per token")
    p.add_argument("--fp8_moe", action="store_true", help="Use dynamic per-tensor FP8 Triton Grouped GEMM for routed experts")
    p.add_argument("--edm2_mp", action="store_true", help="EDM2 magnitude-preserving mode: input/post RMSNorm, mp_sum, mp_silu, and forced weight norm")
    p.add_argument("--patch_forcing", action="store_true", help="Enable Patch Forcing (arXiv:2604.19141): per-patch LTG timesteps + uncertainty head")
    p.add_argument("--pf_std", type=float, default=0.15, help="Target LTG per-patch timestep spread std (0.0 = uniform Flow Matching)")
    p.add_argument("--pf_std_warmup_steps", type=int, default=3000, help="Linear warmup steps from 0 -> pf_std starting from start_step")
    p.add_argument("--pf_unc_weight", type=float, default=0.01, help="Stop-grad Gaussian NLL loss weight for patch uncertainty head")
    p.add_argument("--pf_val_sampler", type=str, default="dual_loop", choices=["euler", "dual_loop"], help="Validation sampler when --patch_forcing is enabled")
    p.add_argument("--cfg_drop_prob", type=float, default=0.1)
    p.add_argument("--tag_dropout", type=float, default=0.1)
    p.add_argument("--ema_decay", type=float, default=0.9999)
    p.add_argument("--ema_start_step", type=int, default=1000)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--compile", action="store_true", help="torch.compile blocks, Qwen3 TE, and Newton-Schulz")
    p.add_argument("--seed", type=int, default=42)

    # Validation & Checkpointing
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--auto_resume", action="store_true")
    p.add_argument("--val_every_mins", type=float, default=30.0)
    p.add_argument("--save_every_mins", type=float, default=30.0)
    p.add_argument("--val_prompts_file", type=str, default="")
    p.add_argument("--val_num_prompts", type=int, default=12)
    p.add_argument("--val_steps", type=int, default=24)
    p.add_argument("--val_cfg", type=float, default=4.0)
    p.add_argument("--val_at_step0", action="store_true")
    p.add_argument("--keep_last_n", type=int, default=3)
    p.add_argument("--save_dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--wandb_project", type=str, default="")
    p.add_argument("--wandb_run_name", type=str, default="")
    return p.parse_args()


# ---------------------------------------------------------------------------
# 1. Newton-Schulz Muon (2D native torch.optim.Muon + Batched 3D Expert Muon)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization (supports 2D [M, N] or batched 3D [E, M, N])."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if G.device.type == "cuda" else G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(G.dtype)


class BatchedExpertMuon(torch.optim.Optimizer):
    """
    DP-Sharded (ZeRO-1) Muon optimizer for packed 3D routed expert weights `[N_experts, out_dim, in_dim]`:
      - Shards the `N_experts` dimension across DP ranks (each GPU runs 5-step Newton-Schulz on only
        `N / world_size` experts and stores only `1 / world_size` of the momentum buffers!), then
        syncs updated expert shards via `all_gather_into_tensor`.
      - Applies Moonlight RMS LR scaling (`0.2 * sqrt(max(out, in))`).
    """

    def __init__(self, params, lr: float = 3e-4, momentum: float = 0.95, weight_decay: float = 0.01, ns_steps: int = 5):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        use_shard = dist.is_initialized() and dist.get_world_size() > 1
        rank = dist.get_rank() if use_shard else 0
        world = dist.get_world_size() if use_shard else 1

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                scale = 0.2 * math.sqrt(max(p.size(-2), p.size(-1)))
                state = self.state[p]

                if use_shard and p.ndim == 3 and (p.size(0) % world == 0):
                    chunk = p.size(0) // world
                    s0, s1 = rank * chunk, (rank + 1) * chunk
                    g_loc = g[s0:s1]
                    p_loc = p.data[s0:s1]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g_loc)
                    buf = state["momentum_buffer"]
                    buf.lerp_(g_loc, 1.0 - beta)
                    upd = g_loc.lerp(buf, beta)
                    orth = _zeropower_via_newtonschulz5(upd, steps=ns_steps)
                    if wd > 0.0:
                        p_loc.mul_(1.0 - lr * wd)
                    p_loc.add_(orth, alpha=-(lr * scale))
                    dist.all_gather_into_tensor(p.data, p_loc.contiguous())
                else:
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.lerp_(g, 1.0 - beta)
                    upd = g.lerp(buf, beta)
                    orth = _zeropower_via_newtonschulz5(upd, steps=ns_steps)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-(lr * scale))
        return loss


def build_hybrid_muon_adamw(model: LatentMoEHDM, args):
    """
    Splits parameters into:
      1. PyTorch `torch.optim.Muon` (with `adjust_lr_fn="match_rms_adamw"`) for all 2D hidden matrices
      2. `BatchedExpertMuon` for packed 3D routed expert tensors `[N, out, in]`
      3. `torch.optim.AdamW` for 1D/AdaLN/router/out_proj/RoPE parameters
    """
    muon_2d = []
    expert_3d = []
    adamw_decay = []
    adamw_nodecay = []
    router_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "router_weight" in name:
            router_params.append(p)
        elif p.ndim == 3 and ("w_gate_up" in name or "w_down_exp" in name):
            expert_3d.append(p)
        elif p.ndim == 2 and not any(k in name for k in ("out_proj", "unc_head", "adaln_single", "rope")):
            muon_2d.append(p)
        elif p.ndim < 2 or "norm" in name or "rope" in name or ("scale_shift_table" in name and not getattr(args, "edm2_mp", False)):
            adamw_nodecay.append(p)
        else:
            adamw_decay.append(p)

    muon_wd = 0.0 if getattr(args, "edm2_mp", False) else args.muon_wd
    optimizers = []

    # 1. PyTorch built-in Muon (or BatchedExpertMuon fallback if torch.optim.Muon is absent)
    if hasattr(torch.optim, "Muon"):
        opt_muon_2d = torch.optim.Muon(
            muon_2d,
            lr=args.muon_lr,
            weight_decay=muon_wd,
            momentum=0.95,
            nesterov=True,
            adjust_lr_fn="match_rms_adamw",
        )
    else:
        opt_muon_2d = BatchedExpertMuon(
            muon_2d, lr=args.muon_lr, momentum=0.95, weight_decay=muon_wd
        )
    optimizers.append(("muon2d", opt_muon_2d, args.muon_lr))

    # 2. Batched 3D Expert Muon
    exp_lr = args.muon_lr * args.expert_lr_mult
    opt_exp_3d = BatchedExpertMuon(expert_3d, lr=exp_lr, momentum=0.95, weight_decay=muon_wd)
    optimizers.append(("muon3d", opt_exp_3d, exp_lr))

    # 3. AdamW for 1D, AdaLN-Single, out_proj, RoPE, and FP32 router
    opt_adamw = torch.optim.AdamW(
        [
            {"params": adamw_decay, "lr": args.adamw_lr, "weight_decay": args.weight_decay},
            {"params": adamw_nodecay, "lr": args.adamw_lr, "weight_decay": 0.0},
            {"params": router_params, "lr": args.router_lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )
    optimizers.append(("adamw", opt_adamw, None))
    return optimizers


# ---------------------------------------------------------------------------
# 2. FLUX.2 Precached Dataset & Text Encoder
# ---------------------------------------------------------------------------
class PrecachedFlux2Dataset(IterableDataset):
    def __init__(self, cache_dir: str | Path, crop_lat_size: int = 16, tag_dropout: float = 0.1, cfg_drop_prob: float = 0.1, seed: int = 42):
        super().__init__()
        self.cache_dir = Path(cache_dir)
        self.crop_lat_size = int(crop_lat_size)
        self.tag_dropout = float(tag_dropout)
        self.cfg_drop_prob = float(cfg_drop_prob)
        self.seed = int(seed)
        self.shards = sorted(self.cache_dir.rglob("shard_*.safetensors"))
        if not self.shards:
            raise FileNotFoundError(f"No shard_*.safetensors found in {self.cache_dir}!")

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_initialized() else 1
        global_wid = rank * nw + wid
        total_workers = world * nw
        rng = random.Random(self.seed + global_wid * 10007)

        while True:
            shard_list = list(self.shards)
            rng.shuffle(shard_list)
            my_shards = shard_list[global_wid::total_workers] if len(shard_list) >= total_workers else shard_list
            for st_path in my_shards:
                meta_path = st_path.with_suffix(".meta.json")
                if not meta_path.is_file():
                    continue
                try:
                    tensors = load_file(str(st_path), device="cpu")
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                buckets = meta.get("buckets", {})
                pairs = []
                for b_key, caps in buckets.items():
                    tk = f"lat_{b_key}"
                    if tk in tensors:
                        n_b = min(len(caps), int(tensors[tk].size(0)))
                        for i in range(n_b):
                            pairs.append((b_key, i))
                rng.shuffle(pairs)
                for b_key, idx in pairs:
                    z_full = tensors[f"lat_{b_key}"][idx].float()
                    sc_key = f"scale_{b_key}"
                    if sc_key in tensors:
                        z_full = z_full * tensors[sc_key][idx].float()
                    z_crop, pos_map, log_ar = shifted_square_crop_latent(
                        z_full, crop_lat_size=self.crop_lat_size, patch_size=1
                    )
                    cap = "" if rng.random() < self.cfg_drop_prob else normalize_anima_caption(
                        buckets[b_key][idx], tag_shuffle=True, tag_dropout=self.tag_dropout
                    )
                    yield z_crop, pos_map, float(log_ar), cap
                del tensors, meta


def collate_fn(batch):
    zs, pms, ars, caps = zip(*batch)
    return torch.stack(zs, dim=0), torch.stack(pms, dim=0), torch.tensor(ars, dtype=torch.float32), list(caps)


_EMPTY_EMB_CACHE: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}


@torch.no_grad()
def encode_hdm_text(tokenizer, te: MultiLayerTextEncoder, texts: list[str], device: torch.device, amp_dtype: torch.dtype, max_len: int, out_dim: int):
    # Skip CFG-dropped empty prompts in Qwen3 TE (reuses cached empty-string embedding -> ~10% faster TE)
    non_empty_idx = [i for i, t in enumerate(texts) if t]
    if not non_empty_idx:
        return torch.zeros((len(texts), 8, out_dim), device=device, dtype=amp_dtype)

    if len(non_empty_idx) == len(texts):
        toks = tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        if toks["input_ids"].size(1) == 0:
            return torch.zeros((len(texts), 8, out_dim), device=device, dtype=amp_dtype)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            emb = te(toks["input_ids"].to(device, non_blocking=True), toks["attention_mask"].to(device, non_blocking=True))
        return emb.to(amp_dtype)

    non_empty_texts = [texts[i] for i in non_empty_idx]
    toks = tokenizer(non_empty_texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    seq_len = int(toks["input_ids"].size(1))
    if seq_len == 0:
        return torch.zeros((len(texts), 8, out_dim), device=device, dtype=amp_dtype)

    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        emb_ne = te(toks["input_ids"].to(device, non_blocking=True), toks["attention_mask"].to(device, non_blocking=True)).to(amp_dtype)

    cache_key = (id(te), seq_len, str(device), amp_dtype)
    empty_emb = _EMPTY_EMB_CACHE.get(cache_key)
    if empty_emb is None:
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        e_ids = torch.full((1, seq_len), pad_id, device=device, dtype=torch.long)
        e_mask = torch.zeros((1, seq_len), device=device, dtype=torch.long)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            empty_emb = te(e_ids, e_mask).to(amp_dtype)
        if len(_EMPTY_EMB_CACHE) > 256:
            _EMPTY_EMB_CACHE.clear()
        _EMPTY_EMB_CACHE[cache_key] = empty_emb

    out = empty_emb.expand(len(texts), -1, -1).clone()
    idx_t = torch.tensor(non_empty_idx, device=device, dtype=torch.long)
    out.index_copy_(0, idx_t, emb_ne)
    return out


# ---------------------------------------------------------------------------
# 3. Validation, EMA, Checkpointing
# ---------------------------------------------------------------------------
def unpatchify_flux2_latents(z128: torch.Tensor) -> torch.Tensor:
    b, c, h, w = z128.shape
    return z128.view(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)


@torch.no_grad()
def run_validation(raw_model: LatentMoEHDM, ema_sd, te, tokenizer, val_prompts, args, out_dir: Path, step: int, device, amp_dtype, ctx_dim: int, hf_token, wandb_run=None):
    raw_model.eval()
    backup_sd = None
    if ema_sd is not None and step >= args.ema_start_step:
        backup_sd = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
        raw_model.load_state_dict({k: v.to(device=device) for k, v in ema_sd.items()}, strict=False)

    use_dual_loop = bool(getattr(args, "patch_forcing", False)) and getattr(args, "pf_val_sampler", "euler") == "dual_loop"
    sampler_label = "Dual-Loop" if use_dual_loop else "Euler"
    print(f"[val] Step {step}: generating {len(val_prompts)} images ({args.val_steps} {sampler_label} steps, CFG={args.val_cfg})...", flush=True)
    t0 = time.time()
    n = len(val_prompts)
    ctx_both = encode_hdm_text(tokenizer, te, val_prompts + [VAL_NEG_PROMPT] * n, device, amp_dtype, args.max_txt_len, ctx_dim)
    lh = lw = args.crop_lat_size
    n_vis = lh * lw
    pos_map = make_axial_pos(lh, lw, dtype=amp_dtype, device=device).unsqueeze(0).expand(n, -1, -1)
    log_ar = torch.zeros((n, 1), device=device, dtype=torch.float32)

    gen = torch.Generator(device=device).manual_seed(args.seed)
    z = torch.randn((n, 128, lh, lw), device=device, dtype=torch.float32, generator=gen)
    u_grid = torch.linspace(1.0, 0.0, args.val_steps + 1, device=device, dtype=torch.float32)
    s_val = float(args.val_shift)
    if s_val != 1.0:
        sigmas = (s_val * u_grid) / (1.0 + (s_val - 1.0) * u_grid)
    else:
        sigmas = u_grid

    if use_dual_loop:
        # Dual-Loop adaptive sampling (arXiv:2604.19141 Algorithm S1, flipped to t=1 noise -> t=0 clean):
        # Partition NFE into M outer rounds of S sub-steps; easy (low logvar) patches advance to t_lo first
        # so hard patches see cleaner spatial context on subsequent sub-steps. Same total NFE = args.val_steps.
        sub_steps = 4 if (args.val_steps % 4 == 0 and args.val_steps >= 8) else 2
        n_rounds = max(1, args.val_steps // sub_steps)
        round_u = torch.linspace(1.0, 0.0, n_rounds + 1, device=device, dtype=torch.float32)
        round_sigmas = (s_val * round_u) / (1.0 + (s_val - 1.0) * round_u) if s_val != 1.0 else round_u
        t_cur = torch.ones((n, 1, lh, lw), device=device, dtype=torch.float32)
        for r in range(n_rounds):
            t_hi = float(round_sigmas[r].item())
            t_lo = float(round_sigmas[r + 1].item())
            dt_round = t_hi - t_lo
            bin_assign = None
            for s in range(sub_steps):
                t_in = t_cur.view(n, n_vis).repeat(2, 1)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    v_both, lv_both = raw_model(
                        z.to(amp_dtype).repeat(2, 1, 1, 1),
                        t_in,
                        ctx=ctx_both,
                        pos_map=pos_map.repeat(2, 1, 1),
                        addon_info=log_ar.repeat(2, 1),
                        return_unc=True,
                    )
                v_pos, v_neg = v_both.float().chunk(2, dim=0)
                v_cfg = v_neg + args.val_cfg * (v_pos - v_neg)
                if bin_assign is None:
                    # Rank patches per image by conditional uncertainty (ascending: easiest first)
                    lv_pos = lv_both.float().chunk(2, dim=0)[0].view(n, n_vis)
                    ranks = lv_pos.argsort(dim=1).argsort(dim=1)  # 0 .. n_vis-1
                    bin_assign = torch.clamp((ranks * sub_steps) // n_vis, 0, sub_steps - 1).view(n, 1, lh, lw)
                active_mask = (bin_assign == s).to(z.dtype)
                z = z - active_mask * (dt_round * v_cfg)
                t_cur = torch.where(bin_assign == s, torch.full_like(t_cur, t_lo), t_cur)
    else:
        for i in range(args.val_steps):
            t_val = float(sigmas[i].item())
            dt = float((sigmas[i] - sigmas[i + 1]).item())
            t_vec = torch.full((2 * n,), t_val, device=device, dtype=torch.float32)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                v_both = raw_model(
                    z.to(amp_dtype).repeat(2, 1, 1, 1),
                    t_vec,
                    ctx=ctx_both,
                    pos_map=pos_map.repeat(2, 1, 1),
                    addon_info=log_ar.repeat(2, 1),
                ).float()
            v_pos, v_neg = v_both.chunk(2, dim=0)
            z = z - dt * (v_neg + args.val_cfg * (v_pos - v_neg))

    if backup_sd is not None:
        raw_model.load_state_dict(backup_sd, strict=False)
        del backup_sd

    vae = AutoencoderKLFlux2.from_pretrained(args.flux2_repo, subfolder="vae", torch_dtype=amp_dtype, token=hf_token).to(device).eval()
    bn_mean = vae.bn.running_mean.to(device=device, dtype=torch.float32).view(1, 128, 1, 1)
    bn_std = torch.sqrt(vae.bn.running_var.to(device=device, dtype=torch.float32).view(1, 128, 1, 1) + float(vae.config.batch_norm_eps))
    z32 = unpatchify_flux2_latents(z * bn_std + bn_mean).to(amp_dtype)
    pils = []
    for i in range(n):
        dec = (vae.decode(z32[i : i + 1]).sample.float() / 2.0 + 0.5).clamp(0.0, 1.0)
        pils.append(Image.fromarray((dec[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype("uint8")))
    del vae, bn_mean, bn_std, z32, z
    if device.type == "cuda":
        torch.cuda.empty_cache()

    w, h = pils[0].size
    cols = 4
    rows = math.ceil(len(pils) / cols)
    grid = Image.new("RGB", (cols * w, rows * h))
    for i, im in enumerate(pils):
        r, c = divmod(i, cols)
        grid.paste(im, (c * w, r * h))
    val_dir = out_dir / "val"
    val_dir.mkdir(parents=True, exist_ok=True)
    gp = val_dir / f"val_step_{step:07d}.png"
    grid.save(gp)
    print(f"[val] Saved {gp} in {time.time() - t0:.1f}s", flush=True)
    if wandb_run is not None:
        import wandb

        wandb_run.log({"val/grid": wandb.Image(grid, caption=f"step {step}")}, step=step)
    raw_model.train()


def lr_mult(step: int, warmup: int, total: int, min_ratio: float, schedule: str = "cosine") -> float:
    if warmup > 0 and step < warmup:
        return float(step + 1) / float(warmup)
    if schedule == "constant":
        return 1.0
    prog = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


_MOSS_CDF_CACHE: dict[tuple[float, float, float, float], torch.Tensor] = {}


def _get_moss_truncated_probs(mu: float, s: float, cutoff_a: float, rho: float, device: torch.device, T: int = 1000) -> torch.Tensor:
    key = (mu, s, cutoff_a, rho)
    probs = _MOSS_CDF_CACHE.get(key)
    if probs is None:
        # Exact MOSS-Image Eq. (4): F(x) = 1 - Phi((log((1-x)/x) - mu) / s)
        edges = torch.linspace(0.0, cutoff_a, T + 1, dtype=torch.float64)
        # F(0) = 0, F(x) for x in (0, 1)
        x_in = edges[1:].clamp(1e-9, 1.0 - 1e-9)
        z_arg = (torch.log((1.0 - x_in) / x_in) - mu) / s
        f_vals = torch.zeros(T + 1, dtype=torch.float64)
        f_vals[1:] = 1.0 - 0.5 * (1.0 + torch.erf(z_arg / math.sqrt(2.0)))
        fa = f_vals[-1].clamp_min(1e-12)
        p = (1.0 - rho) * (f_vals[1:] - f_vals[:-1]) / fa + (rho / float(T))
        p = (p / p.sum()).to(dtype=torch.float32)
        _MOSS_CDF_CACHE[key] = p
        probs = p
    return probs.to(device)


def sample_timesteps(batch_size: int, step: int, total_steps: int, schedule: str, device: torch.device) -> torch.Tensor:
    """Returns timesteps t in (0, 1] of shape [B, 1, 1, 1]."""
    if schedule != "moss":
        return torch.sigmoid(torch.randn(batch_size, 1, 1, 1, device=device))

    frac = float(step) / float(max(1, total_steps))
    T = 1000
    if frac <= 0.4516:
        # Phase 1 (Table 6: steps 1-140k/310k): shift=3, (mu=0, s=1), full-noise override=0.01
        u = torch.sigmoid(torch.randn(batch_size, device=device))
        k = torch.clamp((u * T).floor().long(), 0, T - 1)
        u_grid = 1.0 - k.float() / float(T)  # descending grid in (0, 1]
        t = (3.0 * u_grid) / (1.0 + 2.0 * u_grid)
        override = torch.rand(batch_size, device=device) < 0.01
        t = torch.where(override, torch.ones_like(t), t)
    elif frac <= 0.6677:
        # Phase 2 (140k-207k/310k): shift=1, (mu=-1.45, s=1.05), S=1-sigmoid(Z), full-noise override=0.01
        z = torch.randn(batch_size, device=device) * 1.05 - 1.45
        t = (1.0 - torch.sigmoid(z)).clamp(1.0 / T, 1.0)
        override = torch.rand(batch_size, device=device) < 0.01
        t = torch.where(override, torch.ones_like(t), t)
    elif frac <= 0.8839:
        # Phase 3 (207k-274k/310k): shift=1, (mu=-1.45, s=1.05), cutoff=0.95, rho=0
        probs = _get_moss_truncated_probs(-1.45, 1.05, 0.95, 0.0, device, T=T)
        idx = torch.multinomial(probs, batch_size, replacement=True)
        t = (idx.float() + 1.0) / float(T)
    else:
        # Phase 4 (274k-310k/310k): shift=1, (mu=-1.09, s=0.95), cutoff=0.95, rho=0.01
        probs = _get_moss_truncated_probs(-1.09, 0.95, 0.95, 0.01, device, T=T)
        idx = torch.multinomial(probs, batch_size, replacement=True)
        t = (idx.float() + 1.0) / float(T)
    return t.view(batch_size, 1, 1, 1)


def sample_patch_timesteps(
    batch_size: int,
    h: int,
    w: int,
    step: int,
    total_steps: int,
    schedule: str,
    pf_std: float,
    device: torch.device,
) -> torch.Tensor:
    """
    Flipped-convention LTG (Logit-Normal Truncated Gaussian, arXiv:2604.19141 Alg. S2) for HDM (t=0 clean, t=1 noise):
      - Draw cleanest-patch anchor t_min ~ sample_timesteps(...) (compatible with MOSS & logit_normal)
      - Spread per-patch timesteps upward toward noise: t_i = t_min + |eps| * min((1 - t_min)/2, pf_std)
      - Replace any t_i > 1 with Uniform(t_min, 1).
    Returns [B, 1, H, W] in (0, 1].
    """
    t_min = sample_timesteps(batch_size, step, total_steps, schedule, device)  # [B, 1, 1, 1]
    if pf_std <= 0.0:
        return t_min.expand(batch_size, 1, h, w).contiguous()
    std_eff = torch.clamp((1.0 - t_min) * 0.5, max=float(pf_std))
    eps = torch.randn((batch_size, 1, h, w), device=device).abs()
    t_patch = t_min + eps * std_eff
    overflow = t_patch > 1.0
    if overflow.any():
        t_unif = t_min + torch.rand_like(t_patch) * (1.0 - t_min)
        t_patch = torch.where(overflow, t_unif, t_patch)
    return t_patch.clamp(0.0, 1.0)


def save_checkpoint(raw_model: LatentMoEHDM, ema_sd, out_dir: Path, step: int, save_dtype, keep_last_n: int):
    raw_sd = cast_state_dict_floating(
        {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v.detach().cpu() for k, v in raw_model.state_dict().items()},
        save_dtype,
    )
    sp = out_dir / f"hdm_moe_step_{step:07d}.safetensors"
    lp = out_dir / "hdm_moe_latest.safetensors"
    atomic_save_safetensors(raw_sd, sp)
    atomic_save_safetensors(raw_sd, lp)
    meta = json.dumps({"step": int(step), "time": time.time()}, indent=2)
    sp.with_suffix(".json").write_text(meta, encoding="utf-8")
    lp.with_suffix(".json").write_text(meta, encoding="utf-8")
    if ema_sd is not None:
        atomic_save_safetensors(cast_state_dict_floating(ema_sd, save_dtype), out_dir / "hdm_moe_ema_latest.safetensors")
    removed = prune_old_checkpoints(out_dir, keep_last_n=keep_last_n, prefix="hdm_moe_step_")
    for rp in removed:
        (out_dir / rp).with_suffix(".json").unlink(missing_ok=True)
    print(f"[ckpt] Saved {sp.name} (pruned {len(removed)} old)", flush=True)


def main():
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_ddp = world_size > 1
    if is_ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    save_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.save_dtype]
    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = args.hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)

    # 1. Load 3-scale Qwen3-0.6B TE
    tokenizer = AutoTokenizer.from_pretrained(args.te_repo, token=hf_token)
    qwen = AutoModel.from_pretrained(args.te_repo, torch_dtype=amp_dtype, token=hf_token).to(device).eval()
    qwen.requires_grad_(False)
    te_layers = parse_te_layers(args.te_layers, int(qwen.config.num_hidden_layers))
    te = MultiLayerTextEncoder(qwen, te_layers).to(device).eval()
    ctx_dim = int(qwen.config.hidden_size) * len(te_layers)

    # 2. Build LatentMoE-HDM (3B-A300M)
    cfg = LatentMoEConfig(
        text_in_dim=ctx_dim,
        vae_channels=128,
        patch_size=1,
        top_k=args.top_k,
        tread_rate=args.tread_rate,
        tread_start=args.tread_start,
        tread_end=args.tread_end,
        use_logit_qb=args.logit_qb,
        qb_low_mult=args.qb_low_mult,
        qb_high_mult=args.qb_high_mult,
        qb_alpha=args.qb_alpha,
        fp8_moe=args.fp8_moe,
        edm2_mp=args.edm2_mp,
        patch_forcing=args.patch_forcing,
    )
    raw_model = LatentMoEHDM(cfg).to(device)
    raw_model.set_grad_ckpt(args.grad_ckpt)

    start_step = 0
    resume_file = args.resume or (str(out_dir / "hdm_moe_latest.safetensors") if args.auto_resume and (out_dir / "hdm_moe_latest.safetensors").is_file() else "")
    if resume_file and Path(resume_file).is_file():
        sd = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in load_file(resume_file, device="cpu").items()}
        if args.patch_forcing:
            incompatible = raw_model.load_state_dict(sd, strict=False)
            bad_missing = [k for k in incompatible.missing_keys if not k.startswith("unc_head.")]
            if bad_missing or incompatible.unexpected_keys:
                raise RuntimeError(
                    f"Unexpected checkpoint mismatch for --patch_forcing: missing={bad_missing}, unexpected={incompatible.unexpected_keys}"
                )
            if rank == 0 and incompatible.missing_keys:
                print(f"[pf] Hot-switching onto uniform-t checkpoint: zero-init {incompatible.missing_keys}", flush=True)
        else:
            raw_model.load_state_dict(sd, strict=True)
        mp = Path(resume_file).with_suffix(".json")
        if mp.is_file():
            start_step = int(json.loads(mp.read_text(encoding="utf-8")).get("step", 0))
        if rank == 0:
            print(f"[init] Resumed LatentMoE-HDM from {resume_file} (step={start_step})", flush=True)
        if args.reset_expert_bias:
            raw_model.reset_expert_biases()
            if rank == 0:
                print("[init] Reset expert_bias buffers to 0.0 for Logit-QB hot-switch", flush=True)

    # Store 2.72B routed expert weights natively in BF16 (zero forward casts for F.grouped_mm, saves ~11GB VRAM)
    if device.type == "cuda":
        raw_model.cast_experts_dtype(amp_dtype)
    if args.edm2_mp:
        raw_model.normalize_edm2_weights()
        if rank == 0:
            print("[edm2] Enabled magnitude-preserving mode (input/post RMSNorm, mp_sum, mp_silu, forced weight norm, muon_wd=0)", flush=True)

    if args.compile and device.type == "cuda":
        global _zeropower_via_newtonschulz5
        raw_model.compile_blocks(mode="default", dynamic=True)
        te = torch.compile(te, mode="default", dynamic=True)
        _zeropower_via_newtonschulz5 = torch.compile(_zeropower_via_newtonschulz5, mode="default")
        if rank == 0:
            print("[perf] Compiled LatentMoE blocks, Qwen3 TE, and Newton-Schulz with Triton", flush=True)

    if rank == 0:
        tot_p, act_p = raw_model.count_params()
        print(f"[model] LatentMoE-HDM: total={tot_p/1e9:.2f}B | active={act_p/1e6:.1f}M | TE={te_layers}", flush=True)

    model = DDP(raw_model, device_ids=[local_rank]) if is_ddp else raw_model

    # 3. Hybrid Muon + AdamW Optimizers
    opts = build_hybrid_muon_adamw(raw_model, args)
    adamw_base_lrs = [pg["lr"] for pg in opts[-1][1].param_groups]

    ema_sd = None
    if rank == 0 and args.ema_decay > 0.0:
        ep = out_dir / "hdm_moe_ema_latest.safetensors"
        if start_step > 0 and ep.is_file():
            ema_sd = {k: v.float().cpu() for k, v in load_file(str(ep), device="cpu").items()}
        else:
            ema_sd = {k: v.detach().float().cpu().clone() for k, v in raw_model.state_dict().items() if v.is_floating_point()}

    # 4. DataLoader
    dataset = PrecachedFlux2Dataset(args.cache_dir, crop_lat_size=args.crop_lat_size, tag_dropout=args.tag_dropout, cfg_drop_prob=args.cfg_drop_prob, seed=args.seed + start_step)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=(device.type == "cuda"), persistent_workers=(args.num_workers > 0))
    data_iter = iter(loader)
    val_prompts = load_val_prompts(args.val_prompts_file, num_prompts=args.val_num_prompts)

    wandb_run = None
    if rank == 0 and args.wandb_project:
        import wandb

        wandb_run = wandb.init(project=args.wandb_project, name=args.wandb_run_name or None, config=vars(args))

    if rank == 0 and args.val_at_step0 and start_step == 0:
        run_validation(raw_model, ema_sd, te, tokenizer, val_prompts, args, out_dir, 0, device, amp_dtype, ctx_dim, hf_token, wandb_run)
    if is_ddp:
        dist.barrier()

    # 5. Training Loop
    model.train()
    last_val_t = time.time()
    last_save_t = time.time()
    t_log = time.time()
    loss_acc = 0.0
    unc_loss_acc = 0.0
    log_n = 0

    for step in range(start_step + 1, args.steps + 1):
        mult = lr_mult(step - 1, args.warmup_steps, args.steps, args.min_lr_ratio, args.lr_schedule)
        if args.patch_forcing:
            if args.pf_std_warmup_steps > 0:
                pf_prog = min(1.0, float(step - start_step) / float(args.pf_std_warmup_steps))
                cur_pf_std = args.pf_std * pf_prog
            else:
                cur_pf_std = args.pf_std
        else:
            cur_pf_std = 0.0
        for name, opt, base_lr in opts:
            if base_lr is not None:
                for pg in opt.param_groups:
                    pg["lr"] = base_lr * mult
            else:
                for pg, blr in zip(opt.param_groups, adamw_base_lrs):
                    pg["lr"] = blr * mult
            opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        step_unc_loss = 0.0
        for micro in range(args.grad_accum):
            z0, pos_map, log_ar, caps = next(data_iter)
            z0 = z0.to(device, dtype=torch.float32, non_blocking=True)
            pos_map = pos_map.to(device, non_blocking=True)
            log_ar = log_ar.to(device, non_blocking=True)
            ctx = encode_hdm_text(tokenizer, te, caps, device, amp_dtype, args.max_txt_len, ctx_dim)

            noise = torch.randn_like(z0)
            if args.patch_forcing:
                t = sample_patch_timesteps(
                    z0.size(0), z0.size(2), z0.size(3), step, args.steps, args.timestep_schedule, cur_pf_std, device
                )
            else:
                t = sample_timesteps(z0.size(0), step, args.steps, args.timestep_schedule, device)
            z_t = (1.0 - t) * z0 + t * noise
            v_target = noise - z0

            sync_ctx = model.no_sync() if (is_ddp and micro < args.grad_accum - 1) else torch.enable_grad()
            with sync_ctx:
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    if args.patch_forcing:
                        v_pred, logvar = model(
                            z_t.to(amp_dtype),
                            t.view(z0.size(0), -1),
                            ctx=ctx,
                            pos_map=pos_map,
                            addon_info=log_ar,
                            return_unc=True,
                        )
                        v_mse = F.mse_loss(v_pred.float(), v_target)
                        sq_err = (v_target - v_pred.detach().float()).square().mean(dim=1, keepdim=True)
                        lv = logvar.float().clamp(-10.0, 10.0)
                        unc_loss = 0.5 * (lv + sq_err * torch.exp(-lv)).mean()
                        loss = v_mse + args.pf_unc_weight * unc_loss
                    else:
                        v_pred = model(z_t.to(amp_dtype), t.view(-1), ctx=ctx, pos_map=pos_map, addon_info=log_ar)
                        v_mse = F.mse_loss(v_pred.float(), v_target)
                        unc_loss = None
                        loss = v_mse
                (loss / float(args.grad_accum)).backward()
            step_loss += float(v_mse.detach().item()) / float(args.grad_accum)
            if unc_loss is not None:
                step_unc_loss += float(unc_loss.detach().item()) / float(args.grad_accum)

        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm).item())
        for _, opt, _ in opts:
            opt.step()
        if args.edm2_mp:
            raw_model.normalize_edm2_weights()

        # Aux-loss-free expert_bias update (decay gamma to 0 during final 10% of training)
        gamma = args.bias_gamma if step < int(0.9 * args.steps) else args.bias_gamma * max(0.0, 1.0 - (step - 0.9 * args.steps) / (0.1 * args.steps))
        moe_stats = raw_model.update_expert_biases(gamma=gamma, distributed=is_ddp)

        if rank == 0 and ema_sd is not None and step >= args.ema_start_step:
            for k, v in raw_model.state_dict().items():
                if k in ema_sd and v.is_floating_point():
                    ema_sd[k].mul_(args.ema_decay).add_(v.detach().float().cpu(), alpha=1.0 - args.ema_decay)

        loss_acc += step_loss
        unc_loss_acc += step_unc_loss
        log_n += 1

        if rank == 0 and (step % args.log_every == 0 or step == start_step + 1):
            dt = max(1e-3, time.time() - t_log)
            sps = log_n / dt
            avg_l = loss_acc / log_n
            avg_u = unc_loss_acc / log_n
            peak_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
            m2m = moe_stats.get("moe/max_to_mean_load", 0.0)
            dead = moe_stats.get("moe/dead_experts_avg", 0.0)
            pf_str = f" | unc={avg_u:.3f} | pf_std={cur_pf_std:.3f}" if args.patch_forcing else ""
            print(
                f"[HDM-MoE {step:07d}/{args.steps}] loss={avg_l:.4f}{pf_str} | gn={gn:.2f} | "
                f"m2m={m2m:.2f} | dead={dead:.1f} | lr_m={mult:.3f} | {sps:.2f} st/s | peak={peak_gb:.1f}GB",
                flush=True,
            )
            if wandb_run is not None:
                log_dict = {"train/loss": avg_l, "train/gn": gn, "train/lr_mult": mult, **moe_stats}
                if args.patch_forcing:
                    log_dict["train/pf_unc_loss"] = avg_u
                    log_dict["train/pf_std"] = cur_pf_std
                wandb_run.log(log_dict, step=step)
            loss_acc = 0.0
            unc_loss_acc = 0.0
            log_n = 0
            t_log = time.time()

        now = time.time()
        do_val = 1 if (rank == 0 and args.val_every_mins > 0 and (now - last_val_t) >= args.val_every_mins * 60.0) else 0
        do_save = 1 if (rank == 0 and args.save_every_mins > 0 and (now - last_save_t) >= args.save_every_mins * 60.0) else 0
        if is_ddp:
            flags = torch.tensor([do_val, do_save], device=device, dtype=torch.int32)
            dist.broadcast(flags, src=0)
            do_val, do_save = int(flags[0].item()), int(flags[1].item())

        if do_save:
            if rank == 0:
                save_checkpoint(raw_model, ema_sd, out_dir, step, save_dtype, args.keep_last_n)
                last_save_t = time.time()
            if is_ddp:
                dist.barrier()
        if do_val:
            if rank == 0:
                run_validation(raw_model, ema_sd, te, tokenizer, val_prompts, args, out_dir, step, device, amp_dtype, ctx_dim, hf_token, wandb_run)
                last_val_t = time.time()
            if is_ddp:
                dist.barrier()

    if rank == 0:
        save_checkpoint(raw_model, ema_sd, out_dir, args.steps, save_dtype, args.keep_last_n)
        if wandb_run is not None:
            wandb_run.finish()
    if is_ddp:
        dist.destroy_process_group()
    gc.collect()


if __name__ == "__main__":
    main()
