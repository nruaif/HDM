"""
LatentMoE DiT-3B-A300M (arXiv:2601.18089) adapted for HDM:
  - 24 LatentMoE DiT blocks (zero dense-only FFN blocks)
  - Full-width router & always-active shared expert in d=1024; routed experts in latent dim ell=512
  - AdaLN-Single (global modulation MLP + per-block scale_shift_table + log_ar conditioning)
  - Joint Bidirectional MHA with QK-RMSNorm + HDM 2D Axial RoPE (Shifted Square Crop ready)
  - FLUX.2 128ch p=1 latents + 3-scale Qwen3-0.6B text embeddings (3072 -> 1024)
  - Auxiliary-loss-free FP32 load-balancing bias + timestep-bucket telemetry
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .axial_rope import AxialRoPE, make_axial_pos

try:
    from .triton_grouped_gemm import (
        triton_grouped_linear as _triton_grouped_linear,
        triton_moe_permute as _triton_moe_permute,
        triton_moe_weighted_unpermute as _triton_moe_weighted_unpermute,
        triton_swiglu as _triton_swiglu,
    )
except Exception:
    _triton_grouped_linear = None
    _triton_moe_permute = None
    _triton_moe_weighted_unpermute = None
    _triton_swiglu = None


@dataclass
class LatentMoEConfig:
    num_layers: int = 24
    hidden_dim: int = 1024
    latent_dim: int = 512
    num_heads: int = 16
    num_routed_experts: int = 128
    top_k: int = 6
    routed_ffn_dim: int = 576
    shared_ffn_dim: int = 512
    vae_channels: int = 128
    patch_size: int = 1
    text_in_dim: int = 3072
    addon_info_dim: int = 1
    tread_rate: float = 0.0
    tread_start: int = 2
    tread_end: int = 22
    use_logit_qb: bool = False
    qb_low_mult: float = 0.8
    qb_high_mult: float = 1.6
    qb_alpha: float = 0.1
    qb_subsample: int = 2048
    fp8_moe: bool = False
    edm2_mp: bool = False
    patch_forcing: bool = False

    @property
    def head_dim(self) -> int:
        return self.hidden_dim // self.num_heads

    @property
    def patch_in_dim(self) -> int:
        return self.vae_channels * self.patch_size * self.patch_size


class _SinusoidalTimestep(nn.Module):
    def __init__(self, hidden_dim: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_flat = t.reshape(-1).float() * 1000.0
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t_flat[:, None] * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb)


class AdaLNSingle(nn.Module):
    """Global shared AdaLN-Single modulation MLP (6 * d) + optional log_ar conditioning."""

    def __init__(self, hidden_dim: int, addon_info_dim: int = 1):
        super().__init__()
        self.time_embed = _SinusoidalTimestep(hidden_dim, freq_dim=256)
        self.addon_proj = (
            nn.Sequential(nn.Linear(addon_info_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
            if addon_info_dim > 0
            else None
        )
        if self.addon_proj is not None:
            nn.init.zeros_(self.addon_proj[-1].weight)
            nn.init.zeros_(self.addon_proj[-1].bias)

        self.global_mod = nn.Linear(hidden_dim, 6 * hidden_dim)
        nn.init.zeros_(self.global_mod.weight)
        nn.init.zeros_(self.global_mod.bias)

    def forward(self, t: torch.Tensor, addon_info: torch.Tensor | None = None) -> torch.Tensor:
        # Supports 1D uniform t [B] -> [B, 6, d] or 2D per-token t [B, S] -> [B, S, 6, d]
        if t.ndim == 2:
            b, s = t.shape
            t_emb = self.time_embed(t.float()).view(b, s, -1)
            if self.addon_proj is not None and addon_info is not None:
                if addon_info.ndim == 1:
                    addon_info = addon_info[:, None]
                t_emb = t_emb + self.addon_proj(addon_info.float())[:, None, :]
            mod = self.global_mod(F.silu(t_emb))
            return mod.view(b, s, 6, -1)

        t_emb = self.time_embed(t.float())
        if self.addon_proj is not None and addon_info is not None:
            if addon_info.ndim == 1:
                addon_info = addon_info[:, None]
            t_emb = t_emb + self.addon_proj(addon_info.float())
        mod = self.global_mod(F.silu(t_emb))
        return mod.view(t_emb.size(0), 6, -1)


class JointAttention(nn.Module):
    """Single-stream bidirectional MHA over [text, visual] with per-head QK-RMSNorm & 2D Axial RoPE."""

    def __init__(self, hidden_dim: int, num_heads: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.rope = AxialRoPE(self.head_dim, num_heads, pos_dim=2)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, h: torch.Tensor, pos_map: torch.Tensor, t_txt: int) -> torch.Tensor:
        b, seq_len, d = h.shape
        q, k, v = self.qkv(h).view(b, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q = self.q_norm(q)
        k = self.k_norm(k)

        # Apply 2D Axial RoPE to visual slice [t_txt:] only
        if t_txt > 0:
            q_txt, q_vis = q[:, :, :t_txt, :], q[:, :, t_txt:, :]
            k_txt, k_vis = k[:, :, :t_txt, :], k[:, :, t_txt:, :]
            q_vis = self.rope(q_vis, pos_map)
            k_vis = self.rope(k_vis, pos_map)
            q = torch.cat([q_txt, q_vis], dim=2)
            k = torch.cat([k_txt, k_vis], dim=2)
        else:
            q = self.rope(q, pos_map)
            k = self.rope(k, pos_map)

        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return self.proj(attn.transpose(1, 2).reshape(b, seq_len, d))


class LatentMoEFFN(nn.Module):
    """
    LatentMoE FFN (arXiv:2601.18089):
      - Full-width (d=1024) shared SwiGLU expert
      - Full-width (d=1024) FP32 router with aux-loss-free expert_bias
      - Latent projection W_down (1024 -> 512) -> K=6 of N=128 routed SwiGLU experts (ell=512, m=576) -> W_up (512 -> 1024)
    """

    def __init__(self, cfg: LatentMoEConfig):
        super().__init__()
        d = cfg.hidden_dim
        ell = cfg.latent_dim
        n_exp = cfg.num_routed_experts
        m = cfg.routed_ffn_dim
        ms = cfg.shared_ffn_dim
        self.hidden_dim = d
        self.latent_dim = ell
        self.num_routed_experts = n_exp
        self.top_k = cfg.top_k
        self.use_logit_qb = bool(cfg.use_logit_qb)
        self.qb_low_mult = float(cfg.qb_low_mult)
        self.qb_high_mult = float(cfg.qb_high_mult)
        self.qb_alpha = float(cfg.qb_alpha)
        self.qb_subsample = int(cfg.qb_subsample)
        self.fp8_moe = bool(cfg.fp8_moe)
        self.edm2_mp = bool(cfg.edm2_mp)

        # Shared expert in full dim d
        self.shared_gate_up = nn.Linear(d, 2 * ms, bias=False)
        self.shared_down = nn.Linear(ms, d, bias=False)

        # FP32 router in full dim d
        self.router_weight = nn.Parameter(torch.randn(n_exp, d, dtype=torch.float32) * 0.02)
        self.register_buffer("expert_bias", torch.zeros(n_exp, dtype=torch.float32))
        self.register_buffer("step_counts", torch.zeros(n_exp, dtype=torch.long), persistent=False)
        self.register_buffer("bucket_counts", torch.zeros(3, n_exp, dtype=torch.long), persistent=False)
        self.register_buffer("qb_target_sum", torch.zeros(n_exp, dtype=torch.float32), persistent=False)
        self.register_buffer("qb_target_n", torch.zeros(1, dtype=torch.float32), persistent=False)

        # Latent projections for routed path
        self.w_down = nn.Linear(d, ell, bias=False)
        self.w_up = nn.Linear(ell, d, bias=False)

        # Packed 3D routed expert weights in latent space (ell=512, m=576)
        self.w_gate_up = nn.Parameter(torch.randn(n_exp, 2 * m, ell) * 0.02)
        self.w_down_exp = nn.Parameter(torch.randn(n_exp, ell, m) * 0.02)

    def _compute_shared(self, h: torch.Tensor) -> torch.Tensor:
        g, u = self.shared_gate_up(h).chunk(2, dim=-1)
        act = F.silu(g) * (1.0 / 0.596) if self.edm2_mp else F.silu(g)
        return self.shared_down(act * u)

    @torch.compiler.disable
    @torch.no_grad()
    def _record_routing_stats(
        self,
        logits: torch.Tensor,
        sel_scores: torch.Tensor,
        topk_idx: torch.Tensor,
        t_scalar: torch.Tensor | None,
        counts: torch.Tensor | None = None,
    ):
        n_exp = self.num_routed_experts
        if counts is None:
            flat_idx = topk_idx.reshape(-1).to(torch.int64)
            counts = torch.zeros(n_exp, device=logits.device, dtype=torch.int64)
            counts.scatter_add_(0, flat_idx, torch.ones_like(flat_idx))
        self.step_counts.add_(counts)

        if self.use_logit_qb:
            # Exact per-token threshold tau_{t,-e} on a subsampled token slice for interval QB
            m_tot = logits.size(0) * logits.size(1)
            log_2d = logits.reshape(m_tot, n_exp)
            sel_2d = sel_scores.reshape(m_tot, n_exp)
            if m_tot > self.qb_subsample:
                stride = max(1, m_tot // self.qb_subsample)
                log_2d = log_2d[::stride][: self.qb_subsample]
                sel_2d = sel_2d[::stride][: self.qb_subsample]

            k = self.top_k
            top_vals = torch.topk(sel_2d, k=k + 1, dim=-1).values  # [S, K+1]
            tau_k = top_vals[:, k - 1 : k]  # threshold for non-selected experts
            tau_kp1 = top_vals[:, k : k + 1]  # threshold for selected experts
            is_sel = sel_2d >= tau_k
            tau = torch.where(is_sel, tau_kp1, tau_k)
            margins = log_2d - tau  # [S, N]

            q_uniform = float(k) / float(n_exp)
            q_min = max(1e-4, min(0.99, q_uniform * self.qb_low_mult))
            q_max = max(q_min, min(0.99, q_uniform * self.qb_high_mult))

            # Single sort along dim=0 (2x faster than 2 separate torch.quantile calls)
            m_sorted = torch.sort(margins, dim=0).values
            s_n = m_sorted.size(0)
            idx_low = max(0, min(s_n - 1, int(round((1.0 - q_min) * (s_n - 1)))))
            idx_high = max(0, min(s_n - 1, int(round((1.0 - q_max) * (s_n - 1)))))
            b_low = -m_sorted[idx_low]
            b_high = -m_sorted[idx_high]
            b_target = torch.clamp(torch.zeros_like(b_low), min=b_low, max=b_high)
            self.qb_target_sum.add_(b_target)
            self.qb_target_n.add_(1.0)

        if t_scalar is not None:
            b_sz = logits.size(0)
            t_b = t_scalar.reshape(b_sz).float()
            idx_b = topk_idx.reshape(b_sz, -1).to(torch.int64)
            # Single zero-sync scatter_add_ for all 3 timestep buckets (0=high, 1=mid, 2=low)
            bucket_id = torch.where(t_b >= 0.67, 0, torch.where(t_b >= 0.33, 1, 2)).to(torch.int64)
            flat_be = (bucket_id.unsqueeze(1) * n_exp + idx_b).reshape(-1)
            flat_bc = torch.zeros(3 * n_exp, device=logits.device, dtype=torch.int64)
            flat_bc.scatter_add_(0, flat_be, torch.ones_like(flat_be))
            self.bucket_counts.add_(flat_bc.view(3, n_exp))

    def route(self, h: torch.Tensor, t_scalar: torch.Tensor | None = None, record_stats: bool = True):
        logits = F.linear(h.float(), self.router_weight.float())  # [B, T, N]
        scores = torch.sigmoid(logits)
        if self.use_logit_qb:
            sel_scores = logits + self.expert_bias[None, None, :]
        else:
            sel_scores = scores + self.expert_bias[None, None, :]
        topk_idx = torch.topk(sel_scores, k=self.top_k, dim=-1).indices  # [B, T, K]
        weights = scores.gather(-1, topk_idx)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-6)

        if self.training and record_stats:
            self._record_routing_stats(logits, sel_scores, topk_idx, t_scalar)
        return topk_idx, weights.to(h.dtype), logits, sel_scores

    @torch.compiler.disable
    def _run_triton_moe(
        self,
        z: torch.Tensor,
        weights_2d: torch.Tensor,
        sorted_tok: torch.Tensor,
        order: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        n_exp_tok = order.numel()
        inv_order = torch.empty(n_exp_tok, device=z.device, dtype=torch.int32)
        inv_order[order] = torch.arange(n_exp_tok, device=z.device, dtype=torch.int32)
        inv_order_2d = inv_order.view(z.size(0), self.top_k)

        z_sorted = _triton_moe_permute(z, sorted_tok, inv_order_2d, self.top_k)
        offs = counts.cumsum(0, dtype=torch.int32)
        w1 = self.w_gate_up if self.w_gate_up.dtype == z_sorted.dtype else self.w_gate_up.to(z_sorted.dtype)
        w2 = self.w_down_exp if self.w_down_exp.dtype == z_sorted.dtype else self.w_down_exp.to(z_sorted.dtype)
        gu = _triton_grouped_linear(z_sorted, w1, offs, use_fp8=self.fp8_moe)
        h_e = _triton_swiglu(gu, mp_silu=self.edm2_mp)
        out_sorted = _triton_grouped_linear(h_e, w2, offs, use_fp8=self.fp8_moe)
        return _triton_moe_weighted_unpermute(out_sorted, weights_2d.to(out_sorted.dtype), inv_order_2d)

    @torch.compiler.disable
    def _run_grouped_mm(self, z_sorted: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        offs = counts.cumsum(0, dtype=torch.int32)
        w1 = self.w_gate_up if self.w_gate_up.dtype == z_sorted.dtype else self.w_gate_up.to(z_sorted.dtype)
        w2 = self.w_down_exp if self.w_down_exp.dtype == z_sorted.dtype else self.w_down_exp.to(z_sorted.dtype)
        gu = F.grouped_mm(z_sorted, w1.transpose(-1, -2), offs=offs)
        g_e, u_e = gu.chunk(2, dim=-1)
        h_e = (F.silu(g_e) * u_e).contiguous()
        return F.grouped_mm(h_e, w2.transpose(-1, -2), offs=offs)

    def forward(self, h: torch.Tensor, t_scalar: torch.Tensor | None = None) -> torch.Tensor:
        b, seq_len, _ = h.shape
        y_shared = self._compute_shared(h)

        topk_idx, weights, logits, sel_scores = self.route(h, t_scalar=t_scalar, record_stats=False)  # [B, T, K]
        z = self.w_down(h).reshape(b * seq_len, self.latent_dim)  # [M, ell]

        # Token-sorted expert dispatch (int32 indices halve radix-sort bandwidth; zero-sync scatter_add_ counts)
        flat_exp = topk_idx.reshape(-1).to(torch.int32)  # [M * K]
        flat_tok = (
            torch.arange(b * seq_len, device=h.device, dtype=torch.int32)
            .unsqueeze(1)
            .expand(-1, self.top_k)
            .reshape(-1)
        )

        order = torch.argsort(flat_exp, stable=False)
        sorted_tok = flat_tok[order]

        flat_exp_i64 = topk_idx.reshape(-1).to(torch.int64)
        counts = torch.zeros(self.num_routed_experts, device=h.device, dtype=torch.int64)
        counts.scatter_add_(0, flat_exp_i64, torch.ones_like(flat_exp_i64))
        if self.training:
            self._record_routing_stats(logits, sel_scores, topk_idx, t_scalar, counts=counts)

        if _triton_grouped_linear is not None and z.is_cuda:
            z_out = self._run_triton_moe(z, weights.reshape(b * seq_len, self.top_k), sorted_tok, order, counts)
        else:
            sorted_w = weights.reshape(-1, 1)[order]
            z_sorted = z[sorted_tok].contiguous()
            if hasattr(F, "grouped_mm") and z_sorted.is_cuda:
                out_sorted = self._run_grouped_mm(z_sorted, counts)
            else:
                nz_experts = torch.nonzero(counts, as_tuple=False).squeeze(-1).tolist()
                counts_list = counts.tolist()
                offsets = counts.cumsum(0).tolist()
                out_sorted = torch.empty_like(z_sorted)
                for e in nz_experts:
                    end = offsets[e]
                    start = end - counts_list[e]
                    z_e = z_sorted[start:end]
                    gu = F.linear(z_e, self.w_gate_up[e].to(z_e.dtype))
                    g_e, u_e = gu.chunk(2, dim=-1)
                    h_e = F.silu(g_e) * u_e
                    out_sorted[start:end] = F.linear(h_e, self.w_down_exp[e].to(z_e.dtype))
            weighted = out_sorted * sorted_w.to(out_sorted.dtype)
            z_out = torch.zeros_like(z)
            z_out.index_add_(0, sorted_tok.long(), weighted)

        y_routed = self.w_up(z_out.view(b, seq_len, self.latent_dim))
        return y_shared + y_routed


class LatentMoEDiTBlock(nn.Module):
    def __init__(self, cfg: LatentMoEConfig):
        super().__init__()
        d = cfg.hidden_dim
        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, d) / (d ** 0.5))
        with torch.no_grad():
            self.scale_shift_table[:, 2, :].zero_()  # gate_msa
            self.scale_shift_table[:, 5, :].zero_()  # gate_mlp

        self.attn = JointAttention(d, cfg.num_heads)
        self.moe = LatentMoEFFN(cfg)
        self.edm2_mp = bool(cfg.edm2_mp)

    def forward(
        self,
        h: torch.Tensor,
        global_mod: torch.Tensor,
        pos_map: torch.Tensor,
        t_txt: int,
        t_scalar: torch.Tensor | None = None,
    ) -> torch.Tensor:
        d = h.size(-1)
        if global_mod.ndim == 4:
            # Per-token Patch Forcing modulation: keep RMSNorm in FP32, apply affine/gate in h.dtype (BF16)
            # to avoid saving 24x [B, T, 6, d] FP32 modulation tensors without grad_ckpt.
            mod = global_mod.to(h.dtype) + self.scale_shift_table.to(h.dtype).unsqueeze(1)
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.unbind(dim=2)
            h_norm1 = F.rms_norm(h.float(), (d,), eps=1e-6).to(h.dtype)
            h_attn_in = h_norm1 * (1.0 + scale_msa) + shift_msa
            attn_out = self.attn(h_attn_in, pos_map=pos_map, t_txt=t_txt)
            h = h + gate_msa * attn_out

            h_norm2 = F.rms_norm(h.float(), (d,), eps=1e-6).to(h.dtype)
            h_mlp_in = h_norm2 * (1.0 + scale_mlp) + shift_mlp
            mlp_out = self.moe(h_mlp_in, t_scalar=t_scalar)
            h = h + gate_mlp * mlp_out
            return h

        # Uniform-t path: modulations in FP32
        mod = global_mod.float() + self.scale_shift_table.float()
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            x.unsqueeze(1) for x in mod.unbind(dim=1)
        )

        if self.edm2_mp:
            h_norm1 = F.rms_norm(h.float(), (d,), eps=1e-6)
            h_attn_in = (h_norm1 * (1.0 + torch.tanh(scale_msa)) + torch.tanh(shift_msa)).to(h.dtype)
            attn_out = self.attn(h_attn_in, pos_map=pos_map, t_txt=t_txt)
            attn_norm = F.rms_norm(attn_out.float(), (d,), eps=1e-6)
            t_msa = torch.sigmoid(gate_msa - 2.0)
            h = (((1.0 - t_msa) * h.float() + t_msa * attn_norm) * torch.rsqrt((1.0 - t_msa).square() + t_msa.square() + 1e-8)).to(h.dtype)

            h_norm2 = F.rms_norm(h.float(), (d,), eps=1e-6)
            h_mlp_in = (h_norm2 * (1.0 + torch.tanh(scale_mlp)) + torch.tanh(shift_mlp)).to(h.dtype)
            mlp_out = self.moe(h_mlp_in, t_scalar=t_scalar)
            mlp_norm = F.rms_norm(mlp_out.float(), (d,), eps=1e-6)
            t_mlp = torch.sigmoid(gate_mlp - 2.0)
            h = (((1.0 - t_mlp) * h.float() + t_mlp * mlp_norm) * torch.rsqrt((1.0 - t_mlp).square() + t_mlp.square() + 1e-8)).to(h.dtype)
            return h

        h_norm1 = F.rms_norm(h.float(), (d,), eps=1e-6)
        h_attn_in = (h_norm1 * (1.0 + scale_msa) + shift_msa).to(h.dtype)
        attn_out = self.attn(h_attn_in, pos_map=pos_map, t_txt=t_txt)
        h = (h.float() + gate_msa * attn_out.float()).to(h.dtype)

        h_norm2 = F.rms_norm(h.float(), (d,), eps=1e-6)
        h_mlp_in = (h_norm2 * (1.0 + scale_mlp) + shift_mlp).to(h.dtype)
        mlp_out = self.moe(h_mlp_in, t_scalar=t_scalar)
        h = (h.float() + gate_mlp * mlp_out.float()).to(h.dtype)
        return h


class LatentMoEHDM(nn.Module):
    """
    HDM-adapted LatentMoE DiT-3B-A300M:
      - FLUX.2 128ch p=1 latents (or configurable)
      - Multi-scale Qwen3-0.6B text embeddings (`text_in_dim=3072`)
      - Shifted Square Crop (`pos_map` + `log_ar` via `addon_info`)
      - 24 LatentMoE blocks with AdaLN-Single & aux-loss-free balancing
    """

    def __init__(self, cfg: LatentMoEConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_dim

        self.in_proj = nn.Linear(cfg.patch_in_dim, d)
        self.text_proj = nn.Linear(cfg.text_in_dim, d)
        self.adaln_single = AdaLNSingle(d, addon_info_dim=cfg.addon_info_dim)
        self.blocks = nn.ModuleList([LatentMoEDiTBlock(cfg) for _ in range(cfg.num_layers)])
        self.out_proj = nn.Linear(d, cfg.patch_in_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # Patch Forcing uncertainty head (predicts per-patch log-variance; zero-init for zero-shock hot-switch)
        self.unc_head = nn.Linear(d, 1) if cfg.patch_forcing else None
        if self.unc_head is not None:
            nn.init.zeros_(self.unc_head.weight)
            nn.init.zeros_(self.unc_head.bias)

        self.grad_ckpt = False

    def set_grad_ckpt(self, enabled: bool):
        self.grad_ckpt = bool(enabled)

    def cast_experts_dtype(self, dtype: torch.dtype):
        """Store packed 3D routed expert weights natively in BF16 (zero forward cast for F.grouped_mm)."""
        for blk in self.blocks:
            blk.moe.w_gate_up.data = blk.moe.w_gate_up.data.to(dtype)
            blk.moe.w_down_exp.data = blk.moe.w_down_exp.data.to(dtype)

    def compile_blocks(self, mode: str = "default", dynamic: bool = True):
        from torch import _dynamo

        _dynamo.config.cache_size_limit = max(getattr(_dynamo.config, "cache_size_limit", 8), 64)
        # Avoid PyTorch DDPOptimizer SymInt boundary bug ('int' object has no attribute 'meta') with dynamic 4D global_mod
        _dynamo.config.optimize_ddp = False
        self.adaln_single = torch.compile(self.adaln_single, mode=mode, dynamic=dynamic)
        for i, blk in enumerate(self.blocks):
            self.blocks[i] = torch.compile(blk, mode=mode, dynamic=dynamic)
        return self

    def count_params(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        routed_total = sum(
            blk.moe.w_gate_up.numel() + blk.moe.w_down_exp.numel() for blk in self.blocks
        )
        routed_active = int(routed_total * (self.cfg.top_k / self.cfg.num_routed_experts))
        active = (total - routed_total) + routed_active
        return total, active

    def _patchify(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        b, c, h, w = x.shape
        p = self.cfg.patch_size
        gh, gw = h // p, w // p
        if p == 1:
            tokens = x.flatten(2).transpose(1, 2).contiguous()
        else:
            tokens = x.view(b, c, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).reshape(b, gh * gw, c * p * p)
        return self.in_proj(tokens), gh, gw

    def _unpatchify(self, tokens: torch.Tensor, gh: int, gw: int, return_unc: bool = False):
        b = tokens.size(0)
        p = self.cfg.patch_size
        c = self.cfg.vae_channels
        tok_norm = F.rms_norm(tokens.float(), (tokens.size(-1),), eps=1e-6).to(tokens.dtype)
        out = self.out_proj(tok_norm)
        if p == 1:
            v_pred = out.transpose(1, 2).reshape(b, c, gh, gw)
        else:
            v_pred = out.view(b, gh, gw, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, c, gh * p, gw * p)
        if return_unc:
            if self.unc_head is None:
                raise RuntimeError("return_unc=True requires cfg.patch_forcing=True")
            logvar = self.unc_head(tok_norm).transpose(1, 2).reshape(b, 1, gh, gw)
            return v_pred, logvar
        return v_pred

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        ctx: torch.Tensor,
        pos_map: torch.Tensor | None = None,
        addon_info: torch.Tensor | None = None,
        tread_rate: float | None = None,
        return_unc: bool = False,
    ):
        b = x.size(0)
        vis_tok, gh, gw = self._patchify(x)
        if pos_map is None:
            pos_map = make_axial_pos(gh, gw, dtype=vis_tok.dtype, device=x.device).unsqueeze(0).expand(b, -1, -1)
        else:
            pos_map = pos_map.to(device=x.device, dtype=vis_tok.dtype)

        txt_tok = self.text_proj(ctx.to(dtype=vis_tok.dtype))
        if self.cfg.edm2_mp:
            d = vis_tok.size(-1)
            vis_tok = F.rms_norm(vis_tok.float(), (d,), eps=1e-6).to(vis_tok.dtype)
            txt_tok = F.rms_norm(txt_tok.float(), (d,), eps=1e-6).to(vis_tok.dtype)
        t_txt = txt_tok.size(1)
        n_vis = vis_tok.size(1)
        h = torch.cat([txt_tok, vis_tok], dim=1)

        if t.ndim >= 2 and t.numel() == b * n_vis:
            t_vis = t.reshape(b, n_vis)
            t_scalar = t_vis.mean(dim=1)
            # Compute AdaLN once for [summary_txt_t, t_vis] then expand summary across t_txt tokens
            mod_1_vis = self.adaln_single(torch.cat([t_scalar[:, None], t_vis], dim=1), addon_info=addon_info)
            mod_txt = mod_1_vis[:, :1].expand(b, t_txt, 6, -1)
            mod_vis = mod_1_vis[:, 1:]
            global_mod = torch.cat([mod_txt, mod_vis], dim=1)  # [B, T_txt + N_vis, 6, d]
        else:
            t_scalar = t.reshape(b)
            global_mod = self.adaln_single(t_scalar, addon_info=addon_info)  # [B, 6, d]

        rate = self.cfg.tread_rate if tread_rate is None else float(tread_rate)
        do_tread = (
            self.training
            and rate > 0.0
            and 0 < self.cfg.tread_start < self.cfg.tread_end < len(self.blocks)
        )
        dropped_vis = None
        keep_idx = None
        drop_idx = None
        cur_pos = pos_map
        cur_mod = global_mod

        for i, blk in enumerate(self.blocks):
            if do_tread and i == self.cfg.tread_start:
                k_keep = max(1, n_vis - int(n_vis * rate))
                perm = torch.rand(b, n_vis, device=h.device).argsort(dim=1)
                keep_idx = perm[:, :k_keep]
                drop_idx = perm[:, k_keep:]
                h_txt, h_vis = h[:, :t_txt, :], h[:, t_txt:, :]
                d = h.size(-1)
                h_vis_keep = torch.gather(h_vis, 1, keep_idx.unsqueeze(-1).expand(-1, -1, d))
                dropped_vis = torch.gather(h_vis, 1, drop_idx.unsqueeze(-1).expand(-1, -1, d))
                cur_pos = torch.gather(pos_map, 1, keep_idx.unsqueeze(-1).expand(-1, -1, pos_map.size(-1)))
                h = torch.cat([h_txt, h_vis_keep], dim=1)
                if global_mod.ndim == 4:
                    mod_txt_s, mod_vis_s = global_mod[:, :t_txt], global_mod[:, t_txt:]
                    mod_vis_keep = torch.gather(
                        mod_vis_s, 1, keep_idx[:, :, None, None].expand(-1, -1, 6, d)
                    )
                    cur_mod = torch.cat([mod_txt_s, mod_vis_keep], dim=1)

            if self.grad_ckpt and self.training:
                h = checkpoint(blk, h, cur_mod, cur_pos, t_txt, t_scalar, use_reentrant=False)
            else:
                h = blk(h, cur_mod, cur_pos, t_txt, t_scalar=t_scalar)

            if do_tread and i == self.cfg.tread_end - 1:
                h_txt_out, h_vis_out = h[:, :t_txt, :], h[:, t_txt:, :]
                d = h.size(-1)
                vis_full = torch.empty((b, n_vis, d), device=h.device, dtype=h.dtype)
                vis_full.scatter_(1, keep_idx.unsqueeze(-1).expand(-1, -1, d), h_vis_out)
                vis_full.scatter_(1, drop_idx.unsqueeze(-1).expand(-1, -1, d), dropped_vis.to(h.dtype))
                h = torch.cat([h_txt_out, vis_full], dim=1)
                cur_pos = pos_map
                cur_mod = global_mod

        vis_out = h[:, t_txt:, :]
        return self._unpatchify(vis_out, gh, gw, return_unc=return_unc)

    @torch.no_grad()
    def normalize_edm2_weights(self):
        """EDM2 forced weight normalization: project hidden linear & routed expert rows to unit L2 norm."""
        for blk in self.blocks:
            orig = getattr(blk, "_orig_mod", blk)
            for p in (
                orig.attn.qkv.weight,
                orig.attn.proj.weight,
                orig.moe.shared_gate_up.weight,
                orig.moe.shared_down.weight,
                orig.moe.w_down.weight,
                orig.moe.w_up.weight,
                orig.moe.w_gate_up,
                orig.moe.w_down_exp,
            ):
                norm = p.data.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
                p.data.copy_((p.data.float() / norm).to(p.dtype))

    @torch.no_grad()
    def reset_expert_biases(self):
        for blk in self.blocks:
            blk.moe.expert_bias.zero_()

    @torch.no_grad()
    def update_expert_biases(self, gamma: float = 1e-3, distributed: bool = False) -> dict[str, float]:
        if gamma <= 0.0:
            for blk in self.blocks:
                blk.moe.step_counts.zero_()
                blk.moe.bucket_counts.zero_()
                blk.moe.qb_target_sum.zero_()
                blk.moe.qb_target_n.zero_()
            return {}

        # Batch all 24 layers into 1 stacked all_reduce instead of 48 sequential NCCL barriers
        counts_stack = torch.stack([blk.moe.step_counts for blk in self.blocks], dim=0)  # [L, N]
        if distributed and torch.distributed.is_initialized():
            torch.distributed.all_reduce(counts_stack, op=torch.distributed.ReduceOp.SUM)

        qb_targets = None
        if self.cfg.use_logit_qb:
            n_obs = float(self.blocks[0].moe.qb_target_n.item())
            if n_obs > 0.0:
                qb_targets = torch.stack(
                    [blk.moe.qb_target_sum / blk.moe.qb_target_n.clamp_min(1.0) for blk in self.blocks], dim=0
                )  # [L, N]
                if distributed and torch.distributed.is_initialized():
                    torch.distributed.all_reduce(qb_targets, op=torch.distributed.ReduceOp.AVG)

        c_f = counts_stack.float()
        mean_c = c_f.mean(dim=-1, keepdim=True)  # [L, 1]
        valid = mean_c.squeeze(-1) > 0
        alpha = min(1.0, float(self.cfg.qb_alpha))

        for i, blk in enumerate(self.blocks):
            moe = blk.moe
            if valid[i]:
                if qb_targets is not None:
                    moe.expert_bias.lerp_(qb_targets[i], alpha)
                else:
                    delta = torch.sign(mean_c[i] - c_f[i])
                    moe.expert_bias.add_(float(gamma) * delta)
            moe.step_counts.zero_()
            moe.bucket_counts.zero_()
            moe.qb_target_sum.zero_()
            moe.qb_target_n.zero_()

        max_to_mean = (c_f.max(dim=-1).values / (mean_c.squeeze(-1) + 1e-6)).mean().item()
        min_to_mean = (c_f.min(dim=-1).values / (mean_c.squeeze(-1) + 1e-6)).mean().item()
        dead_avg = (counts_stack == 0).sum().float().item() / float(len(self.blocks))
        return {
            "moe/max_to_mean_load": float(max_to_mean),
            "moe/min_to_mean_load": float(min_to_mean),
            "moe/dead_experts_avg": float(dead_avg),
        }
