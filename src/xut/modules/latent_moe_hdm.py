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
    from .triton_attn_prep import triton_qkv_qknorm_rope as _triton_qkv_qknorm_rope
except Exception:
    _triton_qkv_qknorm_rope = None

try:
    from .triton_adaln import (
        triton_adaln_rmsnorm as _triton_adaln_rmsnorm,
        triton_adaln_rmsnorm_per_token as _triton_adaln_rmsnorm_pt,
        triton_gated_residual as _triton_gated_residual,
        triton_gated_residual_per_token as _triton_gated_residual_pt,
    )
except Exception:
    _triton_adaln_rmsnorm = None
    _triton_adaln_rmsnorm_pt = None
    _triton_gated_residual = None
    _triton_gated_residual_pt = None

try:
    from .triton_grouped_gemm import (
        triton_grouped_linear as _triton_grouped_linear,
        triton_grouped_linear_swiglu as _triton_grouped_linear_swiglu,
        triton_hist_128 as _triton_hist_128,
        triton_moe_ffn_swiglu as _triton_moe_ffn_swiglu,
        triton_moe_permute as _triton_moe_permute,
        triton_moe_weighted_unpermute as _triton_moe_weighted_unpermute,
        triton_swiglu as _triton_swiglu,
    )
except Exception:
    _triton_grouped_linear = None
    _triton_grouped_linear_swiglu = None
    _triton_hist_128 = None
    _triton_moe_ffn_swiglu = None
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
    qb_alpha: float = 1.0
    qb_hist_bins: int = 1000
    qb_hist_min: float = -12.0
    qb_hist_max: float = 12.0
    qb_subsample: int = 2048
    fp8_moe: bool = False
    edm2_mp: bool = False
    use_res_cnn: bool = False
    res_cnn_dim: int = 256
    use_patch_forcing: bool = False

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
        # Supports global t: [B] -> [B, 6, d] and per-patch t: [B, N] -> [B, N, 6, d]
        if t.ndim == 1:
            t_emb = self.time_embed(t.float())
            if self.addon_proj is not None and addon_info is not None:
                if addon_info.ndim == 1:
                    addon_info = addon_info[:, None]
                t_emb = t_emb + self.addon_proj(addon_info.float())
            mod = self.global_mod(F.silu(t_emb))
            return mod.view(t_emb.size(0), 6, -1)

        b = t.size(0)
        n = t.numel() // b
        t_emb = self.time_embed(t.reshape(-1).float()).view(b, n, -1)
        if self.addon_proj is not None and addon_info is not None:
            if addon_info.ndim == 1:
                addon_info = addon_info[:, None]
            t_emb = t_emb + self.addon_proj(addon_info.float())[:, None, :]
        mod = self.global_mod(F.silu(t_emb))
        return mod.view(b, n, 6, -1)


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

    @torch.compiler.disable
    def _fused_qkv_prep(self, qkv_5d: torch.Tensor, pos_map: torch.Tensor, t_txt: int | None = None):
        if t_txt is None:
            t_txt = qkv_5d.size(1) - pos_map.size(1)
        return _triton_qkv_qknorm_rope(qkv_5d, self.q_norm.weight, self.k_norm.weight, pos_map, self.rope.freqs, t_txt, 1e-6)

    def forward(self, h: torch.Tensor, pos_map: torch.Tensor, t_txt: int | None = None) -> torch.Tensor:
        b, seq_len, d = h.shape
        qkv_5d = self.qkv(h).view(b, seq_len, 3, self.num_heads, self.head_dim)
        half_rot = self.rope.freqs.shape[1] * self.rope.freqs.shape[2]
        if (
            _triton_qkv_qknorm_rope is not None
            and h.is_cuda
            and self.head_dim == 64
            and self.rope.start_index == 0
            and half_rot * 2 == self.head_dim
        ):
            q_h, k_h, v_h = self._fused_qkv_prep(qkv_5d, pos_map, t_txt)
            attn = F.scaled_dot_product_attention(q_h, k_h, v_h, is_causal=False)
            return self.proj(attn.transpose(1, 2).reshape(b, seq_len, d))

        if t_txt is None:
            t_txt = seq_len - pos_map.size(1)

        # Fallback path (CPU / non-64 head_dim)
        q, k, v = qkv_5d.unbind(dim=2)
        q = self.q_norm(q)
        k = self.k_norm(k)

        if self.rope.start_index == 0 and half_rot * 2 == self.head_dim:
            angles = (pos_map[..., None, None, :].float() * self.rope.freqs.float().exp()).flatten(-2, -1)
            cos = angles.cos().to(q.dtype)
            sin = angles.sin().to(q.dtype)
            if t_txt > 0:
                q_txt, q_vis = q[:, :t_txt], q[:, t_txt:]
                k_txt, k_vis = k[:, :t_txt], k[:, t_txt:]
                qv0, qv1 = q_vis.unflatten(-1, (-1, 2)).unbind(-1)
                kv0, kv1 = k_vis.unflatten(-1, (-1, 2)).unbind(-1)
                q_vis = torch.stack((qv0 * cos - qv1 * sin, qv1 * cos + qv0 * sin), dim=-1).flatten(-2)
                k_vis = torch.stack((kv0 * cos - kv1 * sin, kv1 * cos + kv0 * sin), dim=-1).flatten(-2)
                q = torch.cat([q_txt, q_vis], dim=1)
                k = torch.cat([k_txt, k_vis], dim=1)
            else:
                q0, q1 = q.unflatten(-1, (-1, 2)).unbind(-1)
                k0, k1 = k.unflatten(-1, (-1, 2)).unbind(-1)
                q = torch.stack((q0 * cos - q1 * sin, q1 * cos + q0 * sin), dim=-1).flatten(-2)
                k = torch.stack((k0 * cos - k1 * sin, k1 * cos + k0 * sin), dim=-1).flatten(-2)
        else:
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            if t_txt > 0:
                q = torch.cat([q[:, :, :t_txt, :], self.rope(q[:, :, t_txt:, :], pos_map)], dim=2)
                k = torch.cat([k[:, :, :t_txt, :], self.rope(k[:, :, t_txt:, :], pos_map)], dim=2)
            else:
                q = self.rope(q, pos_map)
                k = self.rope(k, pos_map)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)

        attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=False)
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
        self.qb_hist_bins = int(cfg.qb_hist_bins)
        self.qb_hist_min = float(cfg.qb_hist_min)
        self.qb_hist_max = float(cfg.qb_hist_max)
        self.fp8_moe = bool(cfg.fp8_moe)
        self.edm2_mp = bool(cfg.edm2_mp)
        self.record_qb = True
        self._has_qb_obs = False

        # Shared / Dense SwiGLU expert in full dim d
        self.shared_gate_up = nn.Linear(d, 2 * ms, bias=False)
        self.shared_down = nn.Linear(ms, d, bias=False)

        if n_exp > 0:
            # FP32 router in full dim d
            self.router_weight = nn.Parameter(torch.randn(n_exp, d, dtype=torch.float32) * 0.02)
            self.register_buffer("expert_bias", torch.zeros(n_exp, dtype=torch.float32))
            self.register_buffer("step_counts", torch.zeros(n_exp, dtype=torch.long), persistent=False)
            self.register_buffer("bucket_counts", torch.zeros(3, n_exp, dtype=torch.long), persistent=False)
            self.register_buffer("qb_hist", torch.zeros(n_exp, self.qb_hist_bins, dtype=torch.int32), persistent=False)
            self.register_buffer("qb_hist_n", torch.zeros(1, dtype=torch.int64), persistent=False)
            self.register_buffer("qb_k_sum", torch.zeros(1, dtype=torch.int64), persistent=False)
            self.register_buffer("_exp_bin_offset", torch.arange(n_exp, dtype=torch.long).unsqueeze(0) * self.qb_hist_bins, persistent=False)

            # Latent projections for routed path
            self.w_down = nn.Linear(d, ell, bias=False)
            self.w_up = nn.Linear(ell, d, bias=False)

            # Packed 3D routed expert weights in latent space (ell=512, m=576)
            self.w_gate_up = nn.Parameter(torch.randn(n_exp, 2 * m, ell) * 0.02)
            self.w_down_exp = nn.Parameter(torch.randn(n_exp, ell, m) * 0.02)
        else:
            self.router_weight = None
            self.w_down = None
            self.w_up = None
            self.w_gate_up = None
            self.w_down_exp = None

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
        top_k: int | None = None,
    ):
        n_exp = self.num_routed_experts
        if counts is None:
            if n_exp == 128 and _triton_hist_128 is not None and logits.is_cuda:
                counts = _triton_hist_128(topk_idx.reshape(-1).to(torch.int32))
            else:
                flat_idx = topk_idx.reshape(-1).to(torch.int64)
                counts = torch.zeros(n_exp, device=logits.device, dtype=torch.int64)
                counts.scatter_add_(0, flat_idx, torch.ones_like(flat_idx))
        self.step_counts.add_(counts)

        if self.use_logit_qb and self.record_qb:
            # Exact per-token threshold tau_{t,-e} on a subsampled token slice for interval QB
            m_tot = logits.size(0) * logits.size(1)
            log_2d = logits.reshape(m_tot, n_exp)
            sel_2d = sel_scores.reshape(m_tot, n_exp)
            if m_tot > self.qb_subsample:
                sub_idx = torch.randint(0, m_tot, (self.qb_subsample,), device=logits.device)
                log_2d = log_2d[sub_idx]
                sel_2d = sel_2d[sub_idx]

            k = self.top_k if top_k is None else int(top_k)
            top_vals = torch.topk(sel_2d, k=k + 1, dim=-1).values  # [S, K+1]
            tau_k = top_vals[:, k - 1 : k]  # threshold for non-selected experts
            tau_kp1 = top_vals[:, k : k + 1]  # threshold for selected experts
            is_sel = sel_2d >= tau_k
            tau = torch.where(is_sel, tau_kp1, tau_k)
            margins = log_2d - tau  # [S, N]

            # Accumulate per-expert 1000-bin histogram across all microbatches (global quantile on update)
            n_bins = self.qb_hist_bins
            inv_bw = float(n_bins) / (self.qb_hist_max - self.qb_hist_min)
            bin_idx = ((margins - self.qb_hist_min) * inv_bw).floor().long().clamp(0, n_bins - 1)
            flat_bin = (self._exp_bin_offset + bin_idx).reshape(-1)
            self.qb_hist.view(-1).scatter_add_(0, flat_bin, torch.ones_like(flat_bin, dtype=torch.int32))
            self.qb_hist_n.add_(margins.size(0))
            self.qb_k_sum.add_(margins.size(0) * k)
            self._has_qb_obs = True

    def route(
        self,
        h: torch.Tensor,
        t_scalar: torch.Tensor | None = None,
        record_stats: bool = True,
        top_k: int | None = None,
    ):
        k_act = self.top_k if top_k is None else int(top_k)
        logits = F.linear(h.float(), self.router_weight.float())  # [B, T, N]
        scores = torch.sigmoid(logits)
        if self.use_logit_qb:
            sel_scores = logits + self.expert_bias[None, None, :]
        else:
            sel_scores = scores + self.expert_bias[None, None, :]
        topk_idx = torch.topk(sel_scores, k=k_act, dim=-1).indices  # [B, T, K]
        weights = scores.gather(-1, topk_idx)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-6)

        if self.training and record_stats:
            self._record_routing_stats(logits, sel_scores, topk_idx, t_scalar, top_k=k_act)
        return topk_idx, weights.to(h.dtype), logits, sel_scores

    @torch.compiler.disable
    def _run_triton_moe(
        self,
        z: torch.Tensor,
        weights_2d: torch.Tensor,
        sorted_tok: torch.Tensor,
        order: torch.Tensor,
        counts: torch.Tensor,
        top_k: int | None = None,
    ) -> torch.Tensor:
        k_act = self.top_k if top_k is None else int(top_k)
        n_exp_tok = order.numel()
        inv_order = torch.empty(n_exp_tok, device=z.device, dtype=torch.int32)
        inv_order[order] = torch.arange(n_exp_tok, device=z.device, dtype=torch.int32)
        inv_order_2d = inv_order.view(z.size(0), k_act)

        z_sorted = _triton_moe_permute(z, sorted_tok, inv_order_2d, k_act)
        offs = counts.cumsum(0, dtype=torch.int32)
        w1 = self.w_gate_up if self.w_gate_up.dtype == z_sorted.dtype else self.w_gate_up.to(z_sorted.dtype)
        w2 = self.w_down_exp if self.w_down_exp.dtype == z_sorted.dtype else self.w_down_exp.to(z_sorted.dtype)
        if not self.fp8_moe and _triton_moe_ffn_swiglu is not None:
            out_sorted = _triton_moe_ffn_swiglu(z_sorted, w1, w2, offs, mp_silu=self.edm2_mp)
        elif not self.fp8_moe and _triton_grouped_linear_swiglu is not None:
            h_e = _triton_grouped_linear_swiglu(z_sorted, w1, offs, mp_silu=self.edm2_mp)
            out_sorted = _triton_grouped_linear(h_e, w2, offs, use_fp8=False)
        else:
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

    def forward(
        self,
        h: torch.Tensor,
        t_scalar: torch.Tensor | None = None,
        top_k: int | None = None,
    ) -> torch.Tensor:
        y_shared = self._compute_shared(h)
        if self.num_routed_experts == 0:
            return y_shared
        b, seq_len, _ = h.shape
        k_act = self.top_k if top_k is None else int(top_k)

        topk_idx, weights, logits, sel_scores = self.route(
            h, t_scalar=t_scalar, record_stats=False, top_k=k_act
        )  # [B, T, K]
        z = self.w_down(h).reshape(b * seq_len, self.latent_dim)  # [M, ell]

        # Token-sorted expert dispatch (int32 indices halve radix-sort bandwidth; zero-sync scatter_add_ counts)
        flat_exp = topk_idx.reshape(-1).to(torch.int32)  # [M * K]
        flat_tok = (
            torch.arange(b * seq_len, device=h.device, dtype=torch.int32)
            .unsqueeze(1)
            .expand(-1, k_act)
            .reshape(-1)
        )

        order = torch.argsort(flat_exp, stable=False)
        sorted_tok = flat_tok[order]

        if self.num_routed_experts == 128 and _triton_hist_128 is not None and h.is_cuda:
            counts = _triton_hist_128(flat_exp)
        else:
            flat_exp_i64 = flat_exp.to(torch.int64)
            counts = torch.zeros(self.num_routed_experts, device=h.device, dtype=torch.int64)
            counts.scatter_add_(0, flat_exp_i64, torch.ones_like(flat_exp_i64))
        if self.training:
            self._record_routing_stats(logits, sel_scores, topk_idx, t_scalar, counts=counts, top_k=k_act)

        if _triton_grouped_linear is not None and z.is_cuda:
            z_out = self._run_triton_moe(
                z, weights.reshape(b * seq_len, k_act), sorted_tok, order, counts, top_k=k_act
            )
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

    @torch.compiler.disable
    def _fused_adaln_rmsnorm(self, h: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        return _triton_adaln_rmsnorm(h, scale, shift, 1e-6)

    @torch.compiler.disable
    def _fused_gated_residual(self, h: torch.Tensor, out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return _triton_gated_residual(h, out, gate)

    @torch.compiler.disable
    def _fused_adaln_rmsnorm_pt(
        self, h: torch.Tensor, mscale: torch.Tensor, mshift: torch.Tensor, tscale: torch.Tensor, tshift: torch.Tensor
    ) -> torch.Tensor:
        return _triton_adaln_rmsnorm_pt(h, mscale, mshift, tscale, tshift, 1e-6)

    @torch.compiler.disable
    def _fused_gated_residual_pt(
        self, h: torch.Tensor, out: torch.Tensor, mgate: torch.Tensor, tgate: torch.Tensor
    ) -> torch.Tensor:
        return _triton_gated_residual_pt(h, out, mgate, tgate)

    def forward(
        self,
        h: torch.Tensor,
        global_mod: torch.Tensor | tuple[torch.Tensor, ...],
        pos_map: torch.Tensor,
        t_txt: int | None = None,
        t_scalar: torch.Tensor | None = None,
        top_k: int | None = None,
    ) -> torch.Tensor:
        d = h.size(-1)
        per_token = isinstance(global_mod, tuple) or global_mod.ndim == 4  # Patch Forcing per-token mod

        if per_token:
            m0, m1, m2, m3, m4, m5 = global_mod if isinstance(global_mod, tuple) else global_mod.unbind(dim=0)
            if not self.edm2_mp and _triton_adaln_rmsnorm_pt is not None and _triton_gated_residual_pt is not None and h.is_cuda:
                tbl = self.scale_shift_table[0]  # [6, d]
                h_attn_in = self._fused_adaln_rmsnorm_pt(h, m1, m0, tbl[1], tbl[0])
                attn_out = self.attn(h_attn_in, pos_map=pos_map, t_txt=t_txt)
                h = self._fused_gated_residual_pt(h, attn_out, m2, tbl[2])

                h_mlp_in = self._fused_adaln_rmsnorm_pt(h, m4, m3, tbl[4], tbl[3])
                mlp_out = self.moe(h_mlp_in, t_scalar=t_scalar, top_k=top_k)
                h = self._fused_gated_residual_pt(h, mlp_out, m5, tbl[5])
                return h

            tbl = self.scale_shift_table[0].float()
            shift_msa = m0.float() + tbl[0]
            scale_msa = m1.float() + tbl[1]
            gate_msa = m2.float() + tbl[2]
            shift_mlp = m3.float() + tbl[3]
            scale_mlp = m4.float() + tbl[4]
            gate_mlp = m5.float() + tbl[5]
            h_norm1 = F.rms_norm(h.float(), (d,), eps=1e-6)
            h_attn_in = (h_norm1 * (1.0 + scale_msa) + shift_msa).to(h.dtype)
            attn_out = self.attn(h_attn_in, pos_map=pos_map, t_txt=t_txt)
            h = (h.float() + gate_msa * attn_out.float()).to(h.dtype)

            h_norm2 = F.rms_norm(h.float(), (d,), eps=1e-6)
            h_mlp_in = (h_norm2 * (1.0 + scale_mlp) + shift_mlp).to(h.dtype)
            mlp_out = self.moe(h_mlp_in, t_scalar=t_scalar, top_k=top_k)
            h = (h.float() + gate_mlp * mlp_out.float()).to(h.dtype)
            return h

        # Modulations in FP32 for stability
        mod = global_mod.float() + self.scale_shift_table.float()
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.unbind(dim=1)

        if self.edm2_mp:
            h_norm1 = F.rms_norm(h.float(), (d,), eps=1e-6)
            h_attn_in = (h_norm1 * (1.0 + torch.tanh(scale_msa)[:, None, :]) + torch.tanh(shift_msa)[:, None, :]).to(h.dtype)
            attn_out = self.attn(h_attn_in, pos_map=pos_map, t_txt=t_txt)
            attn_norm = F.rms_norm(attn_out.float(), (d,), eps=1e-6)
            t_msa = torch.sigmoid(gate_msa - 2.0)[:, None, :]
            h = (((1.0 - t_msa) * h.float() + t_msa * attn_norm) * torch.rsqrt((1.0 - t_msa).square() + t_msa.square() + 1e-8)).to(h.dtype)

            h_norm2 = F.rms_norm(h.float(), (d,), eps=1e-6)
            h_mlp_in = (h_norm2 * (1.0 + torch.tanh(scale_mlp)[:, None, :]) + torch.tanh(shift_mlp)[:, None, :]).to(h.dtype)
            mlp_out = self.moe(h_mlp_in, t_scalar=t_scalar, top_k=top_k)
            mlp_norm = F.rms_norm(mlp_out.float(), (d,), eps=1e-6)
            t_mlp = torch.sigmoid(gate_mlp - 2.0)[:, None, :]
            h = (((1.0 - t_mlp) * h.float() + t_mlp * mlp_norm) * torch.rsqrt((1.0 - t_mlp).square() + t_mlp.square() + 1e-8)).to(h.dtype)
            return h

        if _triton_adaln_rmsnorm is not None and _triton_gated_residual is not None and h.is_cuda:
            h_attn_in = self._fused_adaln_rmsnorm(h, scale_msa, shift_msa)
            attn_out = self.attn(h_attn_in, pos_map=pos_map, t_txt=t_txt)
            h = self._fused_gated_residual(h, attn_out, gate_msa)

            h_mlp_in = self._fused_adaln_rmsnorm(h, scale_mlp, shift_mlp)
            mlp_out = self.moe(h_mlp_in, t_scalar=t_scalar, top_k=top_k)
            h = self._fused_gated_residual(h, mlp_out, gate_mlp)
            return h

        h_norm1 = F.rms_norm(h.float(), (d,), eps=1e-6)
        h_attn_in = (h_norm1 * (1.0 + scale_msa[:, None, :]) + shift_msa[:, None, :]).to(h.dtype)
        attn_out = self.attn(h_attn_in, pos_map=pos_map, t_txt=t_txt)
        h = (h.float() + gate_msa[:, None, :] * attn_out.float()).to(h.dtype)

        h_norm2 = F.rms_norm(h.float(), (d,), eps=1e-6)
        h_mlp_in = (h_norm2 * (1.0 + scale_mlp[:, None, :]) + shift_mlp[:, None, :]).to(h.dtype)
        mlp_out = self.moe(h_mlp_in, t_scalar=t_scalar, top_k=top_k)
        h = (h.float() + gate_mlp[:, None, :] * mlp_out.float()).to(h.dtype)
        return h


class TinyResCNN(nn.Module):
    """Zero-initialized residual bottleneck CNN (1x1 -> 3x3 -> 3x3 -> 1x1) for local 2D spatial mixing."""

    def __init__(self, dim: int, hidden: int = 256):
        super().__init__()
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.conv_in = nn.Conv2d(dim, hidden, kernel_size=1, bias=False)
        self.conv1 = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=False)
        self.conv_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=False)
        nn.init.zeros_(self.conv_out.weight)

    def forward(self, tokens: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        b, _, d = tokens.shape
        x = self.norm(tokens).transpose(1, 2).reshape(b, d, gh, gw)
        h = F.silu(self.conv_in(x))
        h = F.silu(self.conv1(h))
        h = F.silu(self.conv2(h))
        delta = self.conv_out(h).flatten(2).transpose(1, 2)
        return tokens + delta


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
        self.res_cnn = TinyResCNN(d, cfg.res_cnn_dim) if cfg.use_res_cnn else None
        self.text_proj = nn.Linear(cfg.text_in_dim, d)
        self.adaln_single = AdaLNSingle(d, addon_info_dim=cfg.addon_info_dim)
        self.blocks = nn.ModuleList([LatentMoEDiTBlock(cfg) for _ in range(cfg.num_layers)])
        self.out_proj = nn.Linear(d, cfg.patch_in_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # Patch Forcing lightweight per-patch difficulty (log-variance) head (<0.01% params)
        if cfg.use_patch_forcing:
            self.logvar_head = nn.Linear(d, 1)
            nn.init.zeros_(self.logvar_head.weight)
            nn.init.zeros_(self.logvar_head.bias)
        else:
            self.logvar_head = None

        self.grad_ckpt = False

    def set_grad_ckpt(self, enabled: bool):
        self.grad_ckpt = bool(enabled)

    def set_record_qb(self, enabled: bool):
        flag = bool(enabled)
        for blk in self.blocks:
            orig = getattr(blk, "_orig_mod", blk)
            orig.moe.record_qb = flag

    def cast_experts_dtype(self, dtype: torch.dtype):
        """Store packed 3D routed expert weights natively in BF16 (zero forward cast for F.grouped_mm)."""
        if self.cfg.num_routed_experts == 0:
            return
        for blk in self.blocks:
            blk.moe.w_gate_up.data = blk.moe.w_gate_up.data.to(dtype)
            blk.moe.w_down_exp.data = blk.moe.w_down_exp.data.to(dtype)

    def compile_blocks(self, mode: str = "default", dynamic: bool = True):
        from torch import _dynamo

        _dynamo.config.cache_size_limit = max(getattr(_dynamo.config, "cache_size_limit", 8), 64)
        _dynamo.config.recompile_limit = max(getattr(_dynamo.config, "recompile_limit", 8), 64)
        self.adaln_single = torch.compile(self.adaln_single, mode=mode, dynamic=dynamic)
        for i, blk in enumerate(self.blocks):
            self.blocks[i] = torch.compile(blk, mode=mode, dynamic=dynamic)
        return self

    def count_params(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        if self.cfg.num_routed_experts == 0:
            return total, total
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
        vis_tok = self.in_proj(tokens)
        if self.res_cnn is not None:
            vis_tok = self.res_cnn(vis_tok, gh, gw)
        return vis_tok, gh, gw

    def _unpatchify(self, tokens: torch.Tensor, gh: int, gw: int, return_logvar: bool = False):
        b = tokens.size(0)
        p = self.cfg.patch_size
        c = self.cfg.vae_channels
        normed = F.rms_norm(tokens.float(), (tokens.size(-1),), eps=1e-6).to(tokens.dtype)
        out = self.out_proj(normed)
        if p == 1:
            v_out = out.transpose(1, 2).reshape(b, c, gh, gw)
        else:
            v_out = out.view(b, gh, gw, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, c, gh * p, gw * p)
        if return_logvar:
            if self.logvar_head is None:
                raise RuntimeError("return_logvar=True requires LatentMoEConfig(use_patch_forcing=True)")
            logvar = self.logvar_head(normed).transpose(1, 2).reshape(b, 1, gh, gw)
            return v_out, logvar
        return v_out

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        ctx: torch.Tensor,
        pos_map: torch.Tensor | None = None,
        addon_info: torch.Tensor | None = None,
        tread_rate: float | None = None,
        return_logvar: bool = False,
        top_k: int | None = None,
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

        per_patch_t = t.ndim >= 2
        if per_patch_t:
            t_vis = t.reshape(b, n_vis)
            t_txt_mean = t_vis.mean(dim=1)
            # Layout [6, B, T, d] contiguous so each mod[k] is contiguous [B, T, d] (zero slice_backward overhead)
            vis_mod = self.adaln_single(t_vis, addon_info=addon_info).to(vis_tok.dtype).permute(2, 0, 1, 3)  # [6, B, N_vis, d]
            txt_mod = (
                self.adaln_single(t_txt_mean, addon_info=addon_info)
                .to(vis_tok.dtype)
                .permute(1, 0, 2)
                .unsqueeze(2)
                .expand(6, b, t_txt, vis_tok.size(-1))
            )
            global_mod = torch.cat([txt_mod, vis_mod], dim=2).contiguous()  # [6, B, T_tot, d]
            t_for_routing = t_txt_mean
        else:
            global_mod = self.adaln_single(t, addon_info=addon_info)
            t_for_routing = t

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
        full_mod_arg = global_mod.unbind(dim=0) if per_patch_t else global_mod
        cur_mod = full_mod_arg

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
                if per_patch_t:
                    mod_txt, mod_vis = global_mod[:, :, :t_txt], global_mod[:, :, t_txt:]
                    mod_vis_keep = torch.gather(mod_vis, 2, keep_idx[None, :, :, None].expand(6, -1, -1, d))
                    cur_mod = torch.cat([mod_txt, mod_vis_keep], dim=2).contiguous().unbind(dim=0)

            if self.grad_ckpt and self.training:
                h = checkpoint(blk, h, cur_mod, cur_pos, None, t_for_routing, top_k, use_reentrant=False)
            else:
                h = blk(h, cur_mod, cur_pos, None, t_scalar=t_for_routing, top_k=top_k)

            if do_tread and i == self.cfg.tread_end - 1:
                h_txt_out, h_vis_out = h[:, :t_txt, :], h[:, t_txt:, :]
                d = h.size(-1)
                vis_full = torch.empty((b, n_vis, d), device=h.device, dtype=h.dtype)
                vis_full.scatter_(1, keep_idx.unsqueeze(-1).expand(-1, -1, d), h_vis_out)
                vis_full.scatter_(1, drop_idx.unsqueeze(-1).expand(-1, -1, d), dropped_vis.to(h.dtype))
                h = torch.cat([h_txt_out, vis_full], dim=1)
                cur_pos = pos_map
                cur_mod = full_mod_arg

        vis_out = h[:, t_txt:, :]
        return self._unpatchify(vis_out, gh, gw, return_logvar=return_logvar)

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
        if self.cfg.num_routed_experts == 0:
            return
        for blk in self.blocks:
            blk.moe.expert_bias.zero_()

    @torch.no_grad()
    def update_expert_biases(self, gamma: float = 1e-3, distributed: bool = False, log_stats: bool = True) -> dict[str, float]:
        if self.cfg.num_routed_experts == 0:
            return {}
        orig_blocks = [getattr(blk, "_orig_mod", blk) for blk in self.blocks]
        if gamma <= 0.0:
            for blk in orig_blocks:
                blk.moe.step_counts.zero_()
                blk.moe.qb_hist.zero_()
                blk.moe.qb_hist_n.zero_()
                blk.moe.qb_k_sum.zero_()
                blk.moe._has_qb_obs = False
            return {}

        # Batch all 24 layers into 1 stacked all_reduce with zero CPU-GPU .item() stalls
        counts_stack = torch.stack([blk.moe.step_counts for blk in orig_blocks], dim=0)  # [L, N]
        if distributed and torch.distributed.is_initialized():
            torch.distributed.all_reduce(counts_stack, op=torch.distributed.ReduceOp.SUM)

        qb_targets = None
        if self.cfg.use_logit_qb and orig_blocks[0].moe._has_qb_obs:
            hist_stack = torch.stack([blk.moe.qb_hist for blk in orig_blocks], dim=0)  # [L, N, B]
            tot_n = torch.stack([blk.moe.qb_hist_n for blk in orig_blocks], dim=0).unsqueeze(-1)  # [L, 1, 1]
            tot_k = torch.stack([blk.moe.qb_k_sum for blk in orig_blocks], dim=0).unsqueeze(-1)  # [L, 1, 1]
            if distributed and torch.distributed.is_initialized():
                torch.distributed.all_reduce(hist_stack, op=torch.distributed.ReduceOp.SUM)
                torch.distributed.all_reduce(tot_n, op=torch.distributed.ReduceOp.SUM)
                torch.distributed.all_reduce(tot_k, op=torch.distributed.ReduceOp.SUM)
            cdf = hist_stack.float().cumsum(dim=-1) / tot_n.float().clamp_min(1.0)
            n_exp = float(self.cfg.num_routed_experts)
            q_uniform = (tot_k.float() / (tot_n.float().clamp_min(1.0) * n_exp)).squeeze(-1)  # [L, 1]
            q_min = (q_uniform * float(self.cfg.qb_low_mult)).clamp(1e-4, 0.99)
            q_max = torch.maximum(q_min, (q_uniform * float(self.cfg.qb_high_mult)).clamp(1e-4, 0.99))
            idx_low = (cdf >= (1.0 - q_min.unsqueeze(-1))).to(torch.int32).argmax(dim=-1)
            idx_high = (cdf >= (1.0 - q_max.unsqueeze(-1))).to(torch.int32).argmax(dim=-1)
            h_min = float(self.cfg.qb_hist_min)
            bw = (float(self.cfg.qb_hist_max) - h_min) / float(self.cfg.qb_hist_bins)
            b_low = -(h_min + (idx_low.float() + 0.5) * bw)
            b_high = -(h_min + (idx_high.float() + 0.5) * bw)
            qb_targets = torch.clamp(torch.zeros_like(b_low), min=b_low, max=b_high)

        c_f = counts_stack.float()
        mean_c = c_f.mean(dim=-1, keepdim=True)  # [L, 1]
        valid = mean_c > 0  # [L, 1] GPU bool mask (no host sync!)
        alpha = min(1.0, float(self.cfg.qb_alpha))

        for i, blk in enumerate(orig_blocks):
            moe = blk.moe
            if qb_targets is not None:
                upd = torch.lerp(moe.expert_bias, qb_targets[i], alpha)
            else:
                upd = moe.expert_bias + float(gamma) * torch.sign(mean_c[i] - c_f[i])
            moe.expert_bias.copy_(torch.where(valid[i], upd, moe.expert_bias))
            moe.step_counts.zero_()
            moe.qb_hist.zero_()
            moe.qb_hist_n.zero_()
            moe.qb_k_sum.zero_()
            moe._has_qb_obs = False

        if not log_stats:
            return {}

        stats_gpu = torch.stack([
            (c_f.max(dim=-1).values / (mean_c.squeeze(-1) + 1e-6)).mean(),
            (c_f.min(dim=-1).values / (mean_c.squeeze(-1) + 1e-6)).mean(),
            (counts_stack == 0).sum().float() / float(len(orig_blocks)),
        ]).cpu()
        return {
            "moe/max_to_mean_load": float(stats_gpu[0].item()),
            "moe/min_to_mean_load": float(stats_gpu[1].item()),
            "moe/dead_experts_avg": float(stats_gpu[2].item()),
        }
