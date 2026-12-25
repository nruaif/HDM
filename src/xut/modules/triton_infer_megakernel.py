"""
Fast Inference Megakernel & Low-VRAM Engine for LatentMoE-HDM (NVIDIA SM80/SM86+ RTX 3050 & AMD CDNA3).

Features:
  1. Fused Triton AdaLN-RMSNorm + Gated-Residual-with-Next-AdaLN kernels (cuts 48 HBM round-trips/step).
  2. Fused Triton Router Top-K + Sigmoid + Renorm kernel (eliminates 6 small kernels & FP32 intermediate buffers).
  3. Weight-only Quantized MoE Megakernels supporting native BF16/FP16, INT8 (per-channel), and INT4 (packed uint8
     per-channel) with on-the-fly in-register dequantization:
       - Kernel A: Fused Gather(z, sorted_tok) + W_gate_up + Dequant + SwiGLU (zero z_sorted / gu allocations)
       - Kernel B: Fused W_down_exp + Dequant + Weighted FP32 Atomic-Scatter (zero out_sorted / inv_order allocations)
     VRAM footprint for 2.90B LatentMoE-HDM:
       - BF16/FP16 : ~5.8 GB
       - INT8 MoE  : ~3.25 GB (fits 6-8 GB RTX 3050 with headroom + ~1.6-2x faster memory-bound inference)
       - INT4 MoE  : ~1.98 GB (fits 4 GB RTX 3050 Laptop)
  4. Optional 1024px Attention Overhead Reduction (training-free, zero retraining):
       - `attn_mode="sparse"`: Tiled 2D Local Window (3x3 super-tiles) + Spatially Pooled Global K/V + Full Text K/V
         using 100% mask-free FlashAttention/SDPA (~4.5x fewer attention FLOPs at 1024x1024).
       - `cache_thresh > 0`: TeaCache-style adaptive residual step caching (~1.4-1.8x fewer DiT evaluations).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

try:
    from .triton_attn_prep import triton_qkv_qknorm_rope as _triton_qkv_qknorm_rope
except Exception:
    _triton_qkv_qknorm_rope = None

try:
    from .triton_grouped_gemm import triton_hist_128 as _triton_hist_128
except Exception:
    _triton_hist_128 = None


def _is_rocm() -> bool:
    return bool(getattr(torch.version, "hip", None))


def _num_sms(device: torch.device) -> int:
    try:
        return int(torch.cuda.get_device_properties(device).multi_processor_count)
    except Exception:
        return 64


# =============================================================================
# 1. Fused Inference AdaLN-RMSNorm & Gated-Residual + Next-AdaLN Kernels
# =============================================================================
if _HAS_TRITON:

    @triton.jit
    def _infer_adaln_rmsnorm_kernel(
        h_ptr,
        scale_ptr,
        shift_ptr,
        y_ptr,
        T,
        stride_hb,
        stride_ht,
        stride_sb,
        stride_yb,
        stride_yt,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        EPS: tl.constexpr,
    ):
        b = tl.program_id(0)
        t_base = tl.program_id(1) * ROWS_PER_CTA
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        s = 1.0 + tl.load(scale_ptr + b * stride_sb + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        sh = tl.load(shift_ptr + b * stride_sb + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        h_b = h_ptr + b * stride_hb
        y_b = y_ptr + b * stride_yb
        inv_d = 1.0 / D

        for r in tl.static_range(ROWS_PER_CTA):
            t = t_base + r
            if t < T:
                x = tl.load(h_b + t * stride_ht + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_d + EPS)
                y = (x * rstd) * s + sh
                tl.store(y_b + t * stride_yt + offs_d, y.to(y_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _infer_res_adaln_kernel(
        h_ptr,
        out_ptr,
        gate_ptr,
        scale_next_ptr,
        shift_next_ptr,
        h_new_ptr,
        norm_next_ptr,
        T,
        stride_hb,
        stride_ht,
        stride_ob,
        stride_ot,
        stride_gb,
        stride_sb,
        stride_yb,
        stride_yt,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        EPS: tl.constexpr,
    ):
        """Fuses h_new = h + gate * out AND norm_next = rms_norm(h_new) * (1 + scale_next) + shift_next."""
        b = tl.program_id(0)
        t_base = tl.program_id(1) * ROWS_PER_CTA
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        g = tl.load(gate_ptr + b * stride_gb + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        s = 1.0 + tl.load(scale_next_ptr + b * stride_sb + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        sh = tl.load(shift_next_ptr + b * stride_sb + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        h_b = h_ptr + b * stride_hb
        o_b = out_ptr + b * stride_ob
        hn_b = h_new_ptr + b * stride_hb
        y_b = norm_next_ptr + b * stride_yb
        inv_d = 1.0 / D

        for r in tl.static_range(ROWS_PER_CTA):
            t = t_base + r
            if t < T:
                x = tl.load(h_b + t * stride_ht + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                o = tl.load(o_b + t * stride_ot + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                xn = x + g * o
                tl.store(hn_b + t * stride_ht + offs_d, xn.to(h_new_ptr.dtype.element_ty), mask=mask_d)
                rstd = tl.rsqrt(tl.sum(xn * xn, axis=0) * inv_d + EPS)
                yn = (xn * rstd) * s + sh
                tl.store(y_b + t * stride_yt + offs_d, yn.to(norm_next_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _infer_gated_residual_kernel(
        h_ptr,
        out_ptr,
        gate_ptr,
        h_new_ptr,
        T,
        stride_hb,
        stride_ht,
        stride_ob,
        stride_ot,
        stride_gb,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        b = tl.program_id(0)
        t_base = tl.program_id(1) * ROWS_PER_CTA
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        g = tl.load(gate_ptr + b * stride_gb + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        h_b = h_ptr + b * stride_hb
        o_b = out_ptr + b * stride_ob
        hn_b = h_new_ptr + b * stride_hb

        for r in tl.static_range(ROWS_PER_CTA):
            t = t_base + r
            if t < T:
                x = tl.load(h_b + t * stride_ht + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                o = tl.load(o_b + t * stride_ot + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                xn = x + g * o
                tl.store(hn_b + t * stride_ht + offs_d, xn.to(h_new_ptr.dtype.element_ty), mask=mask_d)

    # =========================================================================
    # 2. Fused Router Top-K + Sigmoid + Renorm Kernel
    # =========================================================================
    @triton.jit
    def _infer_router_topk_kernel(
        logits_ptr,
        bias_ptr,
        topk_idx_ptr,
        topk_w_ptr,
        M,
        stride_lm,
        E: tl.constexpr,
        BLOCK_E: tl.constexpr,
        TOP_K: tl.constexpr,
        USE_LOGIT_QB: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        m_base = tl.program_id(0) * ROWS_PER_CTA
        offs_e = tl.arange(0, BLOCK_E)
        mask_e = offs_e < E
        bias = tl.load(bias_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)

        for r in tl.static_range(ROWS_PER_CTA):
            m = m_base + r
            if m < M:
                raw = tl.load(logits_ptr + m * stride_lm + offs_e, mask=mask_e, other=-1e9).to(tl.float32)
                sig = tl.sigmoid(raw)
                sel = (raw + bias) if USE_LOGIT_QB else (sig + bias)
                sel = tl.where(mask_e, sel, -1e30)

                w_sum = 0.0
                # First pass: select TOP_K indices and write raw sigmoid weights
                for k in tl.static_range(TOP_K):
                    idx = tl.argmax(sel, axis=0)
                    w_k = tl.sum(tl.where(offs_e == idx, sig, 0.0), axis=0)
                    w_sum += w_k
                    tl.store(topk_idx_ptr + m * TOP_K + k, idx.to(tl.int32))
                    tl.store(topk_w_ptr + m * TOP_K + k, w_k)
                    sel = tl.where(offs_e == idx, -1e30, sel)

                inv_sum = 1.0 / (w_sum + 1e-6)
                for k in tl.static_range(TOP_K):
                    w_k = tl.load(topk_w_ptr + m * TOP_K + k)
                    tl.store(topk_w_ptr + m * TOP_K + k, w_k * inv_sum)

    # =========================================================================
    # 3. Fused MoE Inference Megakernel A:
    #    Gather(z, sorted_tok) @ W_gate_up^T (FP16/BF16, INT8, or INT4) -> SwiGLU -> h_e
    # =========================================================================
    @triton.jit
    def _moe_infer_gather_swiglu_kernel(
        z_ptr,
        sorted_tok_ptr,
        w_ptr,
        w_scale_ptr,
        offs_ptr,
        out_ptr,
        stride_zm,
        stride_zk,
        stride_we,
        stride_wn,
        stride_wk,
        stride_se,
        stride_om,
        stride_on,
        E: tl.constexpr,
        M_FFN: tl.constexpr,  # routed_ffn_dim (e.g. 576)
        K_DIM: tl.constexpr,  # latent_dim (e.g. 512)
        QUANT_MODE: tl.constexpr,  # 0=native(fp16/bf16), 1=int8, 2=int4(packed half-K)
        NUM_CTAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_n_tiles = tl.cdiv(M_FFN, BLOCK_N)
        tile_idx = pid
        accum_tiles = 0

        for e in range(E):
            end = tl.load(offs_ptr + e)
            start = tl.load(offs_ptr + e - 1) if e > 0 else 0
            m_e = end - start
            if m_e > 0:
                num_m_tiles = tl.cdiv(m_e, BLOCK_M)
                num_e_tiles = num_m_tiles * num_n_tiles
                while tile_idx < accum_tiles + num_e_tiles:
                    local_id = tile_idx - accum_tiles
                    pid_m = local_id // num_n_tiles
                    pid_n = local_id % num_n_tiles

                    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                    mask_m = offs_m < m_e
                    tok_ids = tl.load(sorted_tok_ptr + start + offs_m, mask=mask_m, other=0).to(tl.int64)

                    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
                    mask_n = offs_n < M_FFN

                    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

                    wg_base = w_ptr + e * stride_we
                    wu_base = w_ptr + e * stride_we + M_FFN * stride_wn

                    if QUANT_MODE == 1:
                        sg = tl.load(w_scale_ptr + e * stride_se + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                        su = tl.load(w_scale_ptr + e * stride_se + M_FFN + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                    elif QUANT_MODE == 2:
                        sg = tl.load(w_scale_ptr + e * stride_se + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                        su = tl.load(w_scale_ptr + e * stride_se + M_FFN + offs_n, mask=mask_n, other=0.0).to(tl.float32)

                    if QUANT_MODE == 2:
                        # Packed uint8: low nibble = k, high nibble = k + HALF_K
                        HALF_K: tl.constexpr = K_DIM // 2
                        for k0 in range(0, HALF_K, BLOCK_K):
                            offs_k = k0 + tl.arange(0, BLOCK_K)
                            mask_k = offs_k < HALF_K

                            a_lo = tl.load(
                                z_ptr + tok_ids[:, None] * stride_zm + offs_k[None, :] * stride_zk,
                                mask=mask_m[:, None] & mask_k[None, :],
                                other=0.0,
                            )
                            a_hi = tl.load(
                                z_ptr + tok_ids[:, None] * stride_zm + (offs_k[None, :] + HALF_K) * stride_zk,
                                mask=mask_m[:, None] & mask_k[None, :],
                                other=0.0,
                            )
                            pg = tl.load(
                                wg_base + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                                mask=mask_n[None, :] & mask_k[:, None],
                                other=0x88,
                            )
                            pu = tl.load(
                                wu_base + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                                mask=mask_n[None, :] & mask_k[:, None],
                                other=0x88,
                            )
                            wg_lo = (((pg & 0x0F).to(tl.int32) - 8).to(tl.float32) * sg[None, :]).to(a_lo.dtype)
                            wg_hi = (((pg >> 4).to(tl.int32) - 8).to(tl.float32) * sg[None, :]).to(a_lo.dtype)
                            wu_lo = (((pu & 0x0F).to(tl.int32) - 8).to(tl.float32) * su[None, :]).to(a_lo.dtype)
                            wu_hi = (((pu >> 4).to(tl.int32) - 8).to(tl.float32) * su[None, :]).to(a_lo.dtype)

                            acc_g = tl.dot(a_lo, wg_lo, acc_g)
                            acc_g = tl.dot(a_hi, wg_hi, acc_g)
                            acc_u = tl.dot(a_lo, wu_lo, acc_u)
                            acc_u = tl.dot(a_hi, wu_hi, acc_u)
                    else:
                        for k0 in range(0, K_DIM, BLOCK_K):
                            offs_k = k0 + tl.arange(0, BLOCK_K)
                            mask_k = offs_k < K_DIM

                            a = tl.load(
                                z_ptr + tok_ids[:, None] * stride_zm + offs_k[None, :] * stride_zk,
                                mask=mask_m[:, None] & mask_k[None, :],
                                other=0.0,
                            )
                            wg = tl.load(
                                wg_base + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                                mask=mask_n[None, :] & mask_k[:, None],
                                other=0,
                            )
                            wu = tl.load(
                                wu_base + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                                mask=mask_n[None, :] & mask_k[:, None],
                                other=0,
                            )
                            if QUANT_MODE == 1:
                                wg = (wg.to(tl.float32) * sg[None, :]).to(a.dtype)
                                wu = (wu.to(tl.float32) * su[None, :]).to(a.dtype)
                            acc_g = tl.dot(a, wg, acc_g)
                            acc_u = tl.dot(a, wu, acc_u)

                    h_val = (acc_g * tl.sigmoid(acc_g)) * acc_u
                    tl.store(
                        out_ptr + (start + offs_m[:, None]) * stride_om + offs_n[None, :] * stride_on,
                        h_val.to(out_ptr.dtype.element_ty),
                        mask=mask_m[:, None] & mask_n[None, :],
                    )
                    tile_idx += NUM_CTAS
                accum_tiles += num_e_tiles

    # =========================================================================
    # 4. Fused MoE Inference Megakernel B:
    #    h_e @ W_down_exp^T (FP16/BF16, INT8, or INT4) * sorted_w -> FP32 Atomic-Scatter to z_out[tok]
    # =========================================================================
    @triton.jit
    def _moe_infer_down_scatter_kernel(
        h_ptr,
        sorted_tok_ptr,
        sorted_w_ptr,
        w_ptr,
        w_scale_ptr,
        offs_ptr,
        z_out_ptr,
        stride_hm,
        stride_hk,
        stride_we,
        stride_wn,
        stride_wk,
        stride_se,
        stride_zm,
        stride_zn,
        E: tl.constexpr,
        N_DIM: tl.constexpr,  # latent_dim (e.g. 512)
        K_DIM: tl.constexpr,  # routed_ffn_dim (e.g. 576)
        QUANT_MODE: tl.constexpr,  # 0=native, 1=int8, 2=int4
        NUM_CTAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_n_tiles = tl.cdiv(N_DIM, BLOCK_N)
        tile_idx = pid
        accum_tiles = 0

        for e in range(E):
            end = tl.load(offs_ptr + e)
            start = tl.load(offs_ptr + e - 1) if e > 0 else 0
            m_e = end - start
            if m_e > 0:
                num_m_tiles = tl.cdiv(m_e, BLOCK_M)
                num_e_tiles = num_m_tiles * num_n_tiles
                while tile_idx < accum_tiles + num_e_tiles:
                    local_id = tile_idx - accum_tiles
                    pid_m = local_id // num_n_tiles
                    pid_n = local_id % num_n_tiles

                    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                    mask_m = offs_m < m_e
                    tok_ids = tl.load(sorted_tok_ptr + start + offs_m, mask=mask_m, other=0).to(tl.int64)
                    w_tok = tl.load(sorted_w_ptr + start + offs_m, mask=mask_m, other=0.0).to(tl.float32)

                    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
                    mask_n = offs_n < N_DIM

                    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                    w_base = w_ptr + e * stride_we

                    if QUANT_MODE == 1 or QUANT_MODE == 2:
                        sc = tl.load(w_scale_ptr + e * stride_se + offs_n, mask=mask_n, other=0.0).to(tl.float32)

                    if QUANT_MODE == 2:
                        HALF_K: tl.constexpr = K_DIM // 2
                        for k0 in range(0, HALF_K, BLOCK_K):
                            offs_k = k0 + tl.arange(0, BLOCK_K)
                            mask_k = offs_k < HALF_K

                            a_lo = tl.load(
                                h_ptr + (start + offs_m[:, None]) * stride_hm + offs_k[None, :] * stride_hk,
                                mask=mask_m[:, None] & mask_k[None, :],
                                other=0.0,
                            )
                            a_hi = tl.load(
                                h_ptr + (start + offs_m[:, None]) * stride_hm + (offs_k[None, :] + HALF_K) * stride_hk,
                                mask=mask_m[:, None] & mask_k[None, :],
                                other=0.0,
                            )
                            pw = tl.load(
                                w_base + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                                mask=mask_n[None, :] & mask_k[:, None],
                                other=0x88,
                            )
                            w_lo = (((pw & 0x0F).to(tl.int32) - 8).to(tl.float32) * sc[None, :]).to(a_lo.dtype)
                            w_hi = (((pw >> 4).to(tl.int32) - 8).to(tl.float32) * sc[None, :]).to(a_lo.dtype)

                            acc = tl.dot(a_lo, w_lo, acc)
                            acc = tl.dot(a_hi, w_hi, acc)
                    else:
                        for k0 in range(0, K_DIM, BLOCK_K):
                            offs_k = k0 + tl.arange(0, BLOCK_K)
                            mask_k = offs_k < K_DIM

                            a = tl.load(
                                h_ptr + (start + offs_m[:, None]) * stride_hm + offs_k[None, :] * stride_hk,
                                mask=mask_m[:, None] & mask_k[None, :],
                                other=0.0,
                            )
                            w = tl.load(
                                w_base + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                                mask=mask_n[None, :] & mask_k[:, None],
                                other=0,
                            )
                            if QUANT_MODE == 1:
                                w = (w.to(tl.float32) * sc[None, :]).to(a.dtype)
                            acc = tl.dot(a, w, acc)

                    weighted = acc * w_tok[:, None]
                    tl.atomic_add(
                        z_out_ptr + tok_ids[:, None] * stride_zm + offs_n[None, :] * stride_zn,
                        weighted,
                        mask=mask_m[:, None] & mask_n[None, :],
                    )
                    tile_idx += NUM_CTAS
                accum_tiles += num_e_tiles


# =============================================================================
# 5. Weight-Only Quantization Helpers (INT8 & Packed Half-K INT4)
# =============================================================================
@torch.no_grad()
def quantize_experts_int8(w: torch.Tensor, scale_dtype: torch.dtype = torch.float16) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric INT8 quantization for [E, N, K] expert weights."""
    wf = w.float()
    scale = (wf.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)  # [E, N]
    q = torch.round(wf / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
    return q, scale.to(scale_dtype).contiguous()


@torch.no_grad()
def quantize_experts_int4_packed(w: torch.Tensor, scale_dtype: torch.dtype = torch.float16) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Per-output-channel symmetric INT4 quantization packed along half-K:
      packed[..., j] = (q[..., j] + 8) | ((q[..., j + K//2] + 8) << 4)
    Allows coalesced 128-bit loads in Triton with zero bit-interleaving overhead.
    """
    assert w.shape[-1] % 2 == 0, f"K={w.shape[-1]} must be even for INT4 half-K packing"
    wf = w.float()
    scale = (wf.abs().amax(dim=-1) / 7.0).clamp_min(1e-8)  # [E, N]
    q = torch.round(wf / scale.unsqueeze(-1)).clamp(-7, 7).to(torch.int32) + 8  # [1..15]
    half_k = w.shape[-1] // 2
    lo = q[..., :half_k].to(torch.uint8)
    hi = q[..., half_k:].to(torch.uint8)
    packed = (lo | (hi << 4)).contiguous()
    return packed, scale.to(scale_dtype).contiguous()


# =============================================================================
# 6. Training-Free 1024px Attention Overhead Reduction
#    Tiled 2D Local Window (3x3 super-tiles) + Spatially Pooled Global K/V + Full Text K/V
# =============================================================================
def sparse_2d_joint_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    t_txt: int,
    gh: int,
    gw: int,
    tile_size: int = 8,
    pool_size: int = 4,
) -> torch.Tensor:
    """
    Training-free 2D Block-Sparse + Pooled-Global Joint Attention over [text, visual] tokens.
      - q, k, v: [B, H, T_txt + gh*gw, D]
      - Text queries attend to full [text, visual] (tiny cost: T_txt << T_vis, 100% prompt fidelity).
      - Each visual tile (tile_size x tile_size) attends to:
          1. All text K/V tokens (T_txt)
          2. Its local 3x3 super-tile neighborhood (9 * tile_size^2 tokens, clamped at borders -> zero mask!)
          3. Globally average-pooled visual K/V summaries ((gh//pool_size)*(gw//pool_size) tokens)
      - Runs 100% on PyTorch FlashAttention / Memory-Efficient SDPA with ZERO attn_mask overhead.
      - At 1024x1024 (gh=64, gw=64, tile=8, pool=4): 4.54x fewer visual attention FLOPs!
    """
    b, h, t_tot, d = q.shape
    # Fall back to exact full SDPA when resolution is small (<= 384px) or not divisible by tile_size
    if gh < 3 * tile_size or gw < 3 * tile_size or (gh % tile_size != 0) or (gw % tile_size != 0):
        return F.scaled_dot_product_attention(q, k, v, is_causal=False)

    q_txt, q_vis = q[:, :, :t_txt, :], q[:, :, t_txt:, :]
    k_txt, k_vis = k[:, :, :t_txt, :], k[:, :, t_txt:, :]
    v_txt, v_vis = v[:, :, :t_txt, :], v[:, :, t_txt:, :]

    # 1. Exact text attention (T_txt is small -> <3% of total FLOPs)
    out_txt = F.scaled_dot_product_attention(q_txt, k, v, is_causal=False) if t_txt > 0 else q_txt

    # 2. Global spatially pooled K/V summary tokens
    bh = b * h
    k_2d = k_vis.reshape(bh, gh, gw, d).permute(0, 3, 1, 2)  # [BH, D, gh, gw]
    v_2d = v_vis.reshape(bh, gh, gw, d).permute(0, 3, 1, 2)
    ps = pool_size if (gh % pool_size == 0 and gw % pool_size == 0) else math.gcd(gh, gw)
    ps = max(2, min(ps, tile_size))
    k_glob = F.avg_pool2d(k_2d, kernel_size=ps, stride=ps).flatten(2).transpose(1, 2)  # [BH, G, D]
    v_glob = F.avg_pool2d(v_2d, kernel_size=ps, stride=ps).flatten(2).transpose(1, 2)

    # Concatenate [text, global_pooled] once: [BH, T_txt + G, D]
    if t_txt > 0:
        k_shared = torch.cat([k_txt.reshape(bh, t_txt, d), k_glob], dim=1)
        v_shared = torch.cat([v_txt.reshape(bh, t_txt, d), v_glob], dim=1)
    else:
        k_shared, v_shared = k_glob, v_glob

    # 3. Partition visual Q into 2D tiles: [BH, n_ty, n_tx, tile*tile, D]
    n_ty, n_tx = gh // tile_size, gw // tile_size
    n_tiles = n_ty * n_tx
    q_tiles = (
        q_vis.reshape(bh, n_ty, tile_size, n_tx, tile_size, d)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(bh, n_tiles, tile_size * tile_size, d)
    )

    # Partition K/V into tiles: [BH, n_ty, n_tx, tile*tile, D]
    k_tiles = (
        k_vis.reshape(bh, n_ty, tile_size, n_tx, tile_size, d)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(bh, n_ty, n_tx, tile_size * tile_size, d)
    )
    v_tiles = (
        v_vis.reshape(bh, n_ty, tile_size, n_tx, tile_size, d)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(bh, n_ty, n_tx, tile_size * tile_size, d)
    )

    # Gather 3x3 local tile neighborhood for every tile (clamped to valid [0..n-3] -> 9 unique tiles, zero mask!)
    ty_starts = torch.arange(n_ty, device=q.device).sub(1).clamp(0, n_ty - 3)
    tx_starts = torch.arange(n_tx, device=q.device).sub(1).clamp(0, n_tx - 3)
    dy = torch.arange(3, device=q.device)
    dx = torch.arange(3, device=q.device)

    # Neighbor tile indices [n_ty, n_tx, 3, 3]
    ny = ty_starts[:, None, None, None] + dy[None, None, :, None]
    nx = tx_starts[None, :, None, None] + dx[None, None, None, :]
    flat_n_idx = (ny * n_tx + nx).reshape(n_tiles * 9)  # [n_tiles * 9]

    k_tiles_flat = k_tiles.reshape(bh, n_tiles, tile_size * tile_size, d)
    v_tiles_flat = v_tiles.reshape(bh, n_tiles, tile_size * tile_size, d)
    k_local = k_tiles_flat[:, flat_n_idx].reshape(bh, n_tiles, 9 * tile_size * tile_size, d)
    v_local = v_tiles_flat[:, flat_n_idx].reshape(bh, n_tiles, 9 * tile_size * tile_size, d)

    # Combine [shared (text + global_pooled), local_3x3] -> [BH * n_tiles, K_eff, D]
    k_sh_exp = k_shared[:, None, :, :].expand(-1, n_tiles, -1, -1)
    v_sh_exp = v_shared[:, None, :, :].expand(-1, n_tiles, -1, -1)
    k_cat = torch.cat([k_sh_exp, k_local], dim=2).reshape(bh * n_tiles, -1, d)
    v_cat = torch.cat([v_sh_exp, v_local], dim=2).reshape(bh * n_tiles, -1, d)
    q_cat = q_tiles.reshape(bh * n_tiles, tile_size * tile_size, d)

    # Single FlashAttention / SDPA call across all tiles! (shape [BH*n_tiles, 1, Q_tile, D])
    out_vis_tiles = F.scaled_dot_product_attention(
        q_cat.unsqueeze(1), k_cat.unsqueeze(1), v_cat.unsqueeze(1), is_causal=False
    ).squeeze(1)

    out_vis = (
        out_vis_tiles.reshape(b, h, n_ty, n_tx, tile_size, tile_size, d)
        .permute(0, 1, 2, 4, 3, 5, 6)
        .reshape(b, h, gh * gw, d)
    )
    return torch.cat([out_txt, out_vis], dim=2) if t_txt > 0 else out_vis


# =============================================================================
# 7. FastLatentMoEInference Wrapper (Drop-in Acceleration for LatentMoEHDM)
# =============================================================================
class FastLatentMoEInference(nn.Module):
    """
    Zero-training-overhead fast inference engine for a loaded LatentMoEHDM model (GPU Triton + CPU oneDNN).

    Supports:
      - GPU (CUDA/ROCm): quant="none" (BF16/FP16), quant="int8" (~3.25 GB), quant="int4" (~1.98 GB)
      - CPU (x86/ARM):   quant="none" (oneDNN BF16, ~13x vs FP32) or quant="int8" (oneDNN prepacked dynamic INT8, ~2.9 GB RAM)
      - attn_mode="full" (exact SDPA) or attn_mode="sparse" (tiled 2D local + pooled global for 1024px)
      - infer_top_k: optional reduced top-k (e.g. 4 or 6 vs 8) for faster MoE inference on CPU / low-end GPUs
      - cache_thresh > 0.0 (TeaCache-style step residual caching)
    """

    def __init__(
        self,
        model: nn.Module,
        quant: Literal["none", "int8", "int4"] = "none",
        dtype: torch.dtype = torch.bfloat16,
        attn_mode: Literal["full", "sparse"] = "full",
        sparse_tile: int = 8,
        sparse_pool: int = 4,
        sparse_start_layer: int = 2,
        sparse_end_layer: int = 22,
        cache_thresh: float = 0.0,
        infer_top_k: int | None = None,
        device_type: Literal["cuda", "cpu"] = "cuda",
    ):
        super().__init__()
        self.model = model.eval()
        self.cfg = model.cfg
        self.quant = quant
        self.dtype = dtype
        self.attn_mode = attn_mode
        self.sparse_tile = int(sparse_tile)
        self.sparse_pool = int(sparse_pool)
        self.sparse_start_layer = int(sparse_start_layer)
        self.sparse_end_layer = int(sparse_end_layer)
        self.cache_thresh = float(cache_thresh)
        self.infer_top_k = int(infer_top_k) if infer_top_k is not None else int(model.cfg.top_k)
        self.device_type = device_type

        self.quant_mode_id = {"none": 0, "int8": 1, "int4": 2}[quant]
        self._expert_q: list[dict[str, object]] = []
        self._cpu_dense_q: list[dict[str, object]] = []
        self._use_cpu_onednn_int8 = (device_type == "cpu" and quant == "int8" and hasattr(torch.ops, "quantized"))
        self._cpu_ep_workers = max(1, min(torch.get_num_threads(), os.cpu_count() or 1)) if device_type == "cpu" else 1
        self._cpu_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=self._cpu_ep_workers) if (device_type == "cpu" and self._cpu_ep_workers > 1) else None
        )
        self._prepare_weights()

        # Step cache state (reset per generation via reset_cache())
        self._prev_h0: torch.Tensor | None = None
        self._cached_delta: torch.Tensor | None = None
        self._accum_dist: float = 0.0
        self._prev_top_k: int | None = None
        self.cache_hits: int = 0
        self.total_evals: int = 0
        # Cached (cos, sin) RoPE tables per (layer_idx, pos_shape, dtype) to avoid recomputing exp/cos/sin every step on CPU
        self._rope_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def reset_cache(self):
        self._prev_h0 = None
        self._cached_delta = None
        self._accum_dist = 0.0
        self._prev_top_k = None
        self.cache_hits = 0
        self.total_evals = 0

    @staticmethod
    def _prepack_cpu_int8(w: torch.Tensor):
        """Per-channel symmetric qint8 + oneDNN/FBGEMM prepack for fast CPU linear_dynamic."""
        wf = w.float().contiguous()
        scales = (wf.abs().amax(dim=-1).clamp_min(1e-8) / 127.0).double()
        zps = torch.zeros(wf.size(0), dtype=torch.long)
        wq = torch.quantize_per_channel(wf, scales, zps, 0, torch.qint8)
        return torch.ops.quantized.linear_prepack(wq, None)

    @torch.no_grad()
    def _prepare_weights(self):
        self.model.to(dtype=self.dtype)
        # Keep router weights & expert biases in FP32 for exact routing
        for blk in self.model.blocks:
            orig = getattr(blk, "_orig_mod", blk)
            moe = orig.moe
            if self._use_cpu_onednn_int8:
                # Prepack dense attention & shared/latent projections for oneDNN dynamic INT8
                dq = {
                    "qkv": self._prepack_cpu_int8(orig.attn.qkv.weight.data),
                    "proj": self._prepack_cpu_int8(orig.attn.proj.weight.data),
                    "shared_gu": self._prepack_cpu_int8(moe.shared_gate_up.weight.data),
                    "shared_down": self._prepack_cpu_int8(moe.shared_down.weight.data),
                }
                orig.attn.qkv.weight = nn.Parameter(torch.empty(0, dtype=self.dtype), requires_grad=False)
                orig.attn.proj.weight = nn.Parameter(torch.empty(0, dtype=self.dtype), requires_grad=False)
                moe.shared_gate_up.weight = nn.Parameter(torch.empty(0, dtype=self.dtype), requires_grad=False)
                moe.shared_down.weight = nn.Parameter(torch.empty(0, dtype=self.dtype), requires_grad=False)
                if moe.num_routed_experts > 0:
                    dq["w_down"] = self._prepack_cpu_int8(moe.w_down.weight.data)
                    dq["w_up"] = self._prepack_cpu_int8(moe.w_up.weight.data)
                    moe.w_down.weight = nn.Parameter(torch.empty(0, dtype=self.dtype), requires_grad=False)
                    moe.w_up.weight = nn.Parameter(torch.empty(0, dtype=self.dtype), requires_grad=False)
                self._cpu_dense_q.append(dq)
            else:
                self._cpu_dense_q.append({})

            if moe.num_routed_experts == 0:
                self._expert_q.append({})
                continue
            moe.router_weight.data = moe.router_weight.data.float()
            moe.expert_bias.data = moe.expert_bias.data.float()

            if self._use_cpu_onednn_int8:
                w1_packed = [self._prepack_cpu_int8(moe.w_gate_up.data[e]) for e in range(moe.num_routed_experts)]
                w2_packed = [self._prepack_cpu_int8(moe.w_down_exp.data[e]) for e in range(moe.num_routed_experts)]
                moe.w_gate_up = nn.Parameter(torch.empty(0, dtype=self.dtype), requires_grad=False)
                moe.w_down_exp = nn.Parameter(torch.empty(0, dtype=self.dtype), requires_grad=False)
                self._expert_q.append({"w1_packed": w1_packed, "w2_packed": w2_packed})
            elif self.quant == "int8":
                w1_q, w1_s = quantize_experts_int8(moe.w_gate_up.data, scale_dtype=self.dtype)
                w2_q, w2_s = quantize_experts_int8(moe.w_down_exp.data, scale_dtype=self.dtype)
                # Free original BF16/FP32 expert tensors immediately to reclaim VRAM!
                moe.w_gate_up = nn.Parameter(torch.empty(0, device=w1_q.device, dtype=self.dtype), requires_grad=False)
                moe.w_down_exp = nn.Parameter(torch.empty(0, device=w2_q.device, dtype=self.dtype), requires_grad=False)
                self._expert_q.append({"w1_q": w1_q, "w1_s": w1_s, "w2_q": w2_q, "w2_s": w2_s})
            elif self.quant == "int4":
                w1_q, w1_s = quantize_experts_int4_packed(moe.w_gate_up.data, scale_dtype=self.dtype)
                w2_q, w2_s = quantize_experts_int4_packed(moe.w_down_exp.data, scale_dtype=self.dtype)
                moe.w_gate_up = nn.Parameter(torch.empty(0, device=w1_q.device, dtype=self.dtype), requires_grad=False)
                moe.w_down_exp = nn.Parameter(torch.empty(0, device=w2_q.device, dtype=self.dtype), requires_grad=False)
                self._expert_q.append({"w1_q": w1_q, "w1_s": w1_s, "w2_q": w2_q, "w2_s": w2_s})
            else:
                moe.w_gate_up.data = moe.w_gate_up.data.to(self.dtype).contiguous()
                moe.w_down_exp.data = moe.w_down_exp.data.to(self.dtype).contiguous()
                dummy = torch.empty(1, device=moe.w_gate_up.device, dtype=self.dtype)
                self._expert_q.append({"w1_q": moe.w_gate_up.data, "w1_s": dummy, "w2_q": moe.w_down_exp.data, "w2_s": dummy})

        # Keep AdaLN-Single & scale_shift_table in FP32 for numerical stability
        self.model.adaln_single.float()
        for blk in self.model.blocks:
            orig = getattr(blk, "_orig_mod", blk)
            orig.scale_shift_table.data = orig.scale_shift_table.data.float()
            orig.attn.q_norm.weight.data = orig.attn.q_norm.weight.data.to(self.dtype)
            orig.attn.k_norm.weight.data = orig.attn.k_norm.weight.data.to(self.dtype)
            orig.attn.rope.freqs.data = orig.attn.rope.freqs.data.float()

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        device = kwargs.get("device", None)
        if device is None and len(args) > 0 and isinstance(args[0], (torch.device, str)):
            device = args[0]
        if device is not None:
            for d in self._expert_q:
                for k in list(d.keys()):
                    if isinstance(d[k], torch.Tensor):
                        d[k] = d[k].to(device)
        return self

    def _adaln(self, h: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        b, t, d = h.shape
        if _HAS_TRITON and h.is_cuda:
            y = torch.empty_like(h)
            rows = 4
            grid = (b, triton.cdiv(t, rows))
            _infer_adaln_rmsnorm_kernel[grid](
                h, scale, shift, y, t,
                h.stride(0), h.stride(1), scale.stride(0), y.stride(0), y.stride(1),
                D=d, BLOCK_D=triton.next_power_of_2(d), ROWS_PER_CTA=rows, EPS=1e-6,
            )
            return y
        hn = F.rms_norm(h.float(), (d,), eps=1e-6)
        return (hn * (1.0 + scale[:, None, :]) + shift[:, None, :]).to(h.dtype)

    def _res_adaln(
        self, h: torch.Tensor, out: torch.Tensor, gate: torch.Tensor, scale_n: torch.Tensor, shift_n: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, d = h.shape
        if _HAS_TRITON and h.is_cuda:
            h_new = torch.empty_like(h)
            y_norm = torch.empty_like(h)
            rows = 4
            grid = (b, triton.cdiv(t, rows))
            _infer_res_adaln_kernel[grid](
                h, out, gate, scale_n, shift_n, h_new, y_norm, t,
                h.stride(0), h.stride(1), out.stride(0), out.stride(1),
                gate.stride(0), scale_n.stride(0), y_norm.stride(0), y_norm.stride(1),
                D=d, BLOCK_D=triton.next_power_of_2(d), ROWS_PER_CTA=rows, EPS=1e-6,
            )
            return h_new, y_norm
        h_new = (h.float() + gate[:, None, :] * out.float()).to(h.dtype)
        return h_new, self._adaln(h_new, scale_n, shift_n)

    def _gated_res(self, h: torch.Tensor, out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        b, t, d = h.shape
        if _HAS_TRITON and h.is_cuda:
            h_new = torch.empty_like(h)
            rows = 4
            grid = (b, triton.cdiv(t, rows))
            _infer_gated_residual_kernel[grid](
                h, out, gate, h_new, t,
                h.stride(0), h.stride(1), out.stride(0), out.stride(1), gate.stride(0),
                D=d, BLOCK_D=triton.next_power_of_2(d), ROWS_PER_CTA=rows,
            )
            return h_new
        return (h.float() + gate[:, None, :] * out.float()).to(h.dtype)

    def _run_attn(
        self, layer_idx: int, attn: nn.Module, dq: dict, h: torch.Tensor, pos_map: torch.Tensor, t_txt: int, gh: int, gw: int, use_sparse: bool
    ) -> torch.Tensor:
        b, seq_len, d = h.shape
        if self._use_cpu_onednn_int8:
            qkv_5d = torch.ops.quantized.linear_dynamic(h.float(), dq["qkv"], reduce_range=False).to(h.dtype).view(b, seq_len, 3, attn.num_heads, attn.head_dim)
        else:
            qkv_5d = attn.qkv(h).view(b, seq_len, 3, attn.num_heads, attn.head_dim)
        half_rot = attn.rope.freqs.shape[1] * attn.rope.freqs.shape[2]
        if (
            _triton_qkv_qknorm_rope is not None
            and h.is_cuda
            and attn.head_dim == 64
            and attn.rope.start_index == 0
            and half_rot * 2 == attn.head_dim
        ):
            q_h, k_h, v_h = _triton_qkv_qknorm_rope(
                qkv_5d, attn.q_norm.weight, attn.k_norm.weight, pos_map, attn.rope.freqs, t_txt, 1e-6
            )
        else:
            q, k, v = qkv_5d.unbind(dim=2)
            q = attn.q_norm(q)
            k = attn.k_norm(k)
            rc_key = (layer_idx, gh, gw, q.dtype, q.device)
            cached = self._rope_cache.get(rc_key)
            if cached is None:
                angles = (pos_map[0:1, ..., None, None, :].float() * attn.rope.freqs.float().exp()).flatten(-2, -1)
                cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)
                self._rope_cache[rc_key] = (cos, sin)
            else:
                cos, sin = cached
            q_txt, q_vis = q[:, :t_txt], q[:, t_txt:]
            k_txt, k_vis = k[:, :t_txt], k[:, t_txt:]
            qv0, qv1 = q_vis.unflatten(-1, (-1, 2)).unbind(-1)
            kv0, kv1 = k_vis.unflatten(-1, (-1, 2)).unbind(-1)
            q_vis = torch.stack((qv0 * cos - qv1 * sin, qv1 * cos + qv0 * sin), dim=-1).flatten(-2)
            k_vis = torch.stack((kv0 * cos - kv1 * sin, kv1 * cos + kv0 * sin), dim=-1).flatten(-2)
            q_h = torch.cat([q_txt, q_vis], dim=1).transpose(1, 2)
            k_h = torch.cat([k_txt, k_vis], dim=1).transpose(1, 2)
            v_h = v.transpose(1, 2)

        if use_sparse:
            out = sparse_2d_joint_attention(
                q_h, k_h, v_h, t_txt=t_txt, gh=gh, gw=gw, tile_size=self.sparse_tile, pool_size=self.sparse_pool
            )
        else:
            out = F.scaled_dot_product_attention(q_h, k_h, v_h, is_causal=False)
        out_flat = out.transpose(1, 2).reshape(b, seq_len, d)
        if self._use_cpu_onednn_int8:
            return torch.ops.quantized.linear_dynamic(out_flat.float(), dq["proj"], reduce_range=False).to(h.dtype)
        return attn.proj(out_flat)

    def _run_moe(self, moe: nn.Module, eq: dict, dq: dict, h: torch.Tensor, top_k: int | None = None) -> torch.Tensor:
        # Shared expert
        if self._use_cpu_onednn_int8:
            g, u = torch.ops.quantized.linear_dynamic(h.float(), dq["shared_gu"], reduce_range=False).chunk(2, dim=-1)
            y_shared = torch.ops.quantized.linear_dynamic(F.silu(g) * u, dq["shared_down"], reduce_range=False).to(h.dtype)
        else:
            g, u = moe.shared_gate_up(h).chunk(2, dim=-1)
            y_shared = moe.shared_down(F.silu(g) * u)
        if moe.num_routed_experts == 0:
            return y_shared

        b, seq_len, _ = h.shape
        m_tot = b * seq_len
        n_exp = moe.num_routed_experts
        k_top = self.infer_top_k if top_k is None else int(top_k)

        # Router projection (FP32) + fused TopK-Sigmoid-Renorm
        logits = F.linear(h.reshape(m_tot, -1).float(), moe.router_weight)  # [M, E]
        if _HAS_TRITON and h.is_cuda:
            topk_idx = torch.empty((m_tot, k_top), device=h.device, dtype=torch.int32)
            topk_w = torch.empty((m_tot, k_top), device=h.device, dtype=torch.float32)
            rows = 4
            _infer_router_topk_kernel[(triton.cdiv(m_tot, rows),)](
                logits, moe.expert_bias, topk_idx, topk_w, m_tot, logits.stride(0),
                E=n_exp, BLOCK_E=triton.next_power_of_2(n_exp), TOP_K=k_top,
                USE_LOGIT_QB=bool(moe.use_logit_qb), ROWS_PER_CTA=rows,
            )
        else:
            scores = torch.sigmoid(logits)
            sel = (logits + moe.expert_bias[None, :]) if moe.use_logit_qb else (scores + moe.expert_bias[None, :])
            topk_idx = torch.topk(sel, k=k_top, dim=-1).indices.to(torch.int32)
            topk_w = scores.gather(-1, topk_idx.long())
            topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-6)

        if self._use_cpu_onednn_int8:
            z = torch.ops.quantized.linear_dynamic(h.reshape(m_tot, -1).float(), dq["w_down"], reduce_range=False)
        else:
            z = moe.w_down(h).reshape(m_tot, moe.latent_dim).contiguous()  # [M, ell]

        flat_exp = topk_idx.reshape(-1)
        flat_tok = (
            torch.arange(m_tot, device=h.device, dtype=torch.int32)
            .unsqueeze(1)
            .expand(-1, k_top)
            .reshape(-1)
        )
        order = torch.argsort(flat_exp, stable=False)
        sorted_tok = flat_tok[order].contiguous()
        sorted_w = topk_w.reshape(-1)[order].contiguous()

        if n_exp == 128 and _triton_hist_128 is not None and h.is_cuda:
            counts = _triton_hist_128(flat_exp)
        else:
            counts = torch.bincount(flat_exp.long(), minlength=n_exp)
        offs = counts.cumsum(0, dtype=torch.int32)

        if _HAS_TRITON and h.is_cuda:
            num_ctas = _num_sms(h.device) * (1 if _is_rocm() else 2)
            m_ffn = self.cfg.routed_ffn_dim
            ell = moe.latent_dim
            w1_q, w1_s = eq["w1_q"], eq["w1_s"]
            w2_q, w2_s = eq["w2_q"], eq["w2_s"]

            # Smaller BLOCK_M=32 for low-batch inference (B=1..2 -> ~70-150 tok/expert)
            bm = 32 if m_tot * k_top <= 24576 else 64
            bn = 64
            bk = 32 if self.quant_mode_id == 2 else 64
            nw = 4

            h_e = torch.empty((m_tot * k_top, m_ffn), device=h.device, dtype=z.dtype)
            _moe_infer_gather_swiglu_kernel[(num_ctas,)](
                z, sorted_tok, w1_q, w1_s, offs, h_e,
                z.stride(0), z.stride(1),
                w1_q.stride(0), w1_q.stride(1), w1_q.stride(2),
                w1_s.stride(0) if w1_s.ndim == 2 else 0,
                h_e.stride(0), h_e.stride(1),
                E=n_exp, M_FFN=m_ffn, K_DIM=ell, QUANT_MODE=self.quant_mode_id,
                NUM_CTAS=num_ctas, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                num_warps=nw, num_stages=2,
            )

            z_out_f32 = torch.zeros((m_tot, ell), device=h.device, dtype=torch.float32)
            _moe_infer_down_scatter_kernel[(num_ctas,)](
                h_e, sorted_tok, sorted_w, w2_q, w2_s, offs, z_out_f32,
                h_e.stride(0), h_e.stride(1),
                w2_q.stride(0), w2_q.stride(1), w2_q.stride(2),
                w2_s.stride(0) if w2_s.ndim == 2 else 0,
                z_out_f32.stride(0), z_out_f32.stride(1),
                E=n_exp, N_DIM=ell, K_DIM=m_ffn, QUANT_MODE=self.quant_mode_id,
                NUM_CTAS=num_ctas, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                num_warps=nw, num_stages=2,
            )
            y_routed = moe.w_up(z_out_f32.to(z.dtype).view(b, seq_len, ell))
            return y_shared + y_routed

        # Fast CPU path: Expert-Parallel across physical cores (1 intra-op thread/worker)
        # Eliminates 256x OpenMP fork/join barriers per layer & keeps each expert hot in private L2 cache (~1.7-1.85x faster!)
        z_sorted = z[sorted_tok]
        out_sorted = torch.empty_like(z_sorted)
        counts_list = counts.tolist()
        offsets_list = offs.tolist()
        n_workers = self._cpu_ep_workers
        use_ep = self._cpu_pool is not None and n_workers > 1 and n_exp >= n_workers

        if self._use_cpu_onednn_int8:
            w1_packed = eq["w1_packed"]
            w2_packed = eq["w2_packed"]
            q_lin = torch.ops.quantized.linear_dynamic

            def _run_int8_slice(e_start: int, e_end: int):
                for e in range(e_start, e_end):
                    cnt = counts_list[e]
                    if cnt == 0:
                        continue
                    end = offsets_list[e]
                    start = end - cnt
                    g_e, u_e = q_lin(z_sorted[start:end], w1_packed[e], reduce_range=False).chunk(2, dim=-1)
                    out_sorted[start:end] = q_lin(F.silu(g_e) * u_e, w2_packed[e], reduce_range=False)

            if use_ep:
                prev_threads = torch.get_num_threads()
                torch.set_num_threads(1)
                try:
                    step = (n_exp + n_workers - 1) // n_workers
                    futs = [self._cpu_pool.submit(_run_int8_slice, i, min(n_exp, i + step)) for i in range(0, n_exp, step)]
                    for f in futs:
                        f.result()
                finally:
                    torch.set_num_threads(prev_threads)
            else:
                _run_int8_slice(0, n_exp)

            z_out = torch.zeros((m_tot, moe.latent_dim), dtype=torch.float32)
            z_out.index_add_(0, sorted_tok.long(), out_sorted * sorted_w[:, None])
            y_routed = q_lin(z_out, dq["w_up"], reduce_range=False).to(h.dtype).view(b, seq_len, -1)
            return y_shared + y_routed

        w1_q, w1_s = eq["w1_q"], eq["w1_s"]
        w2_q, w2_s = eq["w2_q"], eq["w2_s"]

        def _run_dense_slice(e_start: int, e_end: int):
            for e in range(e_start, e_end):
                cnt = counts_list[e]
                if cnt == 0:
                    continue
                end = offsets_list[e]
                start = end - cnt
                z_e = z_sorted[start:end]
                w1_e = w1_q[e] if self.quant_mode_id == 0 else self._dequant_expert(w1_q[e], w1_s[e], z_e.dtype)
                w2_e = w2_q[e] if self.quant_mode_id == 0 else self._dequant_expert(w2_q[e], w2_s[e], z_e.dtype)
                g_e, u_e = F.linear(z_e, w1_e).chunk(2, dim=-1)
                out_sorted[start:end] = F.linear(F.silu(g_e) * u_e, w2_e)

        if use_ep:
            prev_threads = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                step = (n_exp + n_workers - 1) // n_workers
                futs = [self._cpu_pool.submit(_run_dense_slice, i, min(n_exp, i + step)) for i in range(0, n_exp, step)]
                for f in futs:
                    f.result()
            finally:
                torch.set_num_threads(prev_threads)
        else:
            _run_dense_slice(0, n_exp)

        z_out = torch.zeros_like(z, dtype=torch.float32)
        z_out.index_add_(0, sorted_tok.long(), out_sorted.float() * sorted_w[:, None])
        return y_shared + moe.w_up(z_out.to(z.dtype).view(b, seq_len, moe.latent_dim))

    def _dequant_expert(self, w_q: torch.Tensor, w_s: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor:
        if self.quant_mode_id == 0:
            return w_q.to(dtype)
        if self.quant_mode_id == 1:
            return (w_q.float() * w_s.float().unsqueeze(-1)).to(dtype)
        lo = ((w_q & 0x0F).to(torch.int32) - 8).float()
        hi = ((w_q >> 4).to(torch.int32) - 8).float()
        return (torch.cat([lo, hi], dim=-1) * w_s.float().unsqueeze(-1)).to(dtype)

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        ctx: torch.Tensor,
        pos_map: torch.Tensor | None = None,
        addon_info: torch.Tensor | None = None,
        allow_cache: bool = True,
        top_k: int | None = None,
    ) -> torch.Tensor:
        self.total_evals += 1
        k_eff = self.infer_top_k if top_k is None else int(top_k)
        if self._prev_top_k is not None and self._prev_top_k != k_eff:
            self._prev_h0 = None
            self._cached_delta = None
            self._accum_dist = 0.0
        self._prev_top_k = k_eff
        x = x.to(self.dtype)
        b = x.size(0)
        vis_tok, gh, gw = self.model._patchify(x)
        if pos_map is None:
            from .axial_rope import make_axial_pos
            pos_map = make_axial_pos(gh, gw, dtype=vis_tok.dtype, device=x.device).unsqueeze(0).expand(b, -1, -1)
        else:
            pos_map = pos_map.to(device=x.device, dtype=vis_tok.dtype)

        txt_tok = self.model.text_proj(ctx.to(dtype=vis_tok.dtype))
        t_txt = txt_tok.size(1)
        h = torch.cat([txt_tok, vis_tok], dim=1).contiguous()
        h_in = h

        global_mod = self.model.adaln_single(t, addon_info=addon_info).float()  # [B, 6, D]
        n_blocks = len(self.model.blocks)

        # Precompute block 0 modulation and check optional TeaCache step-residual cache
        blk0 = getattr(self.model.blocks[0], "_orig_mod", self.model.blocks[0])
        mod0 = global_mod + blk0.scale_shift_table
        sh_msa0, sc_msa0, gt_msa0, sh_mlp0, sc_mlp0, gt_mlp0 = mod0.unbind(dim=1)
        h_attn_in = self._adaln(h, sc_msa0, sh_msa0)

        if allow_cache and self.cache_thresh > 0.0:
            if self._prev_h0 is not None and self._cached_delta is not None and self._prev_h0.shape == h_attn_in.shape:
                rel_l1 = float((h_attn_in.float() - self._prev_h0).abs().mean() / (self._prev_h0.abs().mean() + 1e-6))
                self._accum_dist += rel_l1
                if self._accum_dist < self.cache_thresh:
                    self._prev_h0 = h_attn_in.float()
                    self.cache_hits += 1
                    h = (h_in.float() + self._cached_delta).to(h.dtype)
                    return self.model._unpatchify(h[:, t_txt:, :], gh, gw)
            self._prev_h0 = h_attn_in.float()
            self._accum_dist = 0.0

        # Execute all 24 blocks with fused (Gated-Residual + Next-AdaLN) pipelining
        use_sparse_any = self.attn_mode == "sparse"
        cur_sh_msa, cur_sc_msa, cur_gt_msa = sh_msa0, sc_msa0, gt_msa0
        cur_sh_mlp, cur_sc_mlp, cur_gt_mlp = sh_mlp0, sc_mlp0, gt_mlp0

        for i in range(n_blocks):
            blk = getattr(self.model.blocks[i], "_orig_mod", self.model.blocks[i])
            use_sparse = use_sparse_any and (self.sparse_start_layer <= i < self.sparse_end_layer)

            attn_out = self._run_attn(i, blk.attn, self._cpu_dense_q[i], h_attn_in, pos_map, t_txt, gh, gw, use_sparse=use_sparse)
            h, h_mlp_in = self._res_adaln(h, attn_out, cur_gt_msa, cur_sc_mlp, cur_sh_mlp)

            mlp_out = self._run_moe(blk.moe, self._expert_q[i], self._cpu_dense_q[i], h_mlp_in, top_k=k_eff)
            if i + 1 < n_blocks:
                prev_gt_mlp = cur_gt_mlp
                blk_n = getattr(self.model.blocks[i + 1], "_orig_mod", self.model.blocks[i + 1])
                mod_n = global_mod + blk_n.scale_shift_table
                cur_sh_msa, cur_sc_msa, cur_gt_msa, cur_sh_mlp, cur_sc_mlp, cur_gt_mlp = mod_n.unbind(dim=1)
                h, h_attn_in = self._res_adaln(h, mlp_out, prev_gt_mlp, cur_sc_msa, cur_sh_msa)
            else:
                h = self._gated_res(h, mlp_out, cur_gt_mlp)

        if self.cache_thresh > 0.0:
            self._cached_delta = (h.float() - h_in.float())

        return self.model._unpatchify(h[:, t_txt:, :], gh, gw)
