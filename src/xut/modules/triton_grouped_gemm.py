"""
Single-launch Triton Grouped GEMM (Forward + dX + dW) for MoE on ROCm / CUDA.

Replaces PyTorch ROCm's fallback `F.grouped_mm` (which copies `offs` D2H and loops
over E=128 separate `aten::mm` launches on CPU) with 3 GPU-native Triton kernels:
  1. Forward:   Y[e] = X[e] @ W[e]^T        (X: [M, K], W: [E, N, K] -> Y: [M, N])
  2. Backward:  dX[e] = dY[e] @ W[e]        (dY: [M, N], W: [E, N, K] -> dX: [M, K])
  3. Backward:  dW[e] = dY[e]^T @ X[e]      (dY: [M, N], X: [M, K] -> dW: [E, N, K])

Zero host-device syncs, zero padding waste, handles empty experts (count=0) cleanly.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_gemm_nt_persistent_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    offs_ptr,
    scale_ptr,
    stride_xm,
    stride_xk,
    stride_we,
    stride_wn,
    stride_wk,
    stride_ym,
    stride_yn,
    E: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    CUS_PER_XCD: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """
    XCD-pinned persistent grouped GEMM: Y[start:end, :] = (X[start:end, :] @ W[e, :, :]^T) * scale
    Pins expert `e` to XCD `e % NUM_XCDS` on MI300/MI325X so `W[e]` stays hot in each XCD's 4MB L2.
    """
    raw_pid = tl.program_id(0)
    xcd = raw_pid % NUM_XCDS
    cu_in_xcd = raw_pid // NUM_XCDS

    num_n_tiles = tl.cdiv(N, BLOCK_N)
    tile_idx = cu_in_xcd
    accum_tiles = 0
    s_out = tl.load(scale_ptr) if HAS_SCALE else 1.0

    for e_local in range(E // NUM_XCDS):
        e = e_local * NUM_XCDS + xcd
        start = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        end = tl.load(offs_ptr + e)
        m_e = end - start
        if m_e > 0:
            num_m_tiles = tl.cdiv(m_e, BLOCK_M)
            num_e_tiles = num_m_tiles * num_n_tiles
            next_accum = accum_tiles + num_e_tiles

            while tile_idx < next_accum:
                local_tile = tile_idx - accum_tiles
                num_pid_in_group = GROUP_SIZE_M * num_n_tiles
                group_id = local_tile // num_pid_in_group
                first_pid_m = group_id * GROUP_SIZE_M
                group_size_m = tl.minimum(num_m_tiles - first_pid_m, GROUP_SIZE_M)
                rem = local_tile % num_pid_in_group
                pid_m = first_pid_m + (rem % group_size_m)
                pid_n = rem // group_size_m

                offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
                offs_k = tl.arange(0, BLOCK_K)
                mask_m = offs_m < m_e
                mask_n = offs_n < N

                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                x_base = x_ptr + (start + offs_m[:, None]) * stride_xm
                w_base = w_ptr + e * stride_we + offs_n[None, :] * stride_wn

                for k0 in range(0, K, BLOCK_K):
                    k_idx = k0 + offs_k
                    if EVEN_K:
                        a = tl.load(x_base + k_idx[None, :] * stride_xk, mask=mask_m[:, None], other=0.0)
                        if EVEN_N:
                            b = tl.load(w_base + k_idx[:, None] * stride_wk)
                        else:
                            b = tl.load(w_base + k_idx[:, None] * stride_wk, mask=mask_n[None, :], other=0.0)
                    else:
                        mask_k = k_idx < K
                        a = tl.load(x_base + k_idx[None, :] * stride_xk, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                        b = tl.load(w_base + k_idx[:, None] * stride_wk, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
                    acc = tl.dot(a, b, acc)

                if HAS_SCALE:
                    acc = acc * s_out
                y_ptrs = y_ptr + (start + offs_m[:, None]) * stride_ym + offs_n[None, :] * stride_yn
                if EVEN_N:
                    tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None])
                else:
                    tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])

                tile_idx += CUS_PER_XCD

            accum_tiles = next_accum


@triton.jit
def _grouped_gemm_nt_swiglu_persistent_kernel(
    x_ptr,
    w_ptr,
    gu_ptr,
    h_ptr,
    offs_ptr,
    stride_xm,
    stride_xk,
    stride_we,
    stride_wn,
    stride_wk,
    stride_gum,
    stride_gun,
    stride_hm,
    stride_hn,
    E: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    CUS_PER_XCD: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SILU_SCALE: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_H: tl.constexpr,
):
    """
    Fused XCD-pinned w_gate_up Grouped GEMM + SwiGLU forward:
    Computes paired gate [BLOCK_M, BLOCK_H] & up [BLOCK_M, BLOCK_H] tiles in registers from one load of X,
    writes `gu` [M, 2*H] (for backward) AND `h_e = silu(g)*u` [M, H] directly without re-reading `gu` from HBM.
    """
    raw_pid = tl.program_id(0)
    xcd = raw_pid % NUM_XCDS
    cu_in_xcd = raw_pid // NUM_XCDS

    num_h_tiles = tl.cdiv(H, BLOCK_H)
    tile_idx = cu_in_xcd
    accum_tiles = 0

    for e_local in range(E // NUM_XCDS):
        e = e_local * NUM_XCDS + xcd
        start = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        end = tl.load(offs_ptr + e)
        m_e = end - start
        if m_e > 0:
            num_m_tiles = tl.cdiv(m_e, BLOCK_M)
            num_e_tiles = num_m_tiles * num_h_tiles
            next_accum = accum_tiles + num_e_tiles

            while tile_idx < next_accum:
                local_tile = tile_idx - accum_tiles
                num_pid_in_group = GROUP_SIZE_M * num_h_tiles
                group_id = local_tile // num_pid_in_group
                first_pid_m = group_id * GROUP_SIZE_M
                group_size_m = tl.minimum(num_m_tiles - first_pid_m, GROUP_SIZE_M)
                rem = local_tile % num_pid_in_group
                pid_m = first_pid_m + (rem % group_size_m)
                pid_h = rem // group_size_m

                offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
                offs_k = tl.arange(0, BLOCK_K)
                mask_m = offs_m < m_e
                mask_h = offs_h < H

                acc_g = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)
                acc_u = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)
                x_base = x_ptr + (start + offs_m[:, None]) * stride_xm
                wg_base = w_ptr + e * stride_we + offs_h[None, :] * stride_wn
                wu_base = w_ptr + e * stride_we + (H + offs_h[None, :]) * stride_wn

                for k0 in range(0, K, BLOCK_K):
                    k_idx = k0 + offs_k
                    if EVEN_K:
                        a = tl.load(x_base + k_idx[None, :] * stride_xk, mask=mask_m[:, None], other=0.0)
                        if EVEN_H:
                            bg = tl.load(wg_base + k_idx[:, None] * stride_wk)
                            bu = tl.load(wu_base + k_idx[:, None] * stride_wk)
                        else:
                            bg = tl.load(wg_base + k_idx[:, None] * stride_wk, mask=mask_h[None, :], other=0.0)
                            bu = tl.load(wu_base + k_idx[:, None] * stride_wk, mask=mask_h[None, :], other=0.0)
                    else:
                        mask_k = k_idx < K
                        a = tl.load(x_base + k_idx[None, :] * stride_xk, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                        bg = tl.load(wg_base + k_idx[:, None] * stride_wk, mask=mask_k[:, None] & mask_h[None, :], other=0.0)
                        bu = tl.load(wu_base + k_idx[:, None] * stride_wk, mask=mask_k[:, None] & mask_h[None, :], other=0.0)
                    acc_g = tl.dot(a, bg, acc_g)
                    acc_u = tl.dot(a, bu, acc_u)

                g_bf16 = acc_g.to(gu_ptr.dtype.element_ty)
                u_bf16 = acc_u.to(gu_ptr.dtype.element_ty)
                gu_row = gu_ptr + (start + offs_m[:, None]) * stride_gum
                h_ptrs = h_ptr + (start + offs_m[:, None]) * stride_hm + offs_h[None, :] * stride_hn

                gf = g_bf16.to(tl.float32)
                uf = u_bf16.to(tl.float32)
                he = ((gf * tl.sigmoid(gf) * SILU_SCALE) * uf).to(h_ptr.dtype.element_ty)

                if EVEN_H:
                    tl.store(gu_row + offs_h[None, :] * stride_gun, g_bf16, mask=mask_m[:, None])
                    tl.store(gu_row + (H + offs_h[None, :]) * stride_gun, u_bf16, mask=mask_m[:, None])
                    tl.store(h_ptrs, he, mask=mask_m[:, None])
                else:
                    m2d = mask_m[:, None] & mask_h[None, :]
                    tl.store(gu_row + offs_h[None, :] * stride_gun, g_bf16, mask=m2d)
                    tl.store(gu_row + (H + offs_h[None, :]) * stride_gun, u_bf16, mask=m2d)
                    tl.store(h_ptrs, he, mask=m2d)

                tile_idx += CUS_PER_XCD

            accum_tiles = next_accum


@triton.jit
def _grouped_gemm_nn_persistent_kernel(
    dy_ptr,
    w_ptr,
    dx_ptr,
    offs_ptr,
    scale_ptr,
    stride_dym,
    stride_dyn,
    stride_we,
    stride_wn,
    stride_wk,
    stride_dxm,
    stride_dxk,
    E: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    CUS_PER_XCD: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """
    XCD-pinned persistent grouped GEMM for dX: dX[start:end, :] = (dY[start:end, :] @ W[e, :, :]) * scale
    """
    raw_pid = tl.program_id(0)
    xcd = raw_pid % NUM_XCDS
    cu_in_xcd = raw_pid // NUM_XCDS

    num_k_tiles = tl.cdiv(K, BLOCK_K)
    tile_idx = cu_in_xcd
    accum_tiles = 0
    s_out = tl.load(scale_ptr) if HAS_SCALE else 1.0

    for e_local in range(E // NUM_XCDS):
        e = e_local * NUM_XCDS + xcd
        start = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        end = tl.load(offs_ptr + e)
        m_e = end - start
        if m_e > 0:
            num_m_tiles = tl.cdiv(m_e, BLOCK_M)
            num_e_tiles = num_m_tiles * num_k_tiles
            next_accum = accum_tiles + num_e_tiles

            while tile_idx < next_accum:
                local_tile = tile_idx - accum_tiles
                num_pid_in_group = GROUP_SIZE_M * num_k_tiles
                group_id = local_tile // num_pid_in_group
                first_pid_m = group_id * GROUP_SIZE_M
                group_size_m = tl.minimum(num_m_tiles - first_pid_m, GROUP_SIZE_M)
                rem = local_tile % num_pid_in_group
                pid_m = first_pid_m + (rem % group_size_m)
                pid_k = rem // group_size_m

                offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
                offs_n = tl.arange(0, BLOCK_N)
                mask_m = offs_m < m_e
                mask_k = offs_k < K

                acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
                dy_base = dy_ptr + (start + offs_m[:, None]) * stride_dym
                w_base = w_ptr + e * stride_we + offs_k[None, :] * stride_wk

                for n0 in range(0, N, BLOCK_N):
                    n_idx = n0 + offs_n
                    if EVEN_N:
                        a = tl.load(dy_base + n_idx[None, :] * stride_dyn, mask=mask_m[:, None], other=0.0)
                        if EVEN_K:
                            b = tl.load(w_base + n_idx[:, None] * stride_wn)
                        else:
                            b = tl.load(w_base + n_idx[:, None] * stride_wn, mask=mask_k[None, :], other=0.0)
                    else:
                        mask_n = n_idx < N
                        a = tl.load(dy_base + n_idx[None, :] * stride_dyn, mask=mask_m[:, None] & mask_n[None, :], other=0.0)
                        b = tl.load(w_base + n_idx[:, None] * stride_wn, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
                    acc = tl.dot(a, b, acc)

                if HAS_SCALE:
                    acc = acc * s_out
                dx_ptrs = dx_ptr + (start + offs_m[:, None]) * stride_dxm + offs_k[None, :] * stride_dxk
                if EVEN_K:
                    tl.store(dx_ptrs, acc.to(dx_ptr.dtype.element_ty), mask=mask_m[:, None])
                else:
                    tl.store(dx_ptrs, acc.to(dx_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_k[None, :])

                tile_idx += CUS_PER_XCD

            accum_tiles = next_accum


@triton.jit
def _grouped_gemm_nn_swiglu_bwd_persistent_kernel(
    dy_ptr,
    w_ptr,
    gu_ptr,
    dgu_ptr,
    offs_ptr,
    stride_dym,
    stride_dyn,
    stride_we,
    stride_wn,
    stride_wh,
    stride_gum,
    stride_gun,
    stride_dgum,
    stride_dgun,
    E: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    CUS_PER_XCD: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SILU_SCALE: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_H: tl.constexpr,
):
    """
    Fused w_down_exp dX + SwiGLU backward:
      dh[start:end, :] = dY[start:end, :] @ W2[e, :, :]  (kept in registers!)
      g, u = gu[start:end, :H], gu[start:end, H:]
      dgu[:, :H], dgu[:, H:] = swiglu_bwd(dh, g, u)
    Eliminates writing & re-reading dh [M, H] (~620 MB/layer) from HBM and eliminates a kernel launch.
    """
    raw_pid = tl.program_id(0)
    xcd = raw_pid % NUM_XCDS
    cu_in_xcd = raw_pid // NUM_XCDS

    num_h_tiles = tl.cdiv(H, BLOCK_H)
    tile_idx = cu_in_xcd
    accum_tiles = 0

    for e_local in range(E // NUM_XCDS):
        e = e_local * NUM_XCDS + xcd
        start = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        end = tl.load(offs_ptr + e)
        m_e = end - start
        if m_e > 0:
            num_m_tiles = tl.cdiv(m_e, BLOCK_M)
            num_e_tiles = num_m_tiles * num_h_tiles
            next_accum = accum_tiles + num_e_tiles

            while tile_idx < next_accum:
                local_tile = tile_idx - accum_tiles
                num_pid_in_group = GROUP_SIZE_M * num_h_tiles
                group_id = local_tile // num_pid_in_group
                first_pid_m = group_id * GROUP_SIZE_M
                group_size_m = tl.minimum(num_m_tiles - first_pid_m, GROUP_SIZE_M)
                rem = local_tile % num_pid_in_group
                pid_m = first_pid_m + (rem % group_size_m)
                pid_h = rem // group_size_m

                offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
                offs_n = tl.arange(0, BLOCK_N)
                mask_m = offs_m < m_e
                mask_h = offs_h < H

                acc_dh = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)
                dy_base = dy_ptr + (start + offs_m[:, None]) * stride_dym
                w_base = w_ptr + e * stride_we + offs_h[None, :] * stride_wh

                for n0 in range(0, N, BLOCK_N):
                    n_idx = n0 + offs_n
                    if EVEN_N:
                        a = tl.load(dy_base + n_idx[None, :] * stride_dyn, mask=mask_m[:, None], other=0.0)
                        if EVEN_H:
                            b = tl.load(w_base + n_idx[:, None] * stride_wn)
                        else:
                            b = tl.load(w_base + n_idx[:, None] * stride_wn, mask=mask_h[None, :], other=0.0)
                    else:
                        mask_n = n_idx < N
                        a = tl.load(dy_base + n_idx[None, :] * stride_dyn, mask=mask_m[:, None] & mask_n[None, :], other=0.0)
                        b = tl.load(w_base + n_idx[:, None] * stride_wn, mask=mask_n[:, None] & mask_h[None, :], other=0.0)
                    acc_dh = tl.dot(a, b, acc_dh)

                # Cast dh to bf16-equivalent? Keep FP32 for higher precision (matches bf16 dh within ~1e-3)
                gu_row = gu_ptr + (start + offs_m[:, None]) * stride_gum
                dgu_row = dgu_ptr + (start + offs_m[:, None]) * stride_dgum
                if EVEN_H:
                    g = tl.load(gu_row + offs_h[None, :] * stride_gun, mask=mask_m[:, None], other=0.0).to(tl.float32)
                    u = tl.load(gu_row + (H + offs_h[None, :]) * stride_gun, mask=mask_m[:, None], other=0.0).to(tl.float32)
                else:
                    m2d = mask_m[:, None] & mask_h[None, :]
                    g = tl.load(gu_row + offs_h[None, :] * stride_gun, mask=m2d, other=0.0).to(tl.float32)
                    u = tl.load(gu_row + (H + offs_h[None, :]) * stride_gun, mask=m2d, other=0.0).to(tl.float32)

                sig = tl.sigmoid(g)
                silu_g = g * sig * SILU_SCALE
                dg = acc_dh * u * sig * (1.0 + g * (1.0 - sig)) * SILU_SCALE
                du = acc_dh * silu_g

                if EVEN_H:
                    tl.store(dgu_row + offs_h[None, :] * stride_dgun, dg.to(dgu_ptr.dtype.element_ty), mask=mask_m[:, None])
                    tl.store(dgu_row + (H + offs_h[None, :]) * stride_dgun, du.to(dgu_ptr.dtype.element_ty), mask=mask_m[:, None])
                else:
                    m2d = mask_m[:, None] & mask_h[None, :]
                    tl.store(dgu_row + offs_h[None, :] * stride_dgun, dg.to(dgu_ptr.dtype.element_ty), mask=m2d)
                    tl.store(dgu_row + (H + offs_h[None, :]) * stride_dgun, du.to(dgu_ptr.dtype.element_ty), mask=m2d)

                tile_idx += CUS_PER_XCD

            accum_tiles = next_accum


@triton.jit
def _grouped_gemm_dw_kernel(
    dy_ptr,
    x_ptr,
    dw_ptr,
    offs_ptr,
    scale_ptr,
    stride_dym,
    stride_dyn,
    stride_xm,
    stride_xk,
    stride_dwe,
    stride_dwn,
    stride_dwk,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_N_TILES: tl.constexpr,
    NUM_K_TILES: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """
    XCD-swizzled coalesced grouped GEMM for dW: dW[e, :, :] = (dY[start:end, :]^T @ X[start:end, :]) * scale
    Maps all (pid_n, pid_k) tiles of expert `e` onto XCD `e % NUM_XCDS` so dY[e] & X[e] reuse the 4MB XCD L2,
    and splits the M-loop into unmasked full blocks + at most one masked tail block (+54% faster on MI325X).
    """
    raw_pid = tl.program_id(0)
    tiles_per_exp = NUM_N_TILES * NUM_K_TILES
    xcd = raw_pid % NUM_XCDS
    within_xcd = raw_pid // NUM_XCDS
    e_local = within_xcd // tiles_per_exp
    e = e_local * NUM_XCDS + xcd
    nk = within_xcd % tiles_per_exp
    pid_n = nk // NUM_K_TILES
    pid_k = nk % NUM_K_TILES

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_n = offs_n < N
    mask_k = offs_k < K

    start = 0 if e == 0 else tl.load(offs_ptr + e - 1)
    end = tl.load(offs_ptr + e)
    m_e = end - start

    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    if m_e > 0:
        offs_m = tl.arange(0, BLOCK_M)
        dy_base = dy_ptr + offs_n[None, :] * stride_dyn
        x_base = x_ptr + offs_k[None, :] * stride_xk

        m0 = start
        end_full = start + (m_e // BLOCK_M) * BLOCK_M
        while m0 < end_full:
            m_idx = m0 + offs_m
            if EVEN_N:
                a_t = tl.load(dy_base + m_idx[:, None] * stride_dym)
            else:
                a_t = tl.load(dy_base + m_idx[:, None] * stride_dym, mask=mask_n[None, :], other=0.0)
            if EVEN_K:
                b = tl.load(x_base + m_idx[:, None] * stride_xm)
            else:
                b = tl.load(x_base + m_idx[:, None] * stride_xm, mask=mask_k[None, :], other=0.0)
            acc = tl.dot(tl.trans(a_t), b, acc)
            m0 += BLOCK_M
        if m0 < end:
            m_idx = m0 + offs_m
            mask_m = m_idx < end
            if EVEN_N:
                a_t = tl.load(dy_base + m_idx[:, None] * stride_dym, mask=mask_m[:, None], other=0.0)
            else:
                a_t = tl.load(dy_base + m_idx[:, None] * stride_dym, mask=mask_m[:, None] & mask_n[None, :], other=0.0)
            if EVEN_K:
                b = tl.load(x_base + m_idx[:, None] * stride_xm, mask=mask_m[:, None], other=0.0)
            else:
                b = tl.load(x_base + m_idx[:, None] * stride_xm, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            acc = tl.dot(tl.trans(a_t), b, acc)

        if HAS_SCALE:
            acc = acc * tl.load(scale_ptr)

    dw_ptrs = dw_ptr + e * stride_dwe + offs_n[:, None] * stride_dwn + offs_k[None, :] * stride_dwk
    if EVEN_N and EVEN_K:
        tl.store(dw_ptrs, acc.to(dw_ptr.dtype.element_ty))
    else:
        tl.store(dw_ptrs, acc.to(dw_ptr.dtype.element_ty), mask=mask_n[:, None] & mask_k[None, :])


def _get_num_sms(device: torch.device) -> int:
    props = torch.cuda.get_device_properties(device)
    return int(props.multi_processor_count)


def _is_rocm() -> bool:
    return bool(getattr(torch.version, "hip", None))


def _xcd_topology(device: torch.device, num_experts: int) -> tuple[int, int, int]:
    num_sms = _get_num_sms(device)
    if _is_rocm() and num_sms % 8 == 0 and num_experts % 8 == 0:
        return num_sms, 8, num_sms // 8
    return num_sms, 1, num_sms


def _cdna3_kwargs() -> dict:
    if _is_rocm():
        return {"kpack": 2, "waves_per_eu": 2, "matrix_instr_nonkdim": 16}
    return {}


def _fp8_dtype_and_max() -> tuple[torch.dtype, float]:
    if _is_rocm() and hasattr(torch, "float8_e4m3fnuz"):
        return torch.float8_e4m3fnuz, 240.0
    return torch.float8_e4m3fn, 448.0


@triton.jit
def _absmax_kernel(x_ptr, amax_i32_ptr, n_elements, BLOCK: tl.constexpr):
    """Single-read zero-allocation absmax via monotonic IEEE-754 non-negative float32 bitcast."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    v = tl.abs(tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    m = tl.max(v, axis=0)
    tl.atomic_max(amax_i32_ptr, m.to(tl.int32, bitcast=True))


@triton.jit
def _quant_fp8_kernel(
    x_ptr,
    y_ptr,
    scale_ptr,
    n_elements,
    FP8_MAX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    inv_scale = 1.0 / tl.load(scale_ptr)
    v = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32) * inv_scale
    v = tl.clamp(v, -FP8_MAX, FP8_MAX)
    tl.store(y_ptr + offs, v.to(y_ptr.dtype.element_ty), mask=mask)


def _fast_absmax_scale(t: torch.Tensor, fp8_max: float) -> torch.Tensor:
    """Zero-allocation single-pass absmax -> fp32 scale tensor [1]."""
    n = t.numel()
    if n == 0:
        return torch.ones(1, device=t.device, dtype=torch.float32)
    amax_i32 = torch.zeros(1, device=t.device, dtype=torch.int32)
    BLOCK = 8192
    _absmax_kernel[(triton.cdiv(n, BLOCK),)](t, amax_i32, n, BLOCK=BLOCK, num_warps=8)
    amax_f32 = amax_i32.view(torch.float32)
    return amax_f32.clamp_min(1e-12) / fp8_max


def _quantize_to_fp8(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast zero-alloc per-tensor dynamic FP8 quantization (returns contiguous fp8 tensor + fp32 scale)."""
    fp8_dtype, fp8_max = _fp8_dtype_and_max()
    t = t.contiguous()
    scale = _fast_absmax_scale(t, fp8_max)
    out = torch.empty_like(t, dtype=fp8_dtype)
    n = t.numel()
    if n > 0:
        BLOCK = 8192
        _quant_fp8_kernel[(triton.cdiv(n, BLOCK),)](
            t, out, scale, n, FP8_MAX=fp8_max, BLOCK=BLOCK, num_warps=8
        )
    return out, scale


class _TritonGroupedLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        # x: [M_total, K], w: [E, N, K], offs: [E] int32
        x = x.contiguous()
        w = w.contiguous()
        offs = offs.contiguous()
        M, K = x.shape
        E, N, Kw = w.shape
        assert Kw == K, f"Shape mismatch: x={x.shape}, w={w.shape}"

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        if M > 0:
            num_sms, num_xcds, cus_per_xcd = _xcd_topology(x.device, E)
            _grouped_gemm_nt_persistent_kernel[(num_sms,)](
                x, w, y, offs, offs,
                x.stride(0), x.stride(1),
                w.stride(0), w.stride(1), w.stride(2),
                y.stride(0), y.stride(1),
                E=E, N=N, K=K, CUS_PER_XCD=cus_per_xcd, NUM_XCDS=num_xcds,
                BLOCK_M=256, BLOCK_N=128, BLOCK_K=64, GROUP_SIZE_M=8,
                HAS_SCALE=False,
                EVEN_K=(K % 64 == 0), EVEN_N=(N % 128 == 0),
                num_warps=8, num_stages=2, **_cdna3_kwargs(),
            )

        ctx.save_for_backward(x, w, offs)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, w, offs = ctx.saved_tensors
        dy = dy.contiguous()
        M, K = x.shape
        E, N, _ = w.shape
        extra = _cdna3_kwargs()
        num_sms, num_xcds, cus_per_xcd = _xcd_topology(x.device, E)

        dx = None
        dw = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty((M, K), device=x.device, dtype=x.dtype)
            if M > 0:
                _grouped_gemm_nn_persistent_kernel[(num_sms,)](
                    dy, w, dx, offs, offs,
                    dy.stride(0), dy.stride(1),
                    w.stride(0), w.stride(1), w.stride(2),
                    dx.stride(0), dx.stride(1),
                    E=E, N=N, K=K, CUS_PER_XCD=cus_per_xcd, NUM_XCDS=num_xcds,
                    BLOCK_M=128, BLOCK_K=128, BLOCK_N=128, GROUP_SIZE_M=8,
                    HAS_SCALE=False,
                    EVEN_N=(N % 128 == 0), EVEN_K=(K % 128 == 0),
                    num_warps=8, num_stages=2, **extra,
                )

        if ctx.needs_input_grad[1]:
            dw = torch.empty((E, N, K), device=w.device, dtype=w.dtype)
            BLOCK_N = 128
            BLOCK_K = 128
            BLOCK_M = 128
            nt = triton.cdiv(N, BLOCK_N)
            kt = triton.cdiv(K, BLOCK_K)
            _grouped_gemm_dw_kernel[(E * nt * kt,)](
                dy, x, dw, offs, offs,
                dy.stride(0), dy.stride(1),
                x.stride(0), x.stride(1),
                dw.stride(0), dw.stride(1), dw.stride(2),
                N=N, K=K,
                NUM_N_TILES=nt, NUM_K_TILES=kt, NUM_XCDS=num_xcds,
                BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, BLOCK_M=BLOCK_M,
                HAS_SCALE=False,
                EVEN_N=(N % BLOCK_N == 0), EVEN_K=(K % BLOCK_K == 0),
                num_warps=4, num_stages=2, **extra,
            )

        return dx, dw, None


class _TritonGroupedLinearSwiGLUFn(torch.autograd.Function):
    """Fused w_gate_up Grouped GEMM + SwiGLU activation (saves 1 full HBM read of `gu` in forward)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor, mp_silu: bool = False) -> torch.Tensor:
        x = x.contiguous()
        w = w.contiguous()
        offs = offs.contiguous()
        M, K = x.shape
        E, two_H, Kw = w.shape
        assert Kw == K and two_H % 2 == 0, f"Shape mismatch: x={x.shape}, w={w.shape}"
        H = two_H // 2
        silu_scale = (1.0 / 0.596) if mp_silu else 1.0

        gu = torch.empty((M, two_H), device=x.device, dtype=x.dtype)
        h_out = torch.empty((M, H), device=x.device, dtype=x.dtype)
        if M > 0:
            num_sms, num_xcds, cus_per_xcd = _xcd_topology(x.device, E)
            _grouped_gemm_nt_swiglu_persistent_kernel[(num_sms,)](
                x, w, gu, h_out, offs,
                x.stride(0), x.stride(1),
                w.stride(0), w.stride(1), w.stride(2),
                gu.stride(0), gu.stride(1),
                h_out.stride(0), h_out.stride(1),
                E=E, H=H, K=K, CUS_PER_XCD=cus_per_xcd, NUM_XCDS=num_xcds,
                BLOCK_M=128, BLOCK_H=64, BLOCK_K=128, GROUP_SIZE_M=8,
                SILU_SCALE=silu_scale,
                EVEN_K=(K % 128 == 0), EVEN_H=(H % 64 == 0),
                num_warps=8, num_stages=2, **_cdna3_kwargs(),
            )

        ctx.save_for_backward(x, w, offs, gu)
        ctx.silu_scale = silu_scale
        return h_out

    @staticmethod
    def backward(ctx, dh_out: torch.Tensor):
        x, w, offs, gu = ctx.saved_tensors
        dh_out = dh_out.contiguous()
        M, K = x.shape
        E, two_H, _ = w.shape
        H = two_H // 2
        extra = _cdna3_kwargs()
        num_sms, num_xcds, cus_per_xcd = _xcd_topology(x.device, E)

        dgu = torch.empty_like(gu)
        if M > 0:
            BLOCK_M_SW = 8
            BLOCK_H_SW = 64
            grid_sw = (triton.cdiv(M, BLOCK_M_SW), triton.cdiv(H, BLOCK_H_SW))
            _swiglu_bwd_kernel[grid_sw](
                dh_out, gu, dgu, M, H=H,
                BLOCK_M=BLOCK_M_SW, BLOCK_H=BLOCK_H_SW,
                SILU_SCALE=ctx.silu_scale, num_warps=4,
            )

        dx = None
        dw = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty((M, K), device=x.device, dtype=x.dtype)
            if M > 0:
                _grouped_gemm_nn_persistent_kernel[(num_sms,)](
                    dgu, w, dx, offs, offs,
                    dgu.stride(0), dgu.stride(1),
                    w.stride(0), w.stride(1), w.stride(2),
                    dx.stride(0), dx.stride(1),
                    E=E, N=two_H, K=K, CUS_PER_XCD=cus_per_xcd, NUM_XCDS=num_xcds,
                    BLOCK_M=128, BLOCK_K=128, BLOCK_N=128, GROUP_SIZE_M=8,
                    HAS_SCALE=False,
                    EVEN_N=(two_H % 128 == 0), EVEN_K=(K % 128 == 0),
                    num_warps=8, num_stages=2, **extra,
                )

        if ctx.needs_input_grad[1]:
            dw = torch.empty((E, two_H, K), device=w.device, dtype=w.dtype)
            BLOCK_N = 128
            BLOCK_K = 128
            BLOCK_M = 128
            nt = triton.cdiv(two_H, BLOCK_N)
            kt = triton.cdiv(K, BLOCK_K)
            _grouped_gemm_dw_kernel[(E * nt * kt,)](
                dgu, x, dw, offs, offs,
                dgu.stride(0), dgu.stride(1),
                x.stride(0), x.stride(1),
                dw.stride(0), dw.stride(1), dw.stride(2),
                N=two_H, K=K,
                NUM_N_TILES=nt, NUM_K_TILES=kt, NUM_XCDS=num_xcds,
                BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, BLOCK_M=BLOCK_M,
                HAS_SCALE=False,
                EVEN_N=(two_H % BLOCK_N == 0), EVEN_K=(K % BLOCK_K == 0),
                num_warps=4, num_stages=2, **extra,
            )

        return dx, dw, None, None


class _TritonMoEFFNSwiGLUFn(torch.autograd.Function):
    """
    Fully fused BF16 MoE SwiGLU FFN:
      Forward:  gu, h_e = fused_gemm_swiglu(x, w1, offs); out = gemm(h_e, w2, offs)
      Backward: dw2 = dout^T @ h_e; dgu = fused_gemm_swiglu_bwd(dout, w2, gu); dx = dgu @ w1; dw1 = dgu^T @ x
    Eliminates dh_e [M, H] HBM allocation/round-trip (~120 GB/step) and aligns H=576 tiles to BLOCK=64.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        offs: torch.Tensor,
        mp_silu: bool = False,
    ) -> torch.Tensor:
        x = x.contiguous()
        w1 = w1.contiguous()
        w2 = w2.contiguous()
        offs = offs.contiguous()
        M, K = x.shape
        E, two_H, Kw1 = w1.shape
        Ew2, Nw2, Hw2 = w2.shape
        assert Kw1 == K and two_H % 2 == 0 and Ew2 == E and Nw2 == K and Hw2 == two_H // 2
        H = Hw2
        silu_scale = (1.0 / 0.596) if mp_silu else 1.0

        gu = torch.empty((M, two_H), device=x.device, dtype=x.dtype)
        h_e = torch.empty((M, H), device=x.device, dtype=x.dtype)
        out = torch.empty((M, K), device=x.device, dtype=x.dtype)
        if M > 0:
            num_sms, num_xcds, cus_per_xcd = _xcd_topology(x.device, E)
            extra = _cdna3_kwargs()
            _grouped_gemm_nt_swiglu_persistent_kernel[(num_sms,)](
                x, w1, gu, h_e, offs,
                x.stride(0), x.stride(1),
                w1.stride(0), w1.stride(1), w1.stride(2),
                gu.stride(0), gu.stride(1),
                h_e.stride(0), h_e.stride(1),
                E=E, H=H, K=K, CUS_PER_XCD=cus_per_xcd, NUM_XCDS=num_xcds,
                BLOCK_M=128, BLOCK_H=64, BLOCK_K=128, GROUP_SIZE_M=8,
                SILU_SCALE=silu_scale,
                EVEN_K=(K % 128 == 0), EVEN_H=(H % 64 == 0),
                num_warps=8, num_stages=2, **extra,
            )
            _grouped_gemm_nt_persistent_kernel[(num_sms,)](
                h_e, w2, out, offs, offs,
                h_e.stride(0), h_e.stride(1),
                w2.stride(0), w2.stride(1), w2.stride(2),
                out.stride(0), out.stride(1),
                E=E, N=K, K=H, CUS_PER_XCD=cus_per_xcd, NUM_XCDS=num_xcds,
                BLOCK_M=256, BLOCK_N=128, BLOCK_K=64, GROUP_SIZE_M=8,
                HAS_SCALE=False,
                EVEN_K=(H % 64 == 0), EVEN_N=(K % 128 == 0),
                num_warps=8, num_stages=2, **extra,
            )

        ctx.save_for_backward(x, w1, w2, offs, gu, h_e)
        ctx.silu_scale = silu_scale
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        x, w1, w2, offs, gu, h_e = ctx.saved_tensors
        dout = dout.contiguous()
        M, K = x.shape
        E, two_H, _ = w1.shape
        H = two_H // 2
        extra = _cdna3_kwargs()
        num_sms, num_xcds, cus_per_xcd = _xcd_topology(x.device, E)

        dw2 = None
        if ctx.needs_input_grad[2]:
            dw2 = torch.empty((E, K, H), device=w2.device, dtype=w2.dtype)
            BLOCK_N = 128
            BLOCK_K = 128
            BLOCK_M = 128
            nt = triton.cdiv(K, BLOCK_N)
            kt = triton.cdiv(H, BLOCK_K)
            _grouped_gemm_dw_kernel[(E * nt * kt,)](
                dout, h_e, dw2, offs, offs,
                dout.stride(0), dout.stride(1),
                h_e.stride(0), h_e.stride(1),
                dw2.stride(0), dw2.stride(1), dw2.stride(2),
                N=K, K=H,
                NUM_N_TILES=nt, NUM_K_TILES=kt, NUM_XCDS=num_xcds,
                BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, BLOCK_M=BLOCK_M,
                HAS_SCALE=False,
                EVEN_N=(K % BLOCK_N == 0), EVEN_K=(H % BLOCK_K == 0),
                num_warps=4, num_stages=2, **extra,
            )

        dx = None
        dw1 = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            dgu = torch.empty_like(gu)
            if M > 0:
                _grouped_gemm_nn_swiglu_bwd_persistent_kernel[(num_sms,)](
                    dout, w2, gu, dgu, offs,
                    dout.stride(0), dout.stride(1),
                    w2.stride(0), w2.stride(1), w2.stride(2),
                    gu.stride(0), gu.stride(1),
                    dgu.stride(0), dgu.stride(1),
                    E=E, N=K, H=H, CUS_PER_XCD=cus_per_xcd, NUM_XCDS=num_xcds,
                    BLOCK_M=128, BLOCK_H=64, BLOCK_N=128, GROUP_SIZE_M=8,
                    SILU_SCALE=ctx.silu_scale,
                    EVEN_N=(K % 128 == 0), EVEN_H=(H % 64 == 0),
                    num_warps=8, num_stages=2, **extra,
                )

            if ctx.needs_input_grad[0]:
                dx = torch.empty((M, K), device=x.device, dtype=x.dtype)
                if M > 0:
                    _grouped_gemm_nn_persistent_kernel[(num_sms,)](
                        dgu, w1, dx, offs, offs,
                        dgu.stride(0), dgu.stride(1),
                        w1.stride(0), w1.stride(1), w1.stride(2),
                        dx.stride(0), dx.stride(1),
                        E=E, N=two_H, K=K, CUS_PER_XCD=cus_per_xcd, NUM_XCDS=num_xcds,
                        BLOCK_M=128, BLOCK_K=128, BLOCK_N=128, GROUP_SIZE_M=8,
                        HAS_SCALE=False,
                        EVEN_N=(two_H % 128 == 0), EVEN_K=(K % 128 == 0),
                        num_warps=8, num_stages=2, **extra,
                    )

            if ctx.needs_input_grad[1]:
                dw1 = torch.empty((E, two_H, K), device=w1.device, dtype=w1.dtype)
                BLOCK_N = 128
                BLOCK_K = 128
                BLOCK_M = 128
                nt = triton.cdiv(two_H, BLOCK_N)
                kt = triton.cdiv(K, BLOCK_K)
                _grouped_gemm_dw_kernel[(E * nt * kt,)](
                    dgu, x, dw1, offs, offs,
                    dgu.stride(0), dgu.stride(1),
                    x.stride(0), x.stride(1),
                    dw1.stride(0), dw1.stride(1), dw1.stride(2),
                    N=two_H, K=K,
                    NUM_N_TILES=nt, NUM_K_TILES=kt, NUM_XCDS=num_xcds,
                    BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, BLOCK_M=BLOCK_M,
                    HAS_SCALE=False,
                    EVEN_N=(two_H % BLOCK_N == 0), EVEN_K=(K % BLOCK_K == 0),
                    num_warps=4, num_stages=2, **extra,
                )

        return dx, dw1, dw2, None, None


class _TritonGroupedLinearFP8Fn(torch.autograd.Function):
    """
    Dynamic per-tensor FP8 (fp8e4m3fnuz on MI300/MI325X) Grouped GEMM for MoE FFN.
    Saves x_fp8 and w_fp8 for backward -> 50% less MoE activation VRAM and zero re-quant of x/w in bwd.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor, x_scale: torch.Tensor | None = None) -> torch.Tensor:
        offs = offs.contiguous()
        M, K = x.shape
        E, N, Kw = w.shape
        assert Kw == K, f"Shape mismatch: x={x.shape}, w={w.shape}"

        fp8_dtype, _ = _fp8_dtype_and_max()
        if x.dtype == fp8_dtype and x_scale is not None:
            x_fp8, s_x = x.contiguous(), x_scale
            out_dtype = w.dtype
        else:
            x_fp8, s_x = _quantize_to_fp8(x)
            out_dtype = x.dtype
        w_fp8, s_w = _quantize_to_fp8(w)
        s_out = s_x * s_w

        y = torch.empty((M, N), device=x.device, dtype=out_dtype)
        if M > 0:
            num_sms, num_xcds, cus_per_xcd = _xcd_topology(x.device, E)
            _grouped_gemm_nt_persistent_kernel[(num_sms,)](
                x_fp8, w_fp8, y, offs, s_out,
                x_fp8.stride(0), x_fp8.stride(1),
                w_fp8.stride(0), w_fp8.stride(1), w_fp8.stride(2),
                y.stride(0), y.stride(1),
                E=E, N=N, K=K, CUS_PER_XCD=cus_per_xcd, NUM_XCDS=num_xcds,
                BLOCK_M=256, BLOCK_N=128, BLOCK_K=128, GROUP_SIZE_M=8,
                HAS_SCALE=True,
                EVEN_K=(K % 128 == 0), EVEN_N=(N % 128 == 0),
                num_warps=8, num_stages=2, **_cdna3_kwargs(),
            )

        ctx.save_for_backward(x_fp8, s_x, w_fp8, s_w, offs)
        ctx.x_dtype = out_dtype
        ctx.w_dtype = w.dtype
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_fp8, s_x, w_fp8, s_w, offs = ctx.saved_tensors
        M, K = x_fp8.shape
        E, N, _ = w_fp8.shape
        extra = _cdna3_kwargs()
        num_sms, num_xcds, cus_per_xcd = _xcd_topology(x_fp8.device, E)

        dy_fp8, s_dy = _quantize_to_fp8(dy)
        dx = None
        dw = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty((M, K), device=x_fp8.device, dtype=ctx.x_dtype)
            if M > 0:
                s_dx = s_dy * s_w
                _grouped_gemm_nn_persistent_kernel[(num_sms,)](
                    dy_fp8, w_fp8, dx, offs, s_dx,
                    dy_fp8.stride(0), dy_fp8.stride(1),
                    w_fp8.stride(0), w_fp8.stride(1), w_fp8.stride(2),
                    dx.stride(0), dx.stride(1),
                    E=E, N=N, K=K, CUS_PER_XCD=cus_per_xcd, NUM_XCDS=num_xcds,
                    BLOCK_M=256, BLOCK_K=128, BLOCK_N=128, GROUP_SIZE_M=8,
                    HAS_SCALE=True,
                    EVEN_N=(N % 128 == 0), EVEN_K=(K % 128 == 0),
                    num_warps=8, num_stages=2, **extra,
                )

        if ctx.needs_input_grad[1]:
            dw = torch.empty((E, N, K), device=w_fp8.device, dtype=ctx.w_dtype)
            s_dw = s_dy * s_x
            BLOCK_N = 128
            BLOCK_K = 128
            BLOCK_M = 128
            nt = triton.cdiv(N, BLOCK_N)
            kt = triton.cdiv(K, BLOCK_K)
            _grouped_gemm_dw_kernel[(E * nt * kt,)](
                dy_fp8, x_fp8, dw, offs, s_dw,
                dy_fp8.stride(0), dy_fp8.stride(1),
                x_fp8.stride(0), x_fp8.stride(1),
                dw.stride(0), dw.stride(1), dw.stride(2),
                N=N, K=K,
                NUM_N_TILES=nt, NUM_K_TILES=kt, NUM_XCDS=num_xcds,
                BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, BLOCK_M=BLOCK_M,
                HAS_SCALE=True,
                EVEN_N=(N % BLOCK_N == 0), EVEN_K=(K % BLOCK_K == 0),
                num_warps=4, num_stages=2, **extra,
            )

        return dx, dw, None, None


def triton_grouped_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    offs: torch.Tensor,
    use_fp8: bool = False,
    x_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Computes Y[e] = X[e] @ W[e]^T for each expert e in [0, E)."""
    if use_fp8:
        return _TritonGroupedLinearFP8Fn.apply(x, w, offs, x_scale)
    return _TritonGroupedLinearFn.apply(x, w, offs)


def triton_grouped_linear_swiglu(
    x: torch.Tensor,
    w: torch.Tensor,
    offs: torch.Tensor,
    mp_silu: bool = False,
) -> torch.Tensor:
    """Fused BF16 w_gate_up Grouped GEMM + SwiGLU activation."""
    return _TritonGroupedLinearSwiGLUFn.apply(x, w, offs, mp_silu)


def triton_moe_ffn_swiglu(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    offs: torch.Tensor,
    mp_silu: bool = False,
) -> torch.Tensor:
    """Fully fused BF16 MoE SwiGLU FFN (fused fwd SwiGLU + fused bwd w2_dx+SwiGLU + 576-aligned dW)."""
    return _TritonMoEFFNSwiGLUFn.apply(x, w1, w2, offs, mp_silu)


@triton.jit
def _hist_128_kernel(exp_ptr, counts_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    e = tl.load(exp_ptr + offs, mask=mask, other=0).to(tl.int32)
    h = tl.histogram(e, 128)
    if pid * BLOCK + BLOCK > N:
        pad = (pid * BLOCK + BLOCK) - N
        e_ids = tl.arange(0, 128)
        h = tl.where(e_ids == 0, h - pad, h)
    tl.atomic_add(counts_ptr + tl.arange(0, 128), h)


def triton_hist_128(flat_exp_i32: torch.Tensor) -> torch.Tensor:
    """Fast zero-alloc int32 histogram over E=128 experts (replaces int64 cast + ones_like + scatter_add_)."""
    n = flat_exp_i32.numel()
    counts = torch.zeros(128, device=flat_exp_i32.device, dtype=torch.int32)
    if n > 0:
        BLOCK = 2048
        _hist_128_kernel[(triton.cdiv(n, BLOCK),)](flat_exp_i32, counts, n, BLOCK=BLOCK, num_warps=4)
    return counts


# ---------------------------------------------------------------------------
# Fused Zero-Atomic MoE Permute, SwiGLU, and Weighted Unpermute Kernels
# ---------------------------------------------------------------------------
@triton.jit
def _moe_permute_fwd_kernel(
    z_ptr,
    sorted_tok_ptr,
    out_ptr,
    M_exp,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    pid = tl.program_id(0)
    row_base = pid * ROWS_PER_CTA
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    for r in tl.static_range(ROWS_PER_CTA):
        row = row_base + r
        if row < M_exp:
            tok = tl.load(sorted_tok_ptr + row)
            if D == BLOCK_D:
                vals = tl.load(z_ptr + tok * D + offs_d)
                tl.store(out_ptr + row * D + offs_d, vals)
            else:
                vals = tl.load(z_ptr + tok * D + offs_d, mask=mask_d, other=0.0)
                tl.store(out_ptr + row * D + offs_d, vals, mask=mask_d)


@triton.jit
def _moe_permute_bwd_kernel(
    dz_sorted_ptr,
    inv_order_ptr,
    dz_ptr,
    M_tok,
    TOP_K: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    """Zero-atomic backward for permute: dz[t] = sum_{k=0..K-1} dz_sorted[inv_order[t, k]]."""
    pid = tl.program_id(0)
    t_base = pid * ROWS_PER_CTA
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    for r in tl.static_range(ROWS_PER_CTA):
        t = t_base + r
        if t < M_tok:
            acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            base_inv = inv_order_ptr + t * TOP_K
            for k in tl.static_range(TOP_K):
                slot = tl.load(base_inv + k)
                if D == BLOCK_D:
                    v = tl.load(dz_sorted_ptr + slot * D + offs_d).to(tl.float32)
                else:
                    v = tl.load(dz_sorted_ptr + slot * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                acc += v
            if D == BLOCK_D:
                tl.store(dz_ptr + t * D + offs_d, acc.to(dz_ptr.dtype.element_ty))
            else:
                tl.store(dz_ptr + t * D + offs_d, acc.to(dz_ptr.dtype.element_ty), mask=mask_d)


class _TritonMoEPermuteFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: torch.Tensor, sorted_tok: torch.Tensor, inv_order: torch.Tensor, top_k: int) -> torch.Tensor:
        z = z.contiguous()
        sorted_tok = sorted_tok.contiguous()
        inv_order = inv_order.contiguous()
        M_exp = sorted_tok.numel()
        D = z.size(1)
        BLOCK_D = triton.next_power_of_2(D)
        out = torch.empty((M_exp, D), device=z.device, dtype=z.dtype)
        if M_exp > 0:
            rows = 8 if BLOCK_D <= 512 else 2
            nw = 1 if ( _is_rocm() and BLOCK_D <= 512 ) else 4
            _moe_permute_fwd_kernel[(triton.cdiv(M_exp, rows),)](
                z, sorted_tok, out, M_exp, D=D, BLOCK_D=BLOCK_D, ROWS_PER_CTA=rows, num_warps=nw
            )
        ctx.save_for_backward(inv_order)
        ctx.M_tok = z.size(0)
        ctx.top_k = top_k
        return out

    @staticmethod
    def backward(ctx, dz_sorted: torch.Tensor):
        (inv_order,) = ctx.saved_tensors
        dz_sorted = dz_sorted.contiguous()
        M_tok = ctx.M_tok
        D = dz_sorted.size(1)
        BLOCK_D = triton.next_power_of_2(D)
        dz = torch.empty((M_tok, D), device=dz_sorted.device, dtype=dz_sorted.dtype)
        if M_tok > 0:
            rows = 4 if (_is_rocm() and BLOCK_D <= 512) else 1
            nw = 1 if (_is_rocm() and BLOCK_D <= 512) else 4
            _moe_permute_bwd_kernel[(triton.cdiv(M_tok, rows),)](
                dz_sorted, inv_order, dz, M_tok, TOP_K=ctx.top_k, D=D, BLOCK_D=BLOCK_D, ROWS_PER_CTA=rows, num_warps=nw
            )
        return dz, None, None, None


def triton_moe_permute(z: torch.Tensor, sorted_tok: torch.Tensor, inv_order: torch.Tensor, top_k: int) -> torch.Tensor:
    """Gathers z[sorted_tok] with zero-atomic Triton backward."""
    return _TritonMoEPermuteFn.apply(z, sorted_tok, inv_order, top_k)


@triton.jit
def _swiglu_fwd_kernel(gu_ptr, out_ptr, M, H: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr, SILU_SCALE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = (offs_m[:, None] < M) & (offs_h[None, :] < H)
    base = gu_ptr + offs_m[:, None] * (2 * H)
    g = tl.load(base + offs_h[None, :], mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + H + offs_h[None, :], mask=mask, other=0.0).to(tl.float32)
    out = (g * tl.sigmoid(g) * SILU_SCALE) * u
    tl.store(out_ptr + offs_m[:, None] * H + offs_h[None, :], out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _swiglu_bwd_kernel(dout_ptr, gu_ptr, dgu_ptr, M, H: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr, SILU_SCALE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = (offs_m[:, None] < M) & (offs_h[None, :] < H)
    base = gu_ptr + offs_m[:, None] * (2 * H)
    dout = tl.load(dout_ptr + offs_m[:, None] * H + offs_h[None, :], mask=mask, other=0.0).to(tl.float32)
    g = tl.load(base + offs_h[None, :], mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + H + offs_h[None, :], mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    silu_g = g * sig * SILU_SCALE
    dg = dout * u * sig * (1.0 + g * (1.0 - sig)) * SILU_SCALE
    du = dout * silu_g
    dgu_base = dgu_ptr + offs_m[:, None] * (2 * H)
    tl.store(dgu_base + offs_h[None, :], dg.to(dgu_ptr.dtype.element_ty), mask=mask)
    tl.store(dgu_base + H + offs_h[None, :], du.to(dgu_ptr.dtype.element_ty), mask=mask)


class _TritonSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gu: torch.Tensor, mp_silu: bool = False) -> torch.Tensor:
        gu = gu.contiguous()
        M, two_H = gu.shape
        H = two_H // 2
        BLOCK_M = 8
        BLOCK_H = 64
        silu_scale = (1.0 / 0.596) if mp_silu else 1.0
        out = torch.empty((M, H), device=gu.device, dtype=gu.dtype)
        if M > 0:
            grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(H, BLOCK_H))
            _swiglu_fwd_kernel[grid](gu, out, M, H=H, BLOCK_M=BLOCK_M, BLOCK_H=BLOCK_H, SILU_SCALE=silu_scale, num_warps=4)
        ctx.save_for_backward(gu)
        ctx.silu_scale = silu_scale
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        (gu,) = ctx.saved_tensors
        dout = dout.contiguous()
        M, two_H = gu.shape
        H = two_H // 2
        BLOCK_M = 8
        BLOCK_H = 64
        dgu = torch.empty_like(gu)
        if M > 0:
            grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(H, BLOCK_H))
            _swiglu_bwd_kernel[grid](dout, gu, dgu, M, H=H, BLOCK_M=BLOCK_M, BLOCK_H=BLOCK_H, SILU_SCALE=ctx.silu_scale, num_warps=4)
        return dgu, None


def triton_swiglu(gu: torch.Tensor, mp_silu: bool = False) -> torch.Tensor:
    """Fused SwiGLU: silu(gu[:, :H]) * gu[:, H:] (optionally EDM2 mp_silu 1/0.596 scaled)."""
    return _TritonSwiGLUFn.apply(gu, mp_silu)


@triton.jit
def _moe_weighted_unpermute_fwd_kernel(
    out_sorted_ptr,
    weights_ptr,
    inv_order_ptr,
    y_ptr,
    M_tok,
    TOP_K: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    """Zero-atomic weighted scatter-add: y[t] = sum_{k=0..K-1} out_sorted[inv_order[t, k]] * weights[t, k]."""
    pid = tl.program_id(0)
    t_base = pid * ROWS_PER_CTA
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    for r in tl.static_range(ROWS_PER_CTA):
        t = t_base + r
        if t < M_tok:
            acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            base_inv = inv_order_ptr + t * TOP_K
            base_w = weights_ptr + t * TOP_K
            for k in tl.static_range(TOP_K):
                slot = tl.load(base_inv + k)
                wk = tl.load(base_w + k).to(tl.float32)
                if D == BLOCK_D:
                    v = tl.load(out_sorted_ptr + slot * D + offs_d).to(tl.float32)
                else:
                    v = tl.load(out_sorted_ptr + slot * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                acc += v * wk
            if D == BLOCK_D:
                tl.store(y_ptr + t * D + offs_d, acc.to(y_ptr.dtype.element_ty))
            else:
                tl.store(y_ptr + t * D + offs_d, acc.to(y_ptr.dtype.element_ty), mask=mask_d)


@triton.jit
def _moe_weighted_unpermute_bwd_kernel(
    dy_ptr,
    out_sorted_ptr,
    weights_ptr,
    inv_order_ptr,
    dout_sorted_ptr,
    dweights_ptr,
    M_tok,
    TOP_K: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    """Zero-atomic backward: dout_sorted[slot] = dy[t] * w[t,k], dweights[t,k] = dot(dy[t], out_sorted[slot])."""
    pid = tl.program_id(0)
    t_base = pid * ROWS_PER_CTA
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    for r in tl.static_range(ROWS_PER_CTA):
        t = t_base + r
        if t < M_tok:
            if D == BLOCK_D:
                dy = tl.load(dy_ptr + t * D + offs_d).to(tl.float32)
            else:
                dy = tl.load(dy_ptr + t * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            base_inv = inv_order_ptr + t * TOP_K
            base_w = weights_ptr + t * TOP_K
            base_dw = dweights_ptr + t * TOP_K
            for k in tl.static_range(TOP_K):
                slot = tl.load(base_inv + k)
                wk = tl.load(base_w + k).to(tl.float32)
                if D == BLOCK_D:
                    tl.store(dout_sorted_ptr + slot * D + offs_d, (dy * wk).to(dout_sorted_ptr.dtype.element_ty))
                    o = tl.load(out_sorted_ptr + slot * D + offs_d).to(tl.float32)
                else:
                    tl.store(dout_sorted_ptr + slot * D + offs_d, (dy * wk).to(dout_sorted_ptr.dtype.element_ty), mask=mask_d)
                    o = tl.load(out_sorted_ptr + slot * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                dwk = tl.sum(dy * o, axis=0)
                tl.store(base_dw + k, dwk.to(dweights_ptr.dtype.element_ty))


class _TritonMoEWeightedUnpermuteFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out_sorted: torch.Tensor, weights: torch.Tensor, inv_order: torch.Tensor) -> torch.Tensor:
        # out_sorted: [M_tok * K, D], weights: [M_tok, K], inv_order: [M_tok, K] int32
        out_sorted = out_sorted.contiguous()
        weights = weights.contiguous()
        inv_order = inv_order.contiguous()
        M_tok, top_k = weights.shape
        D = out_sorted.size(1)
        BLOCK_D = triton.next_power_of_2(D)
        y = torch.empty((M_tok, D), device=out_sorted.device, dtype=out_sorted.dtype)
        if M_tok > 0:
            rows = 4 if (_is_rocm() and BLOCK_D <= 512) else 1
            nw = 1 if (_is_rocm() and BLOCK_D <= 512) else 4
            _moe_weighted_unpermute_fwd_kernel[(triton.cdiv(M_tok, rows),)](
                out_sorted, weights, inv_order, y, M_tok, TOP_K=top_k, D=D, BLOCK_D=BLOCK_D, ROWS_PER_CTA=rows, num_warps=nw
            )
        ctx.save_for_backward(out_sorted, weights, inv_order)
        ctx.top_k = top_k
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        out_sorted, weights, inv_order = ctx.saved_tensors
        dy = dy.contiguous()
        M_tok, top_k = weights.shape
        D = dy.size(1)
        BLOCK_D = triton.next_power_of_2(D)
        dout_sorted = torch.empty_like(out_sorted)
        dweights = torch.empty_like(weights)
        if M_tok > 0:
            rows = 4 if (_is_rocm() and BLOCK_D <= 512) else 1
            nw = 1 if (_is_rocm() and BLOCK_D <= 512) else 4
            _moe_weighted_unpermute_bwd_kernel[(triton.cdiv(M_tok, rows),)](
                dy, out_sorted, weights, inv_order, dout_sorted, dweights,
                M_tok, TOP_K=top_k, D=D, BLOCK_D=BLOCK_D, ROWS_PER_CTA=rows, num_warps=nw
            )
        return dout_sorted, dweights, None


def triton_moe_weighted_unpermute(out_sorted: torch.Tensor, weights: torch.Tensor, inv_order: torch.Tensor) -> torch.Tensor:
    """Zero-atomic weighted MoE unpermute + reduction with fused backward."""
    return _TritonMoEWeightedUnpermuteFn.apply(out_sorted, weights, inv_order)
