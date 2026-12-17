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
    NUM_SMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """
    Persistent grouped GEMM: Y[start:end, :] = X[start:end, :] @ W[e, :, :]^T
    where X is [M_total, K], W is [E, N, K], Y is [M_total, N].
    """
    pid = tl.program_id(0)
    num_n_tiles = tl.cdiv(N, BLOCK_N)
    tile_idx = pid
    accum_tiles = 0

    for e in range(E):
        start = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        end = tl.load(offs_ptr + e)
        m_e = end - start
        if m_e > 0:
            num_m_tiles = tl.cdiv(m_e, BLOCK_M)
            num_e_tiles = num_m_tiles * num_n_tiles
            next_accum = accum_tiles + num_e_tiles

            while tile_idx < next_accum:
                local_tile = tile_idx - accum_tiles
                # L2-friendly swizzle across (m_tile, n_tile)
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
                    mask_k = k_idx < K
                    a = tl.load(x_base + k_idx[None, :] * stride_xk, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                    b = tl.load(w_base + k_idx[:, None] * stride_wk, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
                    acc = tl.dot(a, b, acc)

                y_ptrs = y_ptr + (start + offs_m[:, None]) * stride_ym + offs_n[None, :] * stride_yn
                tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])

                tile_idx += NUM_SMS

            accum_tiles = next_accum


@triton.jit
def _grouped_gemm_nn_persistent_kernel(
    dy_ptr,
    w_ptr,
    dx_ptr,
    offs_ptr,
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
    NUM_SMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """
    Persistent grouped GEMM for dX: dX[start:end, :] = dY[start:end, :] @ W[e, :, :]
    where dY is [M_total, N], W is [E, N, K], dX is [M_total, K].
    """
    pid = tl.program_id(0)
    num_k_tiles = tl.cdiv(K, BLOCK_K)
    tile_idx = pid
    accum_tiles = 0

    for e in range(E):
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
                    mask_n = n_idx < N
                    a = tl.load(dy_base + n_idx[None, :] * stride_dyn, mask=mask_m[:, None] & mask_n[None, :], other=0.0)
                    b = tl.load(w_base + n_idx[:, None] * stride_wn, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
                    acc = tl.dot(a, b, acc)

                dx_ptrs = dx_ptr + (start + offs_m[:, None]) * stride_dxm + offs_k[None, :] * stride_dxk
                tl.store(dx_ptrs, acc.to(dx_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_k[None, :])

                tile_idx += NUM_SMS

            accum_tiles = next_accum


@triton.jit
def _grouped_gemm_dw_kernel(
    dy_ptr,
    x_ptr,
    dw_ptr,
    offs_ptr,
    stride_dym,
    stride_dyn,
    stride_xm,
    stride_xk,
    stride_dwe,
    stride_dwn,
    stride_dwk,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """
    Grouped GEMM for dW: dW[e, :, :] = dY[start:end, :]^T @ X[start:end, :]
    Grid: (E, cdiv(N, BLOCK_N), cdiv(K, BLOCK_K)).
    Zero atomics, exact FP32 accumulation, handles empty experts cleanly.
    """
    e = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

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
        dy_base = dy_ptr + offs_n[:, None] * stride_dyn
        x_base = x_ptr + offs_k[None, :] * stride_xk

        m0 = start
        while m0 < end:
            m_idx = m0 + offs_m
            mask_m = m_idx < end
            # Load dY^T tile [BLOCK_N, BLOCK_M] and X tile [BLOCK_M, BLOCK_K]
            a = tl.load(dy_base + m_idx[None, :] * stride_dym, mask=mask_n[:, None] & mask_m[None, :], other=0.0)
            b = tl.load(x_base + m_idx[:, None] * stride_xm, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            acc = tl.dot(a, b, acc)
            m0 += BLOCK_M

    dw_ptrs = dw_ptr + e * stride_dwe + offs_n[:, None] * stride_dwn + offs_k[None, :] * stride_dwk
    tl.store(dw_ptrs, acc.to(dw_ptr.dtype.element_ty), mask=mask_n[:, None] & mask_k[None, :])


def _get_num_sms(device: torch.device) -> int:
    props = torch.cuda.get_device_properties(device)
    return int(props.multi_processor_count)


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
            num_sms = _get_num_sms(x.device)
            _grouped_gemm_nt_persistent_kernel[(num_sms,)](
                x, w, y, offs,
                x.stride(0), x.stride(1),
                w.stride(0), w.stride(1), w.stride(2),
                y.stride(0), y.stride(1),
                E=E, N=N, K=K, NUM_SMS=num_sms,
                BLOCK_M=256, BLOCK_N=128, BLOCK_K=64, GROUP_SIZE_M=8,
                num_warps=8, num_stages=2,
            )

        ctx.save_for_backward(x, w, offs)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, w, offs = ctx.saved_tensors
        dy = dy.contiguous()
        M, K = x.shape
        E, N, _ = w.shape

        dx = None
        dw = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty((M, K), device=x.device, dtype=x.dtype)
            if M > 0:
                num_sms = _get_num_sms(x.device)
                _grouped_gemm_nn_persistent_kernel[(num_sms,)](
                    dy, w, dx, offs,
                    dy.stride(0), dy.stride(1),
                    w.stride(0), w.stride(1), w.stride(2),
                    dx.stride(0), dx.stride(1),
                    E=E, N=N, K=K, NUM_SMS=num_sms,
                    BLOCK_M=128, BLOCK_K=256, BLOCK_N=64, GROUP_SIZE_M=8,
                    num_warps=8, num_stages=2,
                )

        if ctx.needs_input_grad[1]:
            dw = torch.empty((E, N, K), device=w.device, dtype=w.dtype)
            BLOCK_N = 128
            BLOCK_K = 128
            BLOCK_M = 64
            grid = (E, triton.cdiv(N, BLOCK_N), triton.cdiv(K, BLOCK_K))
            _grouped_gemm_dw_kernel[grid](
                dy, x, dw, offs,
                dy.stride(0), dy.stride(1),
                x.stride(0), x.stride(1),
                dw.stride(0), dw.stride(1), dw.stride(2),
                N=N, K=K,
                BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, BLOCK_M=BLOCK_M,
                num_warps=8, num_stages=2,
            )

        return dx, dw, None


def triton_grouped_linear(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Computes Y[e] = X[e] @ W[e]^T for each expert e in [0, E)."""
    return _TritonGroupedLinearFn.apply(x, w, offs)
