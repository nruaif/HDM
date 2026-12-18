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
    NUM_SMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    HAS_SCALE: tl.constexpr,
):
    """
    Persistent grouped GEMM: Y[start:end, :] = (X[start:end, :] @ W[e, :, :]^T) * scale
    where X is [M_total, K], W is [E, N, K], Y is [M_total, N]. Supports BF16 & FP8.
    """
    pid = tl.program_id(0)
    num_n_tiles = tl.cdiv(N, BLOCK_N)
    tile_idx = pid
    accum_tiles = 0
    s_out = tl.load(scale_ptr) if HAS_SCALE else 1.0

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

                if HAS_SCALE:
                    acc = acc * s_out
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
    NUM_SMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    HAS_SCALE: tl.constexpr,
):
    """
    Persistent grouped GEMM for dX: dX[start:end, :] = (dY[start:end, :] @ W[e, :, :]) * scale
    where dY is [M_total, N], W is [E, N, K], dX is [M_total, K]. Supports BF16 & FP8.
    """
    pid = tl.program_id(0)
    num_k_tiles = tl.cdiv(K, BLOCK_K)
    tile_idx = pid
    accum_tiles = 0
    s_out = tl.load(scale_ptr) if HAS_SCALE else 1.0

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

                if HAS_SCALE:
                    acc = acc * s_out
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
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_SCALE: tl.constexpr,
):
    """
    Coalesced grouped GEMM for dW: dW[e, :, :] = (dY[start:end, :]^T @ X[start:end, :]) * scale
    Loads dY as [BLOCK_M, BLOCK_N] (coalesced) and transposes in registers via tl.trans.
    Zero atomics, exact FP32 accumulation, handles empty experts cleanly. Supports BF16 & FP8.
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
        dy_base = dy_ptr + offs_n[None, :] * stride_dyn
        x_base = x_ptr + offs_k[None, :] * stride_xk

        m0 = start
        while m0 < end:
            m_idx = m0 + offs_m
            mask_m = m_idx < end
            a_t = tl.load(dy_base + m_idx[:, None] * stride_dym, mask=mask_m[:, None] & mask_n[None, :], other=0.0)
            b = tl.load(x_base + m_idx[:, None] * stride_xm, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            acc = tl.dot(tl.trans(a_t), b, acc)
            m0 += BLOCK_M

        if HAS_SCALE:
            acc = acc * tl.load(scale_ptr)

    dw_ptrs = dw_ptr + e * stride_dwe + offs_n[:, None] * stride_dwn + offs_k[None, :] * stride_dwk
    tl.store(dw_ptrs, acc.to(dw_ptr.dtype.element_ty), mask=mask_n[:, None] & mask_k[None, :])


def _get_num_sms(device: torch.device) -> int:
    props = torch.cuda.get_device_properties(device)
    return int(props.multi_processor_count)


def _is_rocm() -> bool:
    return bool(getattr(torch.version, "hip", None))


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
            num_sms = _get_num_sms(x.device)
            _grouped_gemm_nt_persistent_kernel[(num_sms,)](
                x, w, y, offs, offs,
                x.stride(0), x.stride(1),
                w.stride(0), w.stride(1), w.stride(2),
                y.stride(0), y.stride(1),
                E=E, N=N, K=K, NUM_SMS=num_sms,
                BLOCK_M=256, BLOCK_N=128, BLOCK_K=64, GROUP_SIZE_M=8,
                HAS_SCALE=False,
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

        dx = None
        dw = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty((M, K), device=x.device, dtype=x.dtype)
            if M > 0:
                num_sms = _get_num_sms(x.device)
                _grouped_gemm_nn_persistent_kernel[(num_sms,)](
                    dy, w, dx, offs, offs,
                    dy.stride(0), dy.stride(1),
                    w.stride(0), w.stride(1), w.stride(2),
                    dx.stride(0), dx.stride(1),
                    E=E, N=N, K=K, NUM_SMS=num_sms,
                    BLOCK_M=256, BLOCK_K=128, BLOCK_N=64, GROUP_SIZE_M=8,
                    HAS_SCALE=False,
                    num_warps=8, num_stages=2, **extra,
                )

        if ctx.needs_input_grad[1]:
            dw = torch.empty((E, N, K), device=w.device, dtype=w.dtype)
            BLOCK_N = 128
            BLOCK_K = 256 if K >= 256 else 128
            BLOCK_M = 64
            grid = (E, triton.cdiv(N, BLOCK_N), triton.cdiv(K, BLOCK_K))
            _grouped_gemm_dw_kernel[grid](
                dy, x, dw, offs, offs,
                dy.stride(0), dy.stride(1),
                x.stride(0), x.stride(1),
                dw.stride(0), dw.stride(1), dw.stride(2),
                N=N, K=K,
                BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, BLOCK_M=BLOCK_M,
                HAS_SCALE=False,
                num_warps=8, num_stages=2, **extra,
            )

        return dx, dw, None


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
            num_sms = _get_num_sms(x.device)
            _grouped_gemm_nt_persistent_kernel[(num_sms,)](
                x_fp8, w_fp8, y, offs, s_out,
                x_fp8.stride(0), x_fp8.stride(1),
                w_fp8.stride(0), w_fp8.stride(1), w_fp8.stride(2),
                y.stride(0), y.stride(1),
                E=E, N=N, K=K, NUM_SMS=num_sms,
                BLOCK_M=256, BLOCK_N=128, BLOCK_K=128, GROUP_SIZE_M=8,
                HAS_SCALE=True,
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

        dy_fp8, s_dy = _quantize_to_fp8(dy)
        dx = None
        dw = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty((M, K), device=x_fp8.device, dtype=ctx.x_dtype)
            if M > 0:
                s_dx = s_dy * s_w
                num_sms = _get_num_sms(x_fp8.device)
                _grouped_gemm_nn_persistent_kernel[(num_sms,)](
                    dy_fp8, w_fp8, dx, offs, s_dx,
                    dy_fp8.stride(0), dy_fp8.stride(1),
                    w_fp8.stride(0), w_fp8.stride(1), w_fp8.stride(2),
                    dx.stride(0), dx.stride(1),
                    E=E, N=N, K=K, NUM_SMS=num_sms,
                    BLOCK_M=256, BLOCK_K=128, BLOCK_N=128, GROUP_SIZE_M=8,
                    HAS_SCALE=True,
                    num_warps=8, num_stages=2, **extra,
                )

        if ctx.needs_input_grad[1]:
            dw = torch.empty((E, N, K), device=w_fp8.device, dtype=ctx.w_dtype)
            s_dw = s_dy * s_x
            BLOCK_N = 128
            BLOCK_K = 256 if K >= 256 else 128
            BLOCK_M = 128
            grid = (E, triton.cdiv(N, BLOCK_N), triton.cdiv(K, BLOCK_K))
            _grouped_gemm_dw_kernel[grid](
                dy_fp8, x_fp8, dw, offs, s_dw,
                dy_fp8.stride(0), dy_fp8.stride(1),
                x_fp8.stride(0), x_fp8.stride(1),
                dw.stride(0), dw.stride(1), dw.stride(2),
                N=N, K=K,
                BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, BLOCK_M=BLOCK_M,
                HAS_SCALE=True,
                num_warps=8, num_stages=2, **extra,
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
):
    pid = tl.program_id(0)
    if pid >= M_exp:
        return
    tok = tl.load(sorted_tok_ptr + pid)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    vals = tl.load(z_ptr + tok * D + offs_d, mask=mask_d, other=0.0)
    tl.store(out_ptr + pid * D + offs_d, vals, mask=mask_d)


@triton.jit
def _moe_permute_bwd_kernel(
    dz_sorted_ptr,
    inv_order_ptr,
    dz_ptr,
    M_tok,
    TOP_K: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Zero-atomic backward for permute: dz[t] = sum_{k=0..K-1} dz_sorted[inv_order[t, k]]."""
    t = tl.program_id(0)
    if t >= M_tok:
        return
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    base_inv = inv_order_ptr + t * TOP_K
    for k in tl.static_range(TOP_K):
        slot = tl.load(base_inv + k)
        v = tl.load(dz_sorted_ptr + slot * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        acc += v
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
            _moe_permute_fwd_kernel[(M_exp,)](z, sorted_tok, out, M_exp, D=D, BLOCK_D=BLOCK_D, num_warps=4)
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
            _moe_permute_bwd_kernel[(M_tok,)](
                dz_sorted, inv_order, dz, M_tok, TOP_K=ctx.top_k, D=D, BLOCK_D=BLOCK_D, num_warps=4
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
):
    """Zero-atomic weighted scatter-add: y[t] = sum_{k=0..K-1} out_sorted[inv_order[t, k]] * weights[t, k]."""
    t = tl.program_id(0)
    if t >= M_tok:
        return
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    base_inv = inv_order_ptr + t * TOP_K
    base_w = weights_ptr + t * TOP_K
    for k in tl.static_range(TOP_K):
        slot = tl.load(base_inv + k)
        wk = tl.load(base_w + k).to(tl.float32)
        v = tl.load(out_sorted_ptr + slot * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        acc += v * wk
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
):
    """Zero-atomic backward: dout_sorted[slot] = dy[t] * w[t,k], dweights[t,k] = dot(dy[t], out_sorted[slot])."""
    t = tl.program_id(0)
    if t >= M_tok:
        return
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    dy = tl.load(dy_ptr + t * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    base_inv = inv_order_ptr + t * TOP_K
    base_w = weights_ptr + t * TOP_K
    base_dw = dweights_ptr + t * TOP_K
    for k in tl.static_range(TOP_K):
        slot = tl.load(base_inv + k)
        wk = tl.load(base_w + k).to(tl.float32)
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
            _moe_weighted_unpermute_fwd_kernel[(M_tok,)](
                out_sorted, weights, inv_order, y, M_tok, TOP_K=top_k, D=D, BLOCK_D=BLOCK_D, num_warps=4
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
            _moe_weighted_unpermute_bwd_kernel[(M_tok,)](
                dy, out_sorted, weights, inv_order, dout_sorted, dweights,
                M_tok, TOP_K=top_k, D=D, BLOCK_D=BLOCK_D, num_warps=4
            )
        return dout_sorted, dweights, None


def triton_moe_weighted_unpermute(out_sorted: torch.Tensor, weights: torch.Tensor, inv_order: torch.Tensor) -> torch.Tensor:
    """Zero-atomic weighted MoE unpermute + reduction with fused backward."""
    return _TritonMoEWeightedUnpermuteFn.apply(out_sorted, weights, inv_order)
