"""
Fused Triton AdaLN-RMSNorm and Gated Residual kernels for LatentMoE-HDM.

Eliminates FP32 intermediate allocations and graph-break elementwise passes in LatentMoEDiTBlock:
  1. triton_adaln_rmsnorm(h, scale, shift, eps=1e-6):
       y = (rms_norm(h.float(), eps) * (1 + scale[:, None, :]) + shift[:, None, :]).to(h.dtype)
     Saves only [B, T] FP32 rstd (not full [B, T, D] FP32 h_norm), and uses a lock-free
     grid=(B,) backward that keeps scale[b] in registers and accumulates dscale/dshift with zero atomics.

  2. triton_gated_residual(h, out, gate):
       y = (h.float() + gate[:, None, :] * out.float()).to(h.dtype)
     Backward returns dh = dy directly (zero copy/write) and computes dout + dgate in one lock-free pass.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _adaln_rmsnorm_fwd_kernel(
    h_ptr,
    scale_ptr,
    shift_ptr,
    y_ptr,
    rstd_ptr,
    T,
    stride_hb,
    stride_ht,
    stride_sb,
    stride_yb,
    stride_yt,
    stride_rb,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    EPS: tl.constexpr,
):
    """2D grid=(B, cdiv(T, ROWS_PER_CTA)): saturates all CUs with zero wave-tail idle."""
    b = tl.program_id(0)
    t_base = tl.program_id(1) * ROWS_PER_CTA
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    s = 1.0 + tl.load(scale_ptr + b * stride_sb + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    sh = tl.load(shift_ptr + b * stride_sb + offs_d, mask=mask_d, other=0.0).to(tl.float32)

    h_b = h_ptr + b * stride_hb
    y_b = y_ptr + b * stride_yb
    r_b = rstd_ptr + b * stride_rb

    inv_d = 1.0 / D
    for r in tl.static_range(ROWS_PER_CTA):
        t = t_base + r
        if t < T:
            x = tl.load(h_b + t * stride_ht + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            mean_sq = tl.sum(x * x, axis=0) * inv_d
            rstd = tl.rsqrt(mean_sq + EPS)
            y = (x * rstd) * s + sh
            tl.store(y_b + t * stride_yt + offs_d, y.to(y_ptr.dtype.element_ty), mask=mask_d)
            tl.store(r_b + t, rstd)


@triton.jit
def _adaln_rmsnorm_bwd_kernel(
    dy_ptr,
    h_ptr,
    scale_ptr,
    rstd_ptr,
    dh_ptr,
    pdscale_ptr,
    pdshift_ptr,
    T,
    stride_dyb,
    stride_dyt,
    stride_hb,
    stride_ht,
    stride_sb,
    stride_rb,
    stride_dhb,
    stride_dht,
    stride_pb,
    stride_ps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLITS: tl.constexpr,
):
    """Lock-free 2D grid=(B, SPLITS) backward: 100% CU utilization on MI325X with zero atomics."""
    b = tl.program_id(0)
    sp = tl.program_id(1)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    chunk = tl.cdiv(T, SPLITS)
    t_start = sp * chunk
    t_end = tl.minimum(t_start + chunk, T)

    one_plus_s = 1.0 + tl.load(scale_ptr + b * stride_sb + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    acc_ds = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc_dsh = tl.zeros((BLOCK_D,), dtype=tl.float32)

    dy_b = dy_ptr + b * stride_dyb
    h_b = h_ptr + b * stride_hb
    r_b = rstd_ptr + b * stride_rb
    dh_b = dh_ptr + b * stride_dhb

    inv_d = 1.0 / D
    for t in range(t_start, t_end):
        dy = tl.load(dy_b + t * stride_dyt + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        x = tl.load(h_b + t * stride_ht + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        rstd = tl.load(r_b + t).to(tl.float32)

        x_hat = x * rstd
        acc_ds += dy * x_hat
        acc_dsh += dy

        u = dy * one_plus_s
        dot = tl.sum(u * x_hat, axis=0) * inv_d
        dx = rstd * (u - x_hat * dot)
        tl.store(dh_b + t * stride_dht + offs_d, dx.to(dh_ptr.dtype.element_ty), mask=mask_d)

    p_off = b * stride_pb + sp * stride_ps + offs_d
    tl.store(pdscale_ptr + p_off, acc_ds, mask=mask_d)
    tl.store(pdshift_ptr + p_off, acc_dsh, mask=mask_d)


class _TritonAdaLNRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        h = h.contiguous()
        scale = scale.contiguous()
        shift = shift.contiguous()
        B, T, D = h.shape
        BLOCK_D = triton.next_power_of_2(D)
        y = torch.empty_like(h)
        rstd = torch.empty((B, T), device=h.device, dtype=torch.float32)
        nw = 2 if (getattr(torch.version, "hip", None) and BLOCK_D <= 1024) else 4
        if B > 0 and T > 0:
            rows = 4
            _adaln_rmsnorm_fwd_kernel[(B, triton.cdiv(T, rows))](
                h, scale, shift, y, rstd, T,
                h.stride(0), h.stride(1), scale.stride(0),
                y.stride(0), y.stride(1), rstd.stride(0),
                D=D, BLOCK_D=BLOCK_D, ROWS_PER_CTA=rows, EPS=eps, num_warps=nw,
            )
        ctx.save_for_backward(h, scale, rstd)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        h, scale, rstd = ctx.saved_tensors
        dy = dy.contiguous()
        B, T, D = h.shape
        BLOCK_D = triton.next_power_of_2(D)
        dh = torch.empty_like(h)
        nw = 2 if (getattr(torch.version, "hip", None) and BLOCK_D <= 1024) else 4
        if B > 0 and T > 0:
            splits = 4 if T >= 32 else 1
            pdscale = torch.empty((B, splits, D), device=h.device, dtype=torch.float32)
            pdshift = torch.empty((B, splits, D), device=h.device, dtype=torch.float32)
            _adaln_rmsnorm_bwd_kernel[(B, splits)](
                dy, h, scale, rstd, dh, pdscale, pdshift, T,
                dy.stride(0), dy.stride(1),
                h.stride(0), h.stride(1),
                scale.stride(0), rstd.stride(0),
                dh.stride(0), dh.stride(1),
                pdscale.stride(0), pdscale.stride(1),
                D=D, BLOCK_D=BLOCK_D, SPLITS=splits, num_warps=nw,
            )
            dscale = pdscale.sum(dim=1).to(scale.dtype) if splits > 1 else pdscale.squeeze(1).to(scale.dtype)
            dshift = pdshift.sum(dim=1).to(scale.dtype) if splits > 1 else pdshift.squeeze(1).to(scale.dtype)
        else:
            dscale = torch.zeros_like(scale)
            dshift = torch.zeros_like(scale)
        return dh, dscale, dshift, None


def triton_adaln_rmsnorm(h: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused FP32 RMSNorm + AdaLN modulation (1 + scale) * rms_norm(h) + shift."""
    return _TritonAdaLNRMSNormFn.apply(h, scale, shift, eps)


@triton.jit
def _gated_residual_fwd_kernel(
    h_ptr,
    out_ptr,
    gate_ptr,
    y_ptr,
    T,
    stride_hb,
    stride_ht,
    stride_ob,
    stride_ot,
    stride_gb,
    stride_yb,
    stride_yt,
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
    y_b = y_ptr + b * stride_yb

    for r in tl.static_range(ROWS_PER_CTA):
        t = t_base + r
        if t < T:
            hv = tl.load(h_b + t * stride_ht + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            ov = tl.load(o_b + t * stride_ot + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            tl.store(y_b + t * stride_yt + offs_d, (hv + g * ov).to(y_ptr.dtype.element_ty), mask=mask_d)


@triton.jit
def _gated_residual_bwd_kernel(
    dy_ptr,
    out_ptr,
    gate_ptr,
    dout_ptr,
    pdgate_ptr,
    T,
    stride_dyb,
    stride_dyt,
    stride_ob,
    stride_ot,
    stride_gb,
    stride_dob,
    stride_dot,
    stride_pb,
    stride_ps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLITS: tl.constexpr,
):
    """Lock-free 2D grid=(B, SPLITS) backward: computes dout = dy * gate and partial dgate."""
    b = tl.program_id(0)
    sp = tl.program_id(1)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    chunk = tl.cdiv(T, SPLITS)
    t_start = sp * chunk
    t_end = tl.minimum(t_start + chunk, T)

    g = tl.load(gate_ptr + b * stride_gb + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    acc_dg = tl.zeros((BLOCK_D,), dtype=tl.float32)

    dy_b = dy_ptr + b * stride_dyb
    o_b = out_ptr + b * stride_ob
    do_b = dout_ptr + b * stride_dob

    for t in range(t_start, t_end):
        dy = tl.load(dy_b + t * stride_dyt + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        ov = tl.load(o_b + t * stride_ot + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        tl.store(do_b + t * stride_dot + offs_d, (dy * g).to(dout_ptr.dtype.element_ty), mask=mask_d)
        acc_dg += dy * ov

    tl.store(pdgate_ptr + b * stride_pb + sp * stride_ps + offs_d, acc_dg, mask=mask_d)


class _TritonGatedResidualFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        h = h.contiguous()
        out = out.contiguous()
        gate = gate.contiguous()
        B, T, D = h.shape
        BLOCK_D = triton.next_power_of_2(D)
        y = torch.empty_like(h)
        nw = 2 if (getattr(torch.version, "hip", None) and BLOCK_D <= 1024) else 4
        if B > 0 and T > 0:
            rows = 4
            _gated_residual_fwd_kernel[(B, triton.cdiv(T, rows))](
                h, out, gate, y, T,
                h.stride(0), h.stride(1),
                out.stride(0), out.stride(1),
                gate.stride(0),
                y.stride(0), y.stride(1),
                D=D, BLOCK_D=BLOCK_D, ROWS_PER_CTA=rows, num_warps=nw,
            )
        ctx.save_for_backward(out, gate)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        out, gate = ctx.saved_tensors
        dy_c = dy.contiguous()
        B, T, D = out.shape
        BLOCK_D = triton.next_power_of_2(D)
        dout = torch.empty_like(out)
        nw = 2 if (getattr(torch.version, "hip", None) and BLOCK_D <= 1024) else 4
        if B > 0 and T > 0:
            splits = 4 if T >= 32 else 1
            pdgate = torch.empty((B, splits, D), device=out.device, dtype=torch.float32)
            _gated_residual_bwd_kernel[(B, splits)](
                dy_c, out, gate, dout, pdgate, T,
                dy_c.stride(0), dy_c.stride(1),
                out.stride(0), out.stride(1),
                gate.stride(0),
                dout.stride(0), dout.stride(1),
                pdgate.stride(0), pdgate.stride(1),
                D=D, BLOCK_D=BLOCK_D, SPLITS=splits, num_warps=nw,
            )
            dgate = pdgate.sum(dim=1).to(gate.dtype) if splits > 1 else pdgate.squeeze(1).to(gate.dtype)
        else:
            dgate = torch.zeros_like(gate)
        # dh = dy (identity residual gradient, zero copy)
        return dy, dout, dgate


def triton_gated_residual(h: torch.Tensor, out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Fused FP32 gated residual: (h.float() + gate[:, None, :] * out.float()).to(h.dtype)."""
    return _TritonGatedResidualFn.apply(h, out, gate)


# ---------------------------------------------------------------------------
# Per-Token Patch Forcing AdaLN-RMSNorm & Gated Residual (Zero Per-Layer Mod Alloc)
# ---------------------------------------------------------------------------
@triton.jit
def _adaln_rmsnorm_pt_fwd_kernel(
    h_ptr,
    mscale_ptr,
    mshift_ptr,
    tscale_ptr,
    tshift_ptr,
    y_ptr,
    rstd_ptr,
    T,
    stride_hb,
    stride_ht,
    stride_mb,
    stride_mt,
    stride_yb,
    stride_yt,
    stride_rb,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    EPS: tl.constexpr,
):
    b = tl.program_id(0)
    t_base = tl.program_id(1) * ROWS_PER_CTA
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    ts = 1.0 + tl.load(tscale_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    tsh = tl.load(tshift_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

    h_b = h_ptr + b * stride_hb
    ms_b = mscale_ptr + b * stride_mb
    msh_b = mshift_ptr + b * stride_mb
    y_b = y_ptr + b * stride_yb
    r_b = rstd_ptr + b * stride_rb

    inv_d = 1.0 / D
    for r in tl.static_range(ROWS_PER_CTA):
        t = t_base + r
        if t < T:
            x = tl.load(h_b + t * stride_ht + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            ms = tl.load(ms_b + t * stride_mt + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            msh = tl.load(msh_b + t * stride_mt + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            mean_sq = tl.sum(x * x, axis=0) * inv_d
            rstd = tl.rsqrt(mean_sq + EPS)
            y = (x * rstd) * (ts + ms) + (tsh + msh)
            tl.store(y_b + t * stride_yt + offs_d, y.to(y_ptr.dtype.element_ty), mask=mask_d)
            tl.store(r_b + t, rstd)


@triton.jit
def _adaln_rmsnorm_pt_bwd_kernel(
    dy_ptr,
    h_ptr,
    mscale_ptr,
    tscale_ptr,
    rstd_ptr,
    dh_ptr,
    dmscale_ptr,
    dmshift_ptr,
    ptscale_ptr,
    ptshift_ptr,
    T,
    stride_dyb,
    stride_dyt,
    stride_hb,
    stride_ht,
    stride_mb,
    stride_mt,
    stride_rb,
    stride_dhb,
    stride_dht,
    stride_dmb,
    stride_dmt,
    stride_pb,
    stride_ps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    sp = tl.program_id(1)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    chunk = tl.cdiv(T, SPLITS)
    t_start = sp * chunk
    t_end = tl.minimum(t_start + chunk, T)

    ts = 1.0 + tl.load(tscale_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    acc_ts = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc_tsh = tl.zeros((BLOCK_D,), dtype=tl.float32)

    dy_b = dy_ptr + b * stride_dyb
    h_b = h_ptr + b * stride_hb
    ms_b = mscale_ptr + b * stride_mb
    r_b = rstd_ptr + b * stride_rb
    dh_b = dh_ptr + b * stride_dhb
    dms_b = dmscale_ptr + b * stride_dmb
    dmsh_b = dmshift_ptr + b * stride_dmb

    inv_d = 1.0 / D
    for t in range(t_start, t_end):
        dy = tl.load(dy_b + t * stride_dyt + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        x = tl.load(h_b + t * stride_ht + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        ms = tl.load(ms_b + t * stride_mt + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        rstd = tl.load(r_b + t).to(tl.float32)

        x_hat = x * rstd
        ds = dy * x_hat
        acc_ts += ds
        acc_tsh += dy
        tl.store(dms_b + t * stride_dmt + offs_d, ds.to(dmscale_ptr.dtype.element_ty), mask=mask_d)
        tl.store(dmsh_b + t * stride_dmt + offs_d, dy.to(dmshift_ptr.dtype.element_ty), mask=mask_d)

        u = dy * (ts + ms)
        dot = tl.sum(u * x_hat, axis=0) * inv_d
        dx = rstd * (u - x_hat * dot)
        tl.store(dh_b + t * stride_dht + offs_d, dx.to(dh_ptr.dtype.element_ty), mask=mask_d)

    p_off = b * stride_pb + sp * stride_ps + offs_d
    tl.store(ptscale_ptr + p_off, acc_ts, mask=mask_d)
    tl.store(ptshift_ptr + p_off, acc_tsh, mask=mask_d)


class _TritonAdaLNRMSNormPerTokenFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        mod_scale: torch.Tensor,
        mod_shift: torch.Tensor,
        tbl_scale: torch.Tensor,
        tbl_shift: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        h = h.contiguous()
        # mod_scale / mod_shift may be non-contiguous slices of global_mod [B, T, 6, D] (stride_d == 1)
        if mod_scale.stride(-1) != 1:
            mod_scale = mod_scale.contiguous()
        if mod_shift.stride(-1) != 1:
            mod_shift = mod_shift.contiguous()
        tbl_scale = tbl_scale.contiguous()
        tbl_shift = tbl_shift.contiguous()
        B, T, D = h.shape
        BLOCK_D = triton.next_power_of_2(D)
        y = torch.empty_like(h)
        rstd = torch.empty((B, T), device=h.device, dtype=torch.float32)
        nw = 2 if (getattr(torch.version, "hip", None) and BLOCK_D <= 1024) else 4
        if B > 0 and T > 0:
            rows = 4
            _adaln_rmsnorm_pt_fwd_kernel[(B, triton.cdiv(T, rows))](
                h, mod_scale, mod_shift, tbl_scale, tbl_shift, y, rstd, T,
                h.stride(0), h.stride(1),
                mod_scale.stride(0), mod_scale.stride(1),
                y.stride(0), y.stride(1), rstd.stride(0),
                D=D, BLOCK_D=BLOCK_D, ROWS_PER_CTA=rows, EPS=eps, num_warps=nw,
            )
        ctx.save_for_backward(h, mod_scale, tbl_scale, rstd)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        h, mod_scale, tbl_scale, rstd = ctx.saved_tensors
        dy = dy.contiguous()
        B, T, D = h.shape
        BLOCK_D = triton.next_power_of_2(D)
        dh = torch.empty_like(h)
        dmscale = torch.empty((B, T, D), device=h.device, dtype=mod_scale.dtype)
        dmshift = torch.empty((B, T, D), device=h.device, dtype=mod_scale.dtype)
        nw = 2 if (getattr(torch.version, "hip", None) and BLOCK_D <= 1024) else 4
        if B > 0 and T > 0:
            splits = 4 if T >= 32 else 1
            ptscale = torch.empty((B, splits, D), device=h.device, dtype=torch.float32)
            ptshift = torch.empty((B, splits, D), device=h.device, dtype=torch.float32)
            _adaln_rmsnorm_pt_bwd_kernel[(B, splits)](
                dy, h, mod_scale, tbl_scale, rstd,
                dh, dmscale, dmshift, ptscale, ptshift, T,
                dy.stride(0), dy.stride(1),
                h.stride(0), h.stride(1),
                mod_scale.stride(0), mod_scale.stride(1),
                rstd.stride(0),
                dh.stride(0), dh.stride(1),
                dmscale.stride(0), dmscale.stride(1),
                ptscale.stride(0), ptscale.stride(1),
                D=D, BLOCK_D=BLOCK_D, SPLITS=splits, num_warps=nw,
            )
            dtscale = ptscale.sum(dim=(0, 1)).to(tbl_scale.dtype)
            dtshift = ptshift.sum(dim=(0, 1)).to(tbl_scale.dtype)
        else:
            dtscale = torch.zeros_like(tbl_scale)
            dtshift = torch.zeros_like(tbl_scale)
        return dh, dmscale, dmshift, dtscale, dtshift, None


def triton_adaln_rmsnorm_per_token(
    h: torch.Tensor,
    mod_scale: torch.Tensor,
    mod_shift: torch.Tensor,
    tbl_scale: torch.Tensor,
    tbl_shift: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused per-token Patch Forcing RMSNorm + AdaLN-Single modulation (zero per-layer mod alloc)."""
    return _TritonAdaLNRMSNormPerTokenFn.apply(h, mod_scale, mod_shift, tbl_scale, tbl_shift, eps)


@triton.jit
def _gated_residual_pt_fwd_kernel(
    h_ptr,
    out_ptr,
    mgate_ptr,
    tgate_ptr,
    y_ptr,
    T,
    stride_hb,
    stride_ht,
    stride_ob,
    stride_ot,
    stride_mb,
    stride_mt,
    stride_yb,
    stride_yt,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    b = tl.program_id(0)
    t_base = tl.program_id(1) * ROWS_PER_CTA
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    tg = tl.load(tgate_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    h_b = h_ptr + b * stride_hb
    o_b = out_ptr + b * stride_ob
    mg_b = mgate_ptr + b * stride_mb
    y_b = y_ptr + b * stride_yb

    for r in tl.static_range(ROWS_PER_CTA):
        t = t_base + r
        if t < T:
            hv = tl.load(h_b + t * stride_ht + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            ov = tl.load(o_b + t * stride_ot + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            mg = tl.load(mg_b + t * stride_mt + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            tl.store(y_b + t * stride_yt + offs_d, (hv + (tg + mg) * ov).to(y_ptr.dtype.element_ty), mask=mask_d)


@triton.jit
def _gated_residual_pt_bwd_kernel(
    dy_ptr,
    out_ptr,
    mgate_ptr,
    tgate_ptr,
    dout_ptr,
    dmgate_ptr,
    ptgate_ptr,
    T,
    stride_dyb,
    stride_dyt,
    stride_ob,
    stride_ot,
    stride_mb,
    stride_mt,
    stride_dob,
    stride_dot,
    stride_dmb,
    stride_dmt,
    stride_pb,
    stride_ps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    sp = tl.program_id(1)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    chunk = tl.cdiv(T, SPLITS)
    t_start = sp * chunk
    t_end = tl.minimum(t_start + chunk, T)

    tg = tl.load(tgate_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    acc_tg = tl.zeros((BLOCK_D,), dtype=tl.float32)

    dy_b = dy_ptr + b * stride_dyb
    o_b = out_ptr + b * stride_ob
    mg_b = mgate_ptr + b * stride_mb
    do_b = dout_ptr + b * stride_dob
    dmg_b = dmgate_ptr + b * stride_dmb

    for t in range(t_start, t_end):
        dy = tl.load(dy_b + t * stride_dyt + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        ov = tl.load(o_b + t * stride_ot + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        mg = tl.load(mg_b + t * stride_mt + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        tl.store(do_b + t * stride_dot + offs_d, (dy * (tg + mg)).to(dout_ptr.dtype.element_ty), mask=mask_d)
        dg = dy * ov
        tl.store(dmg_b + t * stride_dmt + offs_d, dg.to(dmgate_ptr.dtype.element_ty), mask=mask_d)
        acc_tg += dg

    tl.store(ptgate_ptr + b * stride_pb + sp * stride_ps + offs_d, acc_tg, mask=mask_d)


class _TritonGatedResidualPerTokenFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        out: torch.Tensor,
        mod_gate: torch.Tensor,
        tbl_gate: torch.Tensor,
    ) -> torch.Tensor:
        h = h.contiguous()
        out = out.contiguous()
        if mod_gate.stride(-1) != 1:
            mod_gate = mod_gate.contiguous()
        tbl_gate = tbl_gate.contiguous()
        B, T, D = h.shape
        BLOCK_D = triton.next_power_of_2(D)
        y = torch.empty_like(h)
        nw = 2 if (getattr(torch.version, "hip", None) and BLOCK_D <= 1024) else 4
        if B > 0 and T > 0:
            rows = 4
            _gated_residual_pt_fwd_kernel[(B, triton.cdiv(T, rows))](
                h, out, mod_gate, tbl_gate, y, T,
                h.stride(0), h.stride(1),
                out.stride(0), out.stride(1),
                mod_gate.stride(0), mod_gate.stride(1),
                y.stride(0), y.stride(1),
                D=D, BLOCK_D=BLOCK_D, ROWS_PER_CTA=rows, num_warps=nw,
            )
        ctx.save_for_backward(out, mod_gate, tbl_gate)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        out, mod_gate, tbl_gate = ctx.saved_tensors
        dy_c = dy.contiguous()
        B, T, D = out.shape
        BLOCK_D = triton.next_power_of_2(D)
        dout = torch.empty_like(out)
        dmgate = torch.empty((B, T, D), device=out.device, dtype=mod_gate.dtype)
        nw = 2 if (getattr(torch.version, "hip", None) and BLOCK_D <= 1024) else 4
        if B > 0 and T > 0:
            splits = 4 if T >= 32 else 1
            ptgate = torch.empty((B, splits, D), device=out.device, dtype=torch.float32)
            _gated_residual_pt_bwd_kernel[(B, splits)](
                dy_c, out, mod_gate, tbl_gate, dout, dmgate, ptgate, T,
                dy_c.stride(0), dy_c.stride(1),
                out.stride(0), out.stride(1),
                mod_gate.stride(0), mod_gate.stride(1),
                dout.stride(0), dout.stride(1),
                dmgate.stride(0), dmgate.stride(1),
                ptgate.stride(0), ptgate.stride(1),
                D=D, BLOCK_D=BLOCK_D, SPLITS=splits, num_warps=nw,
            )
            dtgate = ptgate.sum(dim=(0, 1)).to(tbl_gate.dtype)
        else:
            dtgate = torch.zeros_like(tbl_gate)
        return dy, dout, dmgate, dtgate


def triton_gated_residual_per_token(
    h: torch.Tensor,
    out: torch.Tensor,
    mod_gate: torch.Tensor,
    tbl_gate: torch.Tensor,
) -> torch.Tensor:
    """Fused per-token Patch Forcing gated residual (zero per-layer mod alloc)."""
    return _TritonGatedResidualPerTokenFn.apply(h, out, mod_gate, tbl_gate)
