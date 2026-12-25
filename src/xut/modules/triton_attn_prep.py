"""
Fused Triton QKV-unpack + per-head QK-RMSNorm + 2D AxialRoPE + BHSD-transpose kernel
for JointAttention on AMD MI325X (CDNA3) / NVIDIA GPUs.

Eliminates ~8 separate HBM passes per attention block (q_norm, k_norm, exp/cos/sin,
unflatten, stack, cat, transpose, contiguous) by doing all of them in registers in 1 pass.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _qkv_qknorm_rope_fwd_kernel(
    qkv_ptr,
    qw_ptr,
    kw_ptr,
    pos_ptr,
    exp_freqs_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    q_rstd_ptr,
    k_rstd_ptr,
    B,
    T,
    T_vis,
    t_txt,
    H: tl.constexpr,
    T_TILE: tl.constexpr,
    EPS: tl.constexpr,
):
    pid_bt = tl.program_id(0)
    h = tl.program_id(1)
    n_tiles = tl.cdiv(T, T_TILE)
    b = pid_bt // n_tiles
    t_start = (pid_bt - b * n_tiles) * T_TILE

    offs_p = tl.arange(0, 32)
    offs_e = offs_p * 2
    offs_o = offs_e + 1
    offs_64 = tl.arange(0, 64)

    qw0 = tl.load(qw_ptr + offs_e).to(tl.float32)
    qw1 = tl.load(qw_ptr + offs_o).to(tl.float32)
    kw0 = tl.load(kw_ptr + offs_e).to(tl.float32)
    kw1 = tl.load(kw_ptr + offs_o).to(tl.float32)
    ef = tl.load(exp_freqs_ptr + h * 32 + offs_p).to(tl.float32)
    is_axis0 = (offs_p & 1) == 0

    # Strides for contiguous qkv [B, T, 3, H, 64]
    s_qkv_t = 3 * H * 64
    s_qkv_b = T * s_qkv_t
    s_qkv_3 = H * 64
    base_qkv_bh = b * s_qkv_b + h * 64

    # Strides for contiguous q/k/v_out [B, H, T, 64]
    base_out_bh = (b * H + h) * T * 64
    base_rstd_b = b * T * H + h

    for dt in range(T_TILE):
        t = t_start + dt
        if t < T:
            q_base = base_qkv_bh + t * s_qkv_t
            k_base = q_base + s_qkv_3
            v_base = k_base + s_qkv_3

            q0 = tl.load(qkv_ptr + q_base + offs_e).to(tl.float32)
            q1 = tl.load(qkv_ptr + q_base + offs_o).to(tl.float32)
            k0 = tl.load(qkv_ptr + k_base + offs_e).to(tl.float32)
            k1 = tl.load(qkv_ptr + k_base + offs_o).to(tl.float32)
            v64 = tl.load(qkv_ptr + v_base + offs_64)

            q_rstd = tl.rsqrt((tl.sum(q0 * q0) + tl.sum(q1 * q1)) * (1.0 / 64.0) + EPS)
            k_rstd = tl.rsqrt((tl.sum(k0 * k0) + tl.sum(k1 * k1)) * (1.0 / 64.0) + EPS)

            q0_n = q0 * q_rstd * qw0
            q1_n = q1 * q_rstd * qw1
            k0_n = k0 * k_rstd * kw0
            k1_n = k1 * k_rstd * kw1

            if t >= t_txt:
                tv = t - t_txt
                pos_off = (b * T_vis + tv) * 2
                py = tl.load(pos_ptr + pos_off).to(tl.float32)
                px = tl.load(pos_ptr + pos_off + 1).to(tl.float32)
                ang = tl.where(is_axis0, py, px) * ef
                c = tl.cos(ang)
                s = tl.sin(ang)
                qo0 = q0_n * c - q1_n * s
                qo1 = q1_n * c + q0_n * s
                ko0 = k0_n * c - k1_n * s
                ko1 = k1_n * c + k0_n * s
            else:
                qo0, qo1 = q0_n, q1_n
                ko0, ko1 = k0_n, k1_n

            out_off = base_out_bh + t * 64
            tl.store(q_out_ptr + out_off + offs_e, qo0.to(q_out_ptr.dtype.element_ty))
            tl.store(q_out_ptr + out_off + offs_o, qo1.to(q_out_ptr.dtype.element_ty))
            tl.store(k_out_ptr + out_off + offs_e, ko0.to(k_out_ptr.dtype.element_ty))
            tl.store(k_out_ptr + out_off + offs_o, ko1.to(k_out_ptr.dtype.element_ty))
            tl.store(v_out_ptr + out_off + offs_64, v64)

            r_off = base_rstd_b + t * H
            tl.store(q_rstd_ptr + r_off, q_rstd)
            tl.store(k_rstd_ptr + r_off, k_rstd)


@triton.jit
def _qkv_qknorm_rope_bwd_kernel(
    dq_out_ptr,
    dk_out_ptr,
    dv_out_ptr,
    qkv_ptr,
    qw_ptr,
    kw_ptr,
    q_rstd_ptr,
    k_rstd_ptr,
    pos_ptr,
    exp_freqs_ptr,
    dqkv_ptr,
    partial_dqw_ptr,
    partial_dkw_ptr,
    partial_dfreqs_ptr,
    T,
    T_vis,
    t_txt,
    H: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)

    offs_p = tl.arange(0, 32)
    offs_e = offs_p * 2
    offs_o = offs_e + 1
    offs_64 = tl.arange(0, 64)

    qw0 = tl.load(qw_ptr + offs_e).to(tl.float32)
    qw1 = tl.load(qw_ptr + offs_o).to(tl.float32)
    kw0 = tl.load(kw_ptr + offs_e).to(tl.float32)
    kw1 = tl.load(kw_ptr + offs_o).to(tl.float32)
    ef = tl.load(exp_freqs_ptr + h * 32 + offs_p).to(tl.float32)
    is_axis0 = (offs_p & 1) == 0

    s_qkv_t = 3 * H * 64
    s_qkv_b = T * s_qkv_t
    s_qkv_3 = H * 64
    base_qkv_bh = b * s_qkv_b + h * 64
    base_out_bh = (b * H + h) * T * 64
    base_rstd_b = b * T * H + h

    acc_dqw0 = tl.zeros((32,), dtype=tl.float32)
    acc_dqw1 = tl.zeros((32,), dtype=tl.float32)
    acc_dkw0 = tl.zeros((32,), dtype=tl.float32)
    acc_dkw1 = tl.zeros((32,), dtype=tl.float32)
    acc_dfreq = tl.zeros((32,), dtype=tl.float32)

    for t in range(T):
        q_base = base_qkv_bh + t * s_qkv_t
        k_base = q_base + s_qkv_3
        v_base = k_base + s_qkv_3
        out_off = base_out_bh + t * 64
        r_off = base_rstd_b + t * H

        dqo0 = tl.load(dq_out_ptr + out_off + offs_e).to(tl.float32)
        dqo1 = tl.load(dq_out_ptr + out_off + offs_o).to(tl.float32)
        dko0 = tl.load(dk_out_ptr + out_off + offs_e).to(tl.float32)
        dko1 = tl.load(dk_out_ptr + out_off + offs_o).to(tl.float32)
        dv64 = tl.load(dv_out_ptr + out_off + offs_64)

        q0 = tl.load(qkv_ptr + q_base + offs_e).to(tl.float32)
        q1 = tl.load(qkv_ptr + q_base + offs_o).to(tl.float32)
        k0 = tl.load(qkv_ptr + k_base + offs_e).to(tl.float32)
        k1 = tl.load(qkv_ptr + k_base + offs_o).to(tl.float32)
        q_rstd = tl.load(q_rstd_ptr + r_off).to(tl.float32)
        k_rstd = tl.load(k_rstd_ptr + r_off).to(tl.float32)

        q0_hat = q0 * q_rstd
        q1_hat = q1 * q_rstd
        k0_hat = k0 * k_rstd
        k1_hat = k1 * k_rstd

        if t >= t_txt:
            tv = t - t_txt
            pos_off = (b * T_vis + tv) * 2
            py = tl.load(pos_ptr + pos_off).to(tl.float32)
            px = tl.load(pos_ptr + pos_off + 1).to(tl.float32)
            ang = tl.where(is_axis0, py, px) * ef
            c = tl.cos(ang)
            s = tl.sin(ang)

            dqn0 = dqo0 * c + dqo1 * s
            dqn1 = -dqo0 * s + dqo1 * c
            dkn0 = dko0 * c + dko1 * s
            dkn1 = -dko0 * s + dko1 * c

            q0_n = q0_hat * qw0
            q1_n = q1_hat * qw1
            k0_n = k0_hat * kw0
            k1_n = k1_hat * kw1
            d_ang_q = dqo0 * (-q0_n * s - q1_n * c) + dqo1 * (q0_n * c - q1_n * s)
            d_ang_k = dko0 * (-k0_n * s - k1_n * c) + dko1 * (k0_n * c - k1_n * s)
            acc_dfreq += (d_ang_q + d_ang_k) * ang
        else:
            dqn0, dqn1 = dqo0, dqo1
            dkn0, dkn1 = dko0, dko1

        acc_dqw0 += dqn0 * q0_hat
        acc_dqw1 += dqn1 * q1_hat
        acc_dkw0 += dkn0 * k0_hat
        acc_dkw1 += dkn1 * k1_hat

        gq0 = dqn0 * qw0
        gq1 = dqn1 * qw1
        dot_q = (tl.sum(gq0 * q0_hat) + tl.sum(gq1 * q1_hat)) * (1.0 / 64.0)
        dq0 = (gq0 - q0_hat * dot_q) * q_rstd
        dq1 = (gq1 - q1_hat * dot_q) * q_rstd

        gk0 = dkn0 * kw0
        gk1 = dkn1 * kw1
        dot_k = (tl.sum(gk0 * k0_hat) + tl.sum(gk1 * k1_hat)) * (1.0 / 64.0)
        dk0 = (gk0 - k0_hat * dot_k) * k_rstd
        dk1 = (gk1 - k1_hat * dot_k) * k_rstd

        tl.store(dqkv_ptr + q_base + offs_e, dq0.to(dqkv_ptr.dtype.element_ty))
        tl.store(dqkv_ptr + q_base + offs_o, dq1.to(dqkv_ptr.dtype.element_ty))
        tl.store(dqkv_ptr + k_base + offs_e, dk0.to(dqkv_ptr.dtype.element_ty))
        tl.store(dqkv_ptr + k_base + offs_o, dk1.to(dqkv_ptr.dtype.element_ty))
        tl.store(dqkv_ptr + v_base + offs_64, dv64)

    bh_off64 = (b * H + h) * 64
    tl.store(partial_dqw_ptr + bh_off64 + offs_e, acc_dqw0)
    tl.store(partial_dqw_ptr + bh_off64 + offs_o, acc_dqw1)
    tl.store(partial_dkw_ptr + bh_off64 + offs_e, acc_dkw0)
    tl.store(partial_dkw_ptr + bh_off64 + offs_o, acc_dkw1)
    tl.store(partial_dfreqs_ptr + (b * H + h) * 32 + offs_p, acc_dfreq)


class _TritonQKVQKNormRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv: torch.Tensor,
        q_w: torch.Tensor,
        k_w: torch.Tensor,
        pos_map: torch.Tensor,
        freqs: torch.Tensor,
        t_txt: int,
        eps: float = 1e-6,
    ):
        qkv_c = qkv.contiguous()
        pos_c = pos_map.contiguous()
        b, t_len, _, h, d = qkv_c.shape
        assert d == 64, f"Expected head_dim=64, got {d}"
        t_vis = pos_c.size(1)
        exp_freqs = freqs.float().exp().reshape(h, 32).contiguous()

        q_out = torch.empty((b, h, t_len, 64), device=qkv_c.device, dtype=qkv_c.dtype)
        k_out = torch.empty((b, h, t_len, 64), device=qkv_c.device, dtype=qkv_c.dtype)
        v_out = torch.empty((b, h, t_len, 64), device=qkv_c.device, dtype=qkv_c.dtype)
        q_rstd = torch.empty((b, t_len, h), device=qkv_c.device, dtype=torch.float32)
        k_rstd = torch.empty((b, t_len, h), device=qkv_c.device, dtype=torch.float32)

        t_tile = 32
        grid = (b * triton.cdiv(t_len, t_tile), h)
        _qkv_qknorm_rope_fwd_kernel[grid](
            qkv_c, q_w.contiguous(), k_w.contiguous(), pos_c, exp_freqs,
            q_out, k_out, v_out, q_rstd, k_rstd,
            b, t_len, t_vis, int(t_txt),
            H=h, T_TILE=t_tile, EPS=float(eps),
            num_warps=1,
        )
        ctx.save_for_backward(qkv_c, q_w, k_w, q_rstd, k_rstd, pos_c, exp_freqs)
        ctx.t_txt = int(t_txt)
        ctx.freqs_shape = freqs.shape
        ctx.freqs_dtype = freqs.dtype
        return q_out, k_out, v_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor, dv_out: torch.Tensor):
        qkv_c, q_w, k_w, q_rstd, k_rstd, pos_c, exp_freqs = ctx.saved_tensors
        b, t_len, _, h, _ = qkv_c.shape
        t_vis = pos_c.size(1)

        dqkv = torch.empty_like(qkv_c)
        partial_dqw = torch.empty((b, h, 64), device=qkv_c.device, dtype=torch.float32)
        partial_dkw = torch.empty((b, h, 64), device=qkv_c.device, dtype=torch.float32)
        partial_dfreqs = torch.empty((b, h, 32), device=qkv_c.device, dtype=torch.float32)

        _qkv_qknorm_rope_bwd_kernel[(b, h)](
            dq_out.contiguous(), dk_out.contiguous(), dv_out.contiguous(),
            qkv_c, q_w.contiguous(), k_w.contiguous(),
            q_rstd, k_rstd, pos_c, exp_freqs,
            dqkv, partial_dqw, partial_dkw, partial_dfreqs,
            t_len, t_vis, ctx.t_txt,
            H=h,
            num_warps=1,
        )
        dqw = partial_dqw.sum(dim=(0, 1))
        dkw = partial_dkw.sum(dim=(0, 1))
        dfreqs = partial_dfreqs.sum(dim=0)
        return (
            dqkv,
            dqw.to(q_w.dtype),
            dkw.to(k_w.dtype),
            None,
            dfreqs.view(ctx.freqs_shape).to(ctx.freqs_dtype),
            None,
            None,
        )


def triton_qkv_qknorm_rope(
    qkv: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    pos_map: torch.Tensor,
    freqs: torch.Tensor,
    t_txt: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _TritonQKVQKNormRoPEFn.apply(qkv, q_w, k_w, pos_map, freqs, t_txt, eps)
