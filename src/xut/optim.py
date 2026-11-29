"""
Cautious Weight Decay (CWD) Optimizer — arXiv:2510.12402v2 (Chen et al., Feb 2026).

Algorithm 6 (Adam with Cautious Weight Decay):
    m_t     = beta1 * m_{t-1} + (1 - beta1) * g_t
    v_t     = beta2 * v_{t-1} + (1 - beta2) * g_t^2
    m_hat   = m_t / (1 - beta1^t)
    v_hat   = v_t / (1 - beta2^t)
    u_t     = m_hat / (sqrt(v_hat) + eps)
    x_{t+1} = x_t - lr * (u_t + wd * I(m_t * x_t >= 0) * x_t)

Applies decoupled weight decay ONLY on coordinates whose parameter sign aligns with
the Adam momentum/update direction (m_t * x_t >= 0). Vectorized with PyTorch
`_foreach_*` ops on CUDA for near-fused throughput and full GradScaler compatibility.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import Optimizer


class CautiousAdamW(Optimizer):
    """
    AdamW with Cautious Weight Decay (arXiv:2510.12402v2, Algorithm 6).

    Uses memory-bounded chunked `_foreach_*` + in-place `_foreach_addcdiv_` (plus row-slicing
    for huge embedding tables > `chunk_elems`) to eliminate multi-GB temporary buffer spikes
    while preserving full CUDA vectorization speed.
    """

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.98),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        foreach: bool | None = None,
        chunk_elems: int = 32_000_000,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameters: {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            foreach=foreach,
            chunk_elems=chunk_elems,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _step_tensor_slice(
        p: torch.Tensor,
        g: torch.Tensor,
        m: torch.Tensor,
        v: torch.Tensor,
        bc1: float,
        bc2_sqrt: float,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        wd: float,
    ) -> None:
        m.lerp_(g, 1.0 - beta1)
        v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        if wd != 0.0:
            # Apply CWD FIRST using pre-update p: p <- p - lr * wd * I(m * p >= 0) * p
            mask = (m * p >= 0).to(p.dtype)
            p.addcmul_(mask, p, value=-lr * wd)
            del mask
        denom = v.sqrt().div_(bc2_sqrt).add_(eps)
        p.addcdiv_(m, denom, value=-lr / bc1)
        del denom

    @classmethod
    def _step_single(
        cls,
        p: torch.Tensor,
        g: torch.Tensor,
        m: torch.Tensor,
        v: torch.Tensor,
        step: int,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        wd: float,
        chunk_elems: int,
    ) -> None:
        bc1 = 1.0 - beta1**step
        bc2_sqrt = math.sqrt(1.0 - beta2**step)
        if chunk_elems > 0 and p.numel() > chunk_elems and p.ndim >= 1:
            row_elems = max(1, p.numel() // max(1, p.size(0)))
            rows_per_chunk = max(1, chunk_elems // row_elems)
            for s in range(0, p.size(0), rows_per_chunk):
                e = min(p.size(0), s + rows_per_chunk)
                cls._step_tensor_slice(
                    p[s:e], g[s:e], m[s:e], v[s:e], bc1, bc2_sqrt, lr, beta1, beta2, eps, wd
                )
        else:
            cls._step_tensor_slice(p, g, m, v, bc1, bc2_sqrt, lr, beta1, beta2, eps, wd)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            beta1, beta2 = group["betas"]
            eps: float = group["eps"]
            wd: float = group["weight_decay"]
            use_foreach = group["foreach"]
            chunk_elems: int = group.get("chunk_elems", 32_000_000)

            params_with_grad: list[torch.Tensor] = []
            grads: list[torch.Tensor] = []
            exp_avgs: list[torch.Tensor] = []
            exp_avg_sqs: list[torch.Tensor] = []
            steps: list[int] = []

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("CautiousAdamW does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                state["step"] += 1
                params_with_grad.append(p)
                grads.append(p.grad)
                exp_avgs.append(state["exp_avg"])
                exp_avg_sqs.append(state["exp_avg_sq"])
                steps.append(state["step"])

            if not params_with_grad:
                continue

            # Fast vectorized path when all params in the group share device/dtype/step
            can_foreach = (
                (use_foreach is not False)
                and len(params_with_grad) > 1
                and all(s == steps[0] for s in steps)
                and all(p.device == params_with_grad[0].device and p.dtype == params_with_grad[0].dtype for p in params_with_grad)
            )

            if can_foreach:
                step = steps[0]
                bc1 = 1.0 - beta1**step
                bc2_sqrt = math.sqrt(1.0 - beta2**step)

                # Separate huge tensors (e.g. 335M PLE table -> row-sliced) and pack normal tensors
                # into <= chunk_elems (~128 MB) foreach batches so peak temp VRAM stays tiny.
                ps_c: list[torch.Tensor] = []
                gs_c: list[torch.Tensor] = []
                ms_c: list[torch.Tensor] = []
                vs_c: list[torch.Tensor] = []
                c_elems = 0

                def _flush_foreach():
                    nonlocal c_elems
                    if not ps_c:
                        return
                    if len(ps_c) == 1:
                        self._step_single(
                            ps_c[0], gs_c[0], ms_c[0], vs_c[0], step, lr, beta1, beta2, eps, wd, chunk_elems
                        )
                    else:
                        torch._foreach_lerp_(ms_c, gs_c, 1.0 - beta1)
                        torch._foreach_mul_(vs_c, beta2)
                        torch._foreach_addcmul_(vs_c, gs_c, gs_c, 1.0 - beta2)
                        if wd != 0.0:
                            prods = torch._foreach_mul(ms_c, ps_c)
                            masks = [(pr >= 0).to(p.dtype) for pr, p in zip(prods, ps_c)]
                            del prods
                            torch._foreach_addcmul_(ps_c, masks, ps_c, value=-lr * wd)
                            del masks
                        denom = torch._foreach_sqrt(vs_c)
                        torch._foreach_div_(denom, bc2_sqrt)
                        torch._foreach_add_(denom, eps)
                        torch._foreach_addcdiv_(ps_c, ms_c, denom, value=-lr / bc1)
                        del denom
                    ps_c.clear()
                    gs_c.clear()
                    ms_c.clear()
                    vs_c.clear()
                    c_elems = 0

                for p, g, m, v in zip(params_with_grad, grads, exp_avgs, exp_avg_sqs):
                    nel = p.numel()
                    if chunk_elems > 0 and nel > chunk_elems:
                        self._step_single(p, g, m, v, step, lr, beta1, beta2, eps, wd, chunk_elems)
                        continue
                    if chunk_elems > 0 and ps_c and (c_elems + nel > chunk_elems):
                        _flush_foreach()
                    ps_c.append(p)
                    gs_c.append(g)
                    ms_c.append(m)
                    vs_c.append(v)
                    c_elems += nel
                _flush_foreach()
            else:
                for p, g, m, v, step in zip(params_with_grad, grads, exp_avgs, exp_avg_sqs, steps):
                    self._step_single(p, g, m, v, step, lr, beta1, beta2, eps, wd, chunk_elems)

        return loss
