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
    """AdamW with Cautious Weight Decay (arXiv:2510.12402v2, Algorithm 6)."""

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.98),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        foreach: bool | None = None,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameters: {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, foreach=foreach)
        super().__init__(params, defaults)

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

                # m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
                torch._foreach_lerp_(exp_avgs, grads, 1.0 - beta1)
                # v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
                torch._foreach_mul_(exp_avg_sqs, beta2)
                torch._foreach_addcmul_(exp_avg_sqs, grads, grads, 1.0 - beta2)

                # u_t = m_hat / (sqrt(v_hat) + eps)
                denom = torch._foreach_sqrt(exp_avg_sqs)
                torch._foreach_div_(denom, bc2_sqrt)
                torch._foreach_add_(denom, eps)
                updates = torch._foreach_div(exp_avgs, denom)
                torch._foreach_div_(updates, bc1)

                # CWD: u_t += wd * I(m_t * x_t >= 0) * x_t
                if wd != 0.0:
                    prods = torch._foreach_mul(exp_avgs, params_with_grad)
                    masks = [(pr >= 0).to(p.dtype) for pr, p in zip(prods, params_with_grad)]
                    torch._foreach_addcmul_(updates, masks, params_with_grad, value=wd)

                # x_{t+1} = x_t - lr * (u_t + wd * mask * x_t)
                torch._foreach_add_(params_with_grad, updates, alpha=-lr)
            else:
                for p, g, m, v, step in zip(params_with_grad, grads, exp_avgs, exp_avg_sqs, steps):
                    bc1 = 1.0 - beta1**step
                    bc2_sqrt = math.sqrt(1.0 - beta2**step)

                    m.lerp_(g, 1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    denom = v.sqrt().div_(bc2_sqrt).add_(eps)
                    u = m.div(denom).div_(bc1)
                    if wd != 0.0:
                        mask = (m * p >= 0).to(p.dtype)
                        u.addcmul_(mask, p, value=wd)
                    p.add_(u, alpha=-lr)

        return loss
