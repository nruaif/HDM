#!/usr/bin/env python3
"""Benchmark R3GAN2-L + 4-block TextCLSEncoder on AMD MI325X (ROCm)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from xut.modules.r3gan2_text import (
    R3GAN2LConfig,
    R3GAN2LDiscriminator,
    R3GAN2LGenerator,
    count_params,
)


def check_vjp_parity(device: torch.device):
    cfg = R3GAN2LConfig(widths=(64, 64, 64), blocks_per_stage=(2, 2, 2), ch_per_group=16, text_dim=64, text_heads=4)
    D = R3GAN2LDiscriminator(cfg).to(device).eval()
    B = 2
    x = torch.randn(B, 32, 32, 32, device=device, dtype=torch.float32, requires_grad=True)
    ctx = torch.randn(B, 16, 3072, device=device, dtype=torch.float32)
    mask = torch.ones(B, 16, device=device, dtype=torch.bool)

    y = D.text_enc(ctx, mask)
    logits_ag = D(x, ctx, mask)
    (grad_ag,) = torch.autograd.grad(logits_ag.sum(), x, create_graph=True)
    gp_ag = grad_ag.square().sum(dim=(1, 2, 3))

    logits_vj, gp_vj = D.forward_with_explicit_vjp(x.detach(), y, return_gp=True)
    print(
        f"[parity] logits max_diff={(logits_ag - logits_vj).abs().max().item():.2e} | "
        f"gp max_diff={(gp_ag - gp_vj).abs().max().item():.2e} | "
        f"gp rel_diff={((gp_ag - gp_vj).abs() / (gp_ag.abs() + 1e-6)).max().item():.2e}",
        flush=True,
    )


def bench_mode(G, D, B: int, mode: str, device: torch.device, iters: int = 5, warmup: int = 2):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    gamma = 1.5
    real = torch.randn(B, 32, 32, 32, device=device, dtype=torch.bfloat16)
    z = torch.randn(B, 64, device=device, dtype=torch.float32)
    ctx = torch.randn(B, 128, 3072, device=device, dtype=torch.bfloat16)
    mask = torch.ones(B, 128, device=device, dtype=torch.bool)

    def run_step():
        G.zero_grad(set_to_none=True)
        D.zero_grad(set_to_none=True)
        # --- D step (RpGAN + R1 + R2) ---
        for p in G.parameters():
            p.requires_grad_(False)
        for p in D.parameters():
            p.requires_grad_(True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                fake_d = G(z, ctx, mask)
            if mode == "autograd":
                xr = real.detach().requires_grad_(True)
                xf = fake_d.detach().requires_grad_(True)
                lr = D(xr, ctx, mask)
                lf = D(xf, ctx, mask)
                (gr,) = torch.autograd.grad(lr.sum(), xr, create_graph=True)
                (gf,) = torch.autograd.grad(lf.sum(), xf, create_graph=True)
                r1 = gr.float().square().sum((1, 2, 3))
                r2 = gf.float().square().sum((1, 2, 3))
            else:
                y_d = D.text_enc(ctx, mask)
                lr, r1 = D.forward_with_explicit_vjp(real, y_d, return_gp=True)
                lf, r2 = D.forward_with_explicit_vjp(fake_d, y_d, return_gp=True)
            d_loss = (F.softplus(-(lr.float() - lf.float())) + 0.5 * gamma * (r1 + r2)).mean()
        d_loss.backward()

        # --- G step (RpGAN) ---
        for p in G.parameters():
            p.requires_grad_(True)
        for p in D.parameters():
            p.requires_grad_(False)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fake_g = G(z, ctx, mask)
            if mode == "autograd":
                lf_g = D(fake_g, ctx, mask)
                lr_g = D(real, ctx, mask)
            else:
                y_d = D.text_enc(ctx, mask)
                lf_g, _ = D.forward_with_explicit_vjp(fake_g, y_d, return_gp=False)
                lr_g, _ = D.forward_with_explicit_vjp(real, y_d, return_gp=False)
            g_loss = F.softplus(-(lf_g.float() - lr_g.float())).mean()
        g_loss.backward()
        return float(d_loss.item()), float(g_loss.item())

    for _ in range(warmup):
        run_step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        dl, gl = run_step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / iters
    peak = torch.cuda.max_memory_allocated(device) / 1e9
    print(
        f"[{mode:12s}] B={B:3d} | {dt*1000:7.1f} ms/step | {B/dt:6.1f} img/s/GPU | "
        f"peak={peak:5.1f}GB | d={dl:.3f} g={gl:.3f}",
        flush=True,
    )


def main():
    device = torch.device("cuda:0")
    check_vjp_parity(device)

    cfg = R3GAN2LConfig()
    G = R3GAN2LGenerator(cfg).to(device)
    D = R3GAN2LDiscriminator(cfg).to(device)
    g_tot = count_params(G)
    g_txt = count_params(G.text_enc)
    d_tot = count_params(D)
    d_txt = count_params(D.text_enc)
    print(
        f"[params] G={g_tot/1e6:.1f}M (trunk={(g_tot-g_txt)/1e6:.1f}M + text4={g_txt/1e6:.1f}M) | "
        f"D={d_tot/1e6:.1f}M (trunk={(d_tot-d_txt)/1e6:.1f}M + text4={d_txt/1e6:.1f}M)",
        flush=True,
    )

    for B in (16, 32, 64):
        try:
            bench_mode(G, D, B, "autograd", device, iters=3, warmup=1)
        except Exception as e:
            print(f"[autograd    ] B={B:3d} FAILED: {e}", flush=True)
        try:
            bench_mode(G, D, B, "explicit_vjp", device, iters=5, warmup=2)
        except Exception as e:
            print(f"[explicit_vjp] B={B:3d} FAILED: {e}", flush=True)

    # Also test G-only 1-NFE inference speed
    G.eval()
    B = 64
    z = torch.randn(B, 64, device=device)
    ctx = torch.randn(B, 128, 3072, device=device, dtype=torch.bfloat16)
    mask = torch.ones(B, 128, device=device, dtype=torch.bool)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3):
            _ = G(z, ctx, mask)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            _ = G(z, ctx, mask)
        torch.cuda.synchronize()
        dt = (time.time() - t0) / 20
    print(f"[G infer 1NFE] B={B:3d} | {dt*1000:6.1f} ms | {B/dt:7.1f} img/s/GPU", flush=True)


if __name__ == "__main__":
    main()
