#!/usr/bin/env python3
"""
HDM-LatentMoE (3B-A300M) Training Script:
  - LatentMoE DiT-3B-A300M (arXiv:2601.18089): 24 LatentMoE blocks, d=1024, ell=512,
    128 routed experts (top_k=6, m=576) + 1 full-width shared expert (m_s=512), AdaLN-Single
  - FLUX.2 VAE 128ch p=1 BN-normalized precached latents (~250 GB cache)
  - HDM Shifted Square Crop (`pos_map` + `log_ar`) + 2D Axial RoPE
  - 3-scale Qwen3-0.6B Text Embeddings (`te_layers="10,19,28"`, 3072 -> 1024)
  - Hybrid PyTorch `torch.optim.Muon` (2D matrices + batched 3D expert Muon) + `AdamW`
    with Moonlight RMS-aligned LR scaling (`0.2 * sqrt(max(out, in))`)
  - Auxiliary-loss-free FP32 load-balancing bias (`gamma=1e-3`, decayed final 10%)
  - Multi-GPU DDP (`torchrun --nproc_per_node=2`), 24-step Euler CFG validation, W&B & auto-resume.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import random
import sys
import tarfile
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2
from PIL import Image
from safetensors.torch import load_file
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from xut.modules.axial_rope import make_axial_pos  # noqa: E402
from xut.modules.latent_moe_hdm import LatentMoEConfig, LatentMoEHDM  # noqa: E402
from xut.modules.patch_forcing import (  # noqa: E402
    patch_forcing_nll_loss,
    sample_dual_loop,
    sample_look_ahead,
    sample_ltg_timesteps,
)
from xut.train_helpers import (  # noqa: E402
    POST_ID_RE,
    VAL_NEG_PROMPT,
    CompactDanbooruIndex,
    MultiLayerTextEncoder,
    atomic_save_safetensors,
    cast_state_dict_floating,
    cleanup_cached_tar,
    download_tar_xet,
    list_danbooru_shards,
    load_fad_stats,
    load_val_prompts,
    normalize_anima_caption,
    parse_te_layers,
    prune_old_checkpoints,
    shifted_square_crop_latent,
    shifted_square_crop_pil,
)


def parse_args():
    p = argparse.ArgumentParser(description="Train HDM-LatentMoE-3B-A300M on FLUX.2 precached latents.")
    p.add_argument("--cache_dir", type=str, default="", help="Directory with shard_XXXXX.safetensors + .meta.json (unless --stream_danbooru or --stream_wds_repo)")
    p.add_argument("--stream_danbooru", action="store_true", help="Stream Danbooru2026 tar shards on-the-fly with live FLUX.2 VAE encoding (zero latent disk cache)")
    p.add_argument("--stream_wds_repo", type=str, default="", help="Stream WebDataset tar shards (image + .txt) from HF dataset repo, e.g. Shio-Koube/Anima-gen (mixes with Danbooru if --stream_danbooru is also set)")
    p.add_argument("--wds_mix_prob", type=float, default=0.20, help="Sampling probability for --stream_wds_repo when mixed with --stream_danbooru (default 0.20)")
    p.add_argument("--wds_required_tag", type=str, default="", help="Optional required tag always appended/kept on --stream_wds_repo captions (e.g. anima_generated)")
    p.add_argument("--dual_split_datasets", action="store_true", help="With --dual_schedule + --stream_danbooru + --stream_wds_repo: feed --stream_wds_repo into heavy-noise K_high microbatches and --danbooru_repo into normal-noise K microbatches")
    p.add_argument("--danbooru_repo", type=str, default="nyanko-devs/danbooru2026")
    p.add_argument("--danbooru_index_dir", type=str, default="/tmp/danbooru2026_tag_vocab_index")
    p.add_argument("--min_score", type=int, default=-999999)
    p.add_argument("--min_year", type=int, default=0)
    p.add_argument("--rating_filter", type=str, default="")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--flux2_repo", type=str, default="black-forest-labs/FLUX.2-dev")
    p.add_argument("--te_repo", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--te_layers", type=str, default="10,19,28")
    p.add_argument("--max_txt_len", type=int, default=128)
    p.add_argument("--crop_lat_size", type=int, default=16, help="16 for 256px, 32 for 512px")
    p.add_argument("--hf_token", type=str, default=None)

    # Optimization: Hybrid Muon + AdamW
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--batch_size", type=int, default=64, help="Per-GPU batch size")
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--muon_lr", type=float, default=3e-4, help="Base LR for Muon (scaled by 0.2*sqrt(max(out,in)))")
    p.add_argument("--adamw_lr", type=float, default=3e-4, help="LR for 1D/AdaLN/out_proj AdamW params")
    p.add_argument("--router_lr", type=float, default=1e-4, help="Lower LR for FP32 router weights")
    p.add_argument("--expert_lr_mult", type=float, default=1.0, help="Optional multiplier for routed expert Muon LR")
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--muon_wd", type=float, default=0.01)
    p.add_argument("--muon_wd_decay_steps", type=int, default=0, help="Linearly decay Muon weight_decay to 0 over N steps from start_step (0=disabled)")
    p.add_argument("--normuon", action="store_true", help="Use NorMuon (arXiv:2510.05491): row-wise beta2 second-moment normalization + Frobenius norm preservation")
    p.add_argument("--normuon_beta2", type=float, default=0.95, help="NorMuon row-wise second-moment EMA decay (default 0.95)")
    p.add_argument("--warmup_steps", type=int, default=2000)
    p.add_argument("--lr_schedule", type=str, default="cosine", choices=["cosine", "constant"])
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--timestep_schedule", type=str, default="logit_normal", choices=["logit_normal", "moss"])
    p.add_argument("--ln_mean", type=float, default=0.0, help="Logit-normal mean p_mu for normal-noise 1x-expert branch")
    p.add_argument("--ln_std", type=float, default=1.0, help="Logit-normal std p_sigma for normal-noise 1x-expert branch")
    p.add_argument("--dual_schedule", action="store_true", help="Enable overlapping dual Logit-Normal schedule: heavy noise activates top_k_high experts, normal noise activates top_k experts")
    p.add_argument("--ln_mean_high", type=float, default=1.9, help="Heavy-noise Logit-Normal mean (activates --top_k_high experts)")
    p.add_argument("--ln_std_high", type=float, default=0.9, help="Heavy-noise Logit-Normal std")
    p.add_argument("--top_k_high", type=int, default=16, help="Active routed experts per token on heavy-noise branch (e.g. 2x --top_k)")
    p.add_argument("--dual_high_micros", type=int, default=2, help="Number of grad_accum microbatches per step using heavy-noise top_k_high schedule")
    p.add_argument("--dual_high_sub_bs", type=int, default=64, help="Sub-microbatch size for DiT fwd/bwd on top_k_high microbatches to keep B*K VRAM constant (0=full batch_size)")
    p.add_argument("--dual_t_split", type=float, default=0.0, help="Sampling timestep threshold t >= t_split for top_k_high (0=auto Bayes equal-density crossover)")
    p.add_argument("--moss_phase", type=int, default=0, choices=[0, 1, 2, 3, 4], help="0=auto by step fraction, 1-4=pin to MOSS Table 6 interval")
    p.add_argument("--val_shift", type=float, default=1.0, help="Inference Euler timestep shift (3.0 for MOSS-Image)")
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--bias_gamma", type=float, default=1e-3, help="Aux-loss-free expert_bias update rate")
    p.add_argument("--logit_qb", action="store_true", help="Use Logit-Space Quantile Balancing with asymmetric load slack")
    p.add_argument("--qb_low_mult", type=float, default=0.8, help="Lower load bound multiplier for QB slack")
    p.add_argument("--qb_high_mult", type=float, default=1.6, help="Upper load bound multiplier for QB slack")
    p.add_argument("--qb_alpha", type=float, default=1.0, help="Moving QB EMA smoothing rate")
    p.add_argument("--reset_expert_bias", action="store_true", help="Reset loaded expert_bias to 0 (e.g. when hot-switching from sigmoid to logit QB)")
    p.add_argument("--tread_rate", type=float, default=0.0, help="TREAD visual token drop rate across middle blocks (e.g. 0.5)")
    p.add_argument("--tread_start", type=int, default=2)
    p.add_argument("--tread_end", type=int, default=22)
    p.add_argument("--top_k", type=int, default=6, help="Number of active routed experts per token")
    p.add_argument("--num_layers", type=int, default=24)
    p.add_argument("--hidden_dim", type=int, default=1024)
    p.add_argument("--num_heads", type=int, default=16)
    p.add_argument("--shared_ffn_dim", type=int, default=512, help="Shared/dense SwiGLU FFN hidden dim")
    p.add_argument("--num_routed_experts", type=int, default=128, help="0 = pure dense DiT (no routed MoE)")
    p.add_argument("--dense", action="store_true", help="Shortcut for --num_routed_experts 0")
    p.add_argument("--fp8_moe", action="store_true", help="Use dynamic per-tensor FP8 Triton Grouped GEMM for routed experts")
    p.add_argument("--edm2_mp", action="store_true", help="EDM2 magnitude-preserving mode: input/post RMSNorm, mp_sum residuals, mp_silu, and forced weight norm")
    p.add_argument("--use_res_cnn", action="store_true", help="Add zero-init TinyResCNN stem (1x1->3x3->3x3->1x1) after in_proj")
    p.add_argument("--res_cnn_dim", type=int, default=256, help="Bottleneck channels for TinyResCNN stem")
    p.add_argument("--patch_forcing", action="store_true", help="Enable Patch Forcing (arXiv:2604.19141): per-patch LTG timesteps + learned difficulty head")
    p.add_argument("--pf_ltg_loc", type=float, default=0.0, help="LTG Logit-Normal location m for t_max (cleanliness)")
    p.add_argument("--pf_ltg_scale", type=float, default=1.0, help="LTG Logit-Normal scale s for t_max")
    p.add_argument("--pf_ltg_std", type=float, default=0.2, help="LTG lower-half truncated Gaussian spread sigma (0=standard global FM)")
    p.add_argument("--pf_nll_weight", type=float, default=0.01, help="Patch-difficulty NLL loss weight lambda (paper default 0.01)")
    p.add_argument("--pf_use_moss_tmax", action="store_true", help="Sample t_max from MOSS schedule instead of Logit-Normal before LTG spread")
    p.add_argument("--val_sampler", type=str, default="euler", choices=["euler", "dual_loop", "look_ahead"], help="Validation ODE sampler")
    p.add_argument("--pf_percentile", type=float, default=0.4, help="Confident patch percentile p for Dual-Loop / Look-Ahead")
    p.add_argument("--pf_alpha", type=float, default=1.5, help="Context look-ahead factor alpha > 1 for Look-Ahead sampler")
    p.add_argument("--pf_inner_steps", type=int, default=4, help="Inner refinement steps per outer step for Dual-Loop sampler")
    p.add_argument("--cfg_drop_prob", type=float, default=0.1)
    p.add_argument("--tag_dropout", type=float, default=0.1)
    p.add_argument("--fad_stats_path", type=str, default="", help="Optional path to Danbooru FAD co-occurrence stats (.pt) for Frequency-Aware Dropout (arXiv:2603.27199)")
    p.add_argument("--ema_decay", type=float, default=0.9999)
    p.add_argument("--ema_start_step", type=int, default=1000)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--compile", action="store_true", help="torch.compile blocks, Qwen3 TE, and Newton-Schulz")
    p.add_argument("--compile_mode", type=str, default="default", choices=["default", "max-autotune", "max-autotune-no-cudagraphs"], help="torch.compile mode")
    p.add_argument("--act_mem_budget", type=float, default=1.0, help="torch._functorch.config.activation_memory_budget (e.g. 0.5 for min-cut remat)")
    p.add_argument("--txt_bucket_pool", type=int, default=0, help="Prefetch N microbatches and length-bucket captions to cut padding (e.g. 8 or 16)")
    p.add_argument("--seed", type=int, default=42)

    # Validation & Checkpointing
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--auto_resume", action="store_true")
    p.add_argument("--reset_step", action="store_true", help="Load weights from --resume/--auto_resume but reset step=0 (fresh warmup/LR)")
    p.add_argument("--val_every_mins", type=float, default=30.0)
    p.add_argument("--save_every_mins", type=float, default=30.0)
    p.add_argument("--val_prompts_file", type=str, default="")
    p.add_argument("--val_num_prompts", type=int, default=12)
    p.add_argument("--val_steps", type=int, default=24)
    p.add_argument("--val_cfg", type=float, default=4.0)
    p.add_argument("--val_at_step0", action="store_true")
    p.add_argument("--keep_last_n", type=int, default=3)
    p.add_argument("--save_dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--wandb_project", type=str, default="")
    p.add_argument("--wandb_run_name", type=str, default="")
    return p.parse_args()


# ---------------------------------------------------------------------------
# 1. Newton-Schulz Muon (2D native torch.optim.Muon + Batched 3D Expert Muon)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization (supports 2D [M, N] or batched 3D [E, M, N])."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if G.device.type == "cuda" else G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(G.dtype)


@torch.no_grad()
def _apply_normuon_scaling(orth: torch.Tensor, v_buf: torch.Tensor, beta2: float = 0.95, eps: float = 1e-10) -> torch.Tensor:
    """
    NorMuon (arXiv:2510.05491) neuron-wise (row-wise) second-moment normalization with Frobenius norm preservation:
      v_buf: FP32 [..., M, 1] tracking EMA of mean(O^2, dim=-1)
      O' = O / sqrt(v_buf + eps)
      O_final = O' * (||O||_F / ||O'||_F)
    """
    o_f = orth.float()
    vnorm_orig = o_f.norm(dim=(-2, -1), keepdim=True)
    v_mean = o_f.square().mean(dim=-1, keepdim=True)
    v_buf.lerp_(v_mean, 1.0 - beta2)
    o_scaled = o_f * torch.rsqrt(v_buf.clamp_min(eps))
    vnorm_new = o_scaled.norm(dim=(-2, -1), keepdim=True)
    return (o_scaled * (vnorm_orig / vnorm_new.clamp_min(eps))).to(orth.dtype)


class BatchedExpertMuon(torch.optim.Optimizer):
    """
    Stacked Multi-Layer DP-Sharded (ZeRO-1) Muon / NorMuon optimizer for both:
      1. Packed 3D routed expert weights `[N_experts, out_dim, in_dim]` (stacks all L layers of identical
         shape into `[L * (N_experts / world), out_dim, in_dim]` -> 1 batched Newton-Schulz + 1 async all_gather
         per shape bucket instead of 48 serial loops & 48 blocking barriers).
      2. Same-shaped 2D hidden matrices `[out_dim, in_dim]` across layers (shards `L` matrices across DP ranks
         into `[L / world, out_dim, in_dim]` -> 1 batched Newton-Schulz + 1 async all_gather per shape bucket).
      Optionally applies NorMuon (`arXiv:2510.05491`) row-wise beta2 adaptive normalization + norm preservation.
      Applies Moonlight RMS LR scaling (`0.2 * sqrt(max(out, in))`).
    """

    def __init__(
        self,
        params,
        lr: float = 3e-4,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        normuon: bool = False,
        beta2: float = 0.95,
    ):
        super().__init__(
            params,
            dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps, normuon=bool(normuon), beta2=float(beta2)),
        )
        self._shape_buckets_cache: dict[int, list] = {}

    def _get_buckets(self, group_idx: int, params: list[torch.nn.Parameter]):
        active = [p for p in params if p.grad is not None]
        key = (group_idx, len(active), tuple(id(p) for p in active))
        cached = self._shape_buckets_cache.get(group_idx)
        if cached is not None and cached[0] == key:
            return cached[1]
        by_sig: dict[tuple, list[torch.nn.Parameter]] = {}
        for p in active:
            sig = (tuple(p.shape), p.dtype, p.device)
            by_sig.setdefault(sig, []).append(p)
        buckets = list(by_sig.values())
        self._shape_buckets_cache[group_idx] = (key, buckets)
        return buckets

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        use_shard = dist.is_initialized() and dist.get_world_size() > 1
        rank = dist.get_rank() if use_shard else 0
        world = dist.get_world_size() if use_shard else 1

        pending_gathers = []

        for g_idx, group in enumerate(self.param_groups):
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            use_normuon = group.get("normuon", False)
            beta2 = group.get("beta2", 0.95)
            buckets = self._get_buckets(g_idx, group["params"])

            for plist in buckets:
                p0 = plist[0]
                L = len(plist)
                scale = 0.2 * math.sqrt(max(p0.size(-2), p0.size(-1)))

                # Case A: 3D expert tensors [N_exp, M, K] sharded along N_exp across DP ranks, stacked across L layers
                if p0.ndim == 3 and use_shard and (p0.size(0) % world == 0):
                    n_exp, m_dim, k_dim = p0.shape
                    chunk = n_exp // world
                    s0, s1 = rank * chunk, (rank + 1) * chunk
                    st0 = self.state[p0]
                    if "_stacked_buf" not in st0 or st0["_stacked_buf"].shape != (L, chunk, m_dim, k_dim):
                        sbuf = torch.zeros((L, chunk, m_dim, k_dim), dtype=p0.dtype, device=p0.device)
                        st0["_stacked_buf"] = sbuf
                        for i, p in enumerate(plist):
                            self.state[p]["momentum_buffer"] = sbuf[i]
                    sbuf = st0["_stacked_buf"]

                    g_stack = torch.stack([p.grad[s0:s1] for p in plist], dim=0)
                    sbuf.lerp_(g_stack, 1.0 - beta)
                    upd = g_stack.lerp_(sbuf, beta)
                    orth = _zeropower_via_newtonschulz5(upd.flatten(0, 1), steps=ns_steps).view(L, chunk, m_dim, k_dim)
                    if use_normuon:
                        if "_stacked_vbuf" not in st0 or st0["_stacked_vbuf"].shape != (L, chunk, m_dim, 1):
                            st0["_stacked_vbuf"] = torch.zeros((L, chunk, m_dim, 1), dtype=torch.float32, device=p0.device)
                        orth = _apply_normuon_scaling(orth, st0["_stacked_vbuf"], beta2=beta2)

                    p_stack = torch.stack([p.data[s0:s1] for p in plist], dim=0)
                    if wd > 0.0:
                        p_stack.mul_(1.0 - lr * wd)
                    p_stack.add_(orth, alpha=-(lr * scale))

                    gathered = torch.empty((world, L, chunk, m_dim, k_dim), dtype=p0.dtype, device=p0.device)
                    work = dist.all_gather_into_tensor(gathered, p_stack.contiguous(), async_op=True)
                    pending_gathers.append(("3d", work, plist, gathered, n_exp, m_dim, k_dim))

                # Case B: 2D matrices [M, K] with L % world == 0 sharded across layers across DP ranks
                elif p0.ndim == 2 and use_shard and L >= world and (L % world == 0):
                    m_dim, k_dim = p0.shape
                    l_chunk = L // world
                    l0, l1 = rank * l_chunk, (rank + 1) * l_chunk
                    my_ps = plist[l0:l1]
                    st0 = self.state[p0]
                    if "_stacked_buf_2d" not in st0 or st0["_stacked_buf_2d"].shape != (l_chunk, m_dim, k_dim):
                        sbuf = torch.zeros((l_chunk, m_dim, k_dim), dtype=p0.dtype, device=p0.device)
                        st0["_stacked_buf_2d"] = sbuf
                        for i, p in enumerate(my_ps):
                            self.state[p]["momentum_buffer"] = sbuf[i]
                    sbuf = st0["_stacked_buf_2d"]

                    g_stack = torch.stack([p.grad for p in my_ps], dim=0)
                    sbuf.lerp_(g_stack, 1.0 - beta)
                    upd = g_stack.lerp_(sbuf, beta)
                    orth = _zeropower_via_newtonschulz5(upd, steps=ns_steps)
                    if use_normuon:
                        if "_stacked_vbuf_2d" not in st0 or st0["_stacked_vbuf_2d"].shape != (l_chunk, m_dim, 1):
                            st0["_stacked_vbuf_2d"] = torch.zeros((l_chunk, m_dim, 1), dtype=torch.float32, device=p0.device)
                        orth = _apply_normuon_scaling(orth, st0["_stacked_vbuf_2d"], beta2=beta2)

                    p_stack = torch.stack([p.data for p in my_ps], dim=0)
                    if wd > 0.0:
                        p_stack.mul_(1.0 - lr * wd)
                    p_stack.add_(orth, alpha=-(lr * scale))

                    gathered = torch.empty((L, m_dim, k_dim), dtype=p0.dtype, device=p0.device)
                    work = dist.all_gather_into_tensor(gathered, p_stack.contiguous(), async_op=True)
                    pending_gathers.append(("2d", work, plist, gathered, 0, m_dim, k_dim))

                # Case C: Single-GPU or non-divisible parameter count (still batch L tensors into 1 Newton-Schulz!)
                elif L > 1 and p0.ndim in (2, 3):
                    st0 = self.state[p0]
                    bshape = (L, *p0.shape)
                    if "_stacked_buf_loc" not in st0 or st0["_stacked_buf_loc"].shape != bshape:
                        sbuf = torch.zeros(bshape, dtype=p0.dtype, device=p0.device)
                        st0["_stacked_buf_loc"] = sbuf
                        for i, p in enumerate(plist):
                            self.state[p]["momentum_buffer"] = sbuf[i]
                    sbuf = st0["_stacked_buf_loc"]
                    g_stack = torch.stack([p.grad for p in plist], dim=0)
                    sbuf.lerp_(g_stack, 1.0 - beta)
                    upd = g_stack.lerp_(sbuf, beta)
                    flat_upd = upd.flatten(0, 1) if p0.ndim == 3 else upd
                    orth = _zeropower_via_newtonschulz5(flat_upd, steps=ns_steps).view(bshape)
                    if use_normuon:
                        vshape = (*bshape[:-1], 1)
                        if "_stacked_vbuf_loc" not in st0 or st0["_stacked_vbuf_loc"].shape != vshape:
                            st0["_stacked_vbuf_loc"] = torch.zeros(vshape, dtype=torch.float32, device=p0.device)
                        orth = _apply_normuon_scaling(orth, st0["_stacked_vbuf_loc"], beta2=beta2)
                    for i, p in enumerate(plist):
                        if wd > 0.0:
                            p.data.mul_(1.0 - lr * wd)
                        p.data.add_(orth[i], alpha=-(lr * scale))
                else:
                    for p in plist:
                        g = p.grad
                        state = self.state[p]
                        if "momentum_buffer" not in state:
                            state["momentum_buffer"] = torch.zeros_like(g)
                        buf = state["momentum_buffer"]
                        buf.lerp_(g, 1.0 - beta)
                        upd = g.lerp(buf, beta)
                        orth = _zeropower_via_newtonschulz5(upd, steps=ns_steps)
                        if use_normuon:
                            vshape = (*p.shape[:-1], 1)
                            if "second_moment_buffer" not in state:
                                state["second_moment_buffer"] = torch.zeros(vshape, dtype=torch.float32, device=p.device)
                            orth = _apply_normuon_scaling(orth, state["second_moment_buffer"], beta2=beta2)
                        if wd > 0.0:
                            p.data.mul_(1.0 - lr * wd)
                        p.data.add_(orth, alpha=-(lr * scale))

        for kind, work, plist, gathered, n_exp, m_dim, k_dim in pending_gathers:
            work.wait()
            if kind == "3d":
                # gathered: [world, L, chunk, M, K] -> [L, N_exp, M, K]
                merged = gathered.transpose(0, 1).reshape(len(plist), n_exp, m_dim, k_dim)
                for i, p in enumerate(plist):
                    p.data.copy_(merged[i])
            else:
                for i, p in enumerate(plist):
                    p.data.copy_(gathered[i])

        return loss


def build_hybrid_muon_adamw(model: LatentMoEHDM, args):
    """
    Splits parameters into:
      1. Stacked DP-Sharded `BatchedExpertMuon` for all 2D hidden matrices
      2. Stacked DP-Sharded `BatchedExpertMuon` for packed 3D routed expert tensors `[N, out, in]`
      3. Fused `torch.optim.AdamW` for 1D/AdaLN/router/out_proj/RoPE parameters
    """
    muon_2d = []
    expert_3d = []
    adamw_decay = []
    adamw_nodecay = []
    router_params = []
    use_cuda = next(model.parameters()).is_cuda

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "router_weight" in name:
            router_params.append(p)
        elif p.ndim == 3 and ("w_gate_up" in name or "w_down_exp" in name):
            expert_3d.append(p)
        elif p.ndim == 2 and not any(k in name for k in ("out_proj", "logvar_head", "adaln_single", "rope")):
            muon_2d.append(p)
        elif p.ndim < 2 or "norm" in name or "rope" in name or ("scale_shift_table" in name and not getattr(args, "edm2_mp", False)):
            adamw_nodecay.append(p)
        else:
            adamw_decay.append(p)

    muon_wd = 0.0 if getattr(args, "edm2_mp", False) else args.muon_wd
    optimizers = []

    use_normuon = bool(getattr(args, "normuon", False))
    beta2 = float(getattr(args, "normuon_beta2", 0.95))

    # 1. Stacked & DP-sharded 2D Muon / NorMuon
    opt_muon_2d = BatchedExpertMuon(
        muon_2d, lr=args.muon_lr, momentum=0.95, weight_decay=muon_wd, normuon=use_normuon, beta2=beta2
    )
    optimizers.append(("muon2d", opt_muon_2d, args.muon_lr))

    # 2. Stacked & DP-sharded 3D Expert Muon / NorMuon (only when routed experts exist)
    if expert_3d:
        exp_lr = args.muon_lr * args.expert_lr_mult
        opt_exp_3d = BatchedExpertMuon(
            expert_3d, lr=exp_lr, momentum=0.95, weight_decay=muon_wd, normuon=use_normuon, beta2=beta2
        )
        optimizers.append(("muon3d", opt_exp_3d, exp_lr))

    # 3. Fused AdamW for 1D, AdaLN-Single, out_proj, RoPE, and FP32 router
    adamw_groups = [
        {"params": adamw_decay, "lr": args.adamw_lr, "weight_decay": args.weight_decay},
        {"params": adamw_nodecay, "lr": args.adamw_lr, "weight_decay": 0.0},
    ]
    if router_params:
        adamw_groups.append({"params": router_params, "lr": args.router_lr, "weight_decay": 0.0})
    opt_adamw = torch.optim.AdamW(adamw_groups, betas=(0.9, 0.95), fused=use_cuda)
    optimizers.append(("adamw", opt_adamw, None))
    return optimizers


# ---------------------------------------------------------------------------
# 2. FLUX.2 Precached Dataset & Text Encoder
# ---------------------------------------------------------------------------
class PrecachedFlux2Dataset(IterableDataset):
    def __init__(self, cache_dir: str | Path, crop_lat_size: int = 16, tag_dropout: float = 0.1, cfg_drop_prob: float = 0.1, seed: int = 42):
        super().__init__()
        self.cache_dir = Path(cache_dir)
        self.crop_lat_size = int(crop_lat_size)
        self.tag_dropout = float(tag_dropout)
        self.cfg_drop_prob = float(cfg_drop_prob)
        self.seed = int(seed)
        self.shards = sorted(self.cache_dir.rglob("shard_*.safetensors"))
        if not self.shards:
            raise FileNotFoundError(f"No shard_*.safetensors found in {self.cache_dir}!")

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_initialized() else 1
        global_wid = rank * nw + wid
        total_workers = world * nw
        rng = random.Random(self.seed + global_wid * 10007)

        epoch = 0
        while True:
            shard_list = list(self.shards)
            random.Random(self.seed + epoch).shuffle(shard_list)
            epoch += 1
            my_shards = shard_list[global_wid::total_workers] if len(shard_list) >= total_workers else shard_list
            for st_path in my_shards:
                meta_path = st_path.with_suffix(".meta.json")
                if not meta_path.is_file():
                    continue
                try:
                    tensors = load_file(str(st_path), device="cpu")
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                buckets = meta.get("buckets", {})
                pairs = []
                for b_key, caps in buckets.items():
                    tk = f"lat_{b_key}"
                    if tk in tensors:
                        n_b = min(len(caps), int(tensors[tk].size(0)))
                        for i in range(n_b):
                            pairs.append((b_key, i))
                rng.shuffle(pairs)
                for b_key, idx in pairs:
                    z_full = tensors[f"lat_{b_key}"][idx].float()
                    sc_key = f"scale_{b_key}"
                    if sc_key in tensors:
                        z_full = z_full * tensors[sc_key][idx].float()
                    z_crop, pos_map, log_ar = shifted_square_crop_latent(
                        z_full, crop_lat_size=self.crop_lat_size, patch_size=1
                    )
                    cap = "" if rng.random() < self.cfg_drop_prob else normalize_anima_caption(
                        buckets[b_key][idx], tag_shuffle=True, tag_dropout=self.tag_dropout
                    )
                    yield z_crop, pos_map, float(log_ar), cap
                del tensors, meta


def patchify_flux2_latents(z32: torch.Tensor) -> torch.Tensor:
    b, c, h, w = z32.shape
    return z32.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)


class StreamingDanbooruDataset(IterableDataset):
    """Streams Danbooru2026 tar shards on-the-fly with HDM shifted square crop and immediate tar cleanup."""

    def __init__(
        self,
        danbooru_repo: str,
        index_dir: str | Path,
        crop_lat_size: int = 32,
        tag_dropout: float = 0.1,
        cfg_drop_prob: float = 0.1,
        min_score: int = -999999,
        min_year: int = 0,
        rating_filter: str = "",
        hf_token: str | None = None,
        seed: int = 42,
        fad_stats_path: str = "",
    ):
        super().__init__()
        self.danbooru_repo = danbooru_repo
        self.index_dir = Path(index_dir)
        self.crop_px = int(crop_lat_size) * 16
        self.tag_dropout = float(tag_dropout)
        self.cfg_drop_prob = float(cfg_drop_prob)
        self.min_score = int(min_score)
        self.min_year = int(min_year)
        self.rating_filter = rating_filter
        self.hf_token = hf_token
        self.seed = int(seed)
        self.fad_stats_path = fad_stats_path
        self.shards = list_danbooru_shards(danbooru_repo, hf_token=hf_token)
        if not self.shards:
            raise FileNotFoundError(f"No shards found in {danbooru_repo}!")

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_initialized() else 1
        global_wid = rank * nw + wid
        total_workers = world * nw
        rng = random.Random(self.seed + global_wid * 10007)

        index = CompactDanbooruIndex.load_or_build(
            self.index_dir,
            danbooru_repo=self.danbooru_repo,
            rating_filter=self.rating_filter,
            min_score=self.min_score,
            min_year=self.min_year,
            hf_token=self.hf_token,
        )
        fad_stats = load_fad_stats(self.fad_stats_path) if self.fad_stats_path else None
        img_exts = (".jpg", ".jpeg", ".png", ".webp")

        epoch = 0
        while True:
            shard_list = list(self.shards)
            random.Random(self.seed + epoch).shuffle(shard_list)
            epoch += 1
            my_shards = shard_list[global_wid::total_workers] if len(shard_list) >= total_workers else shard_list
            for rel_shard in my_shards:
                local_tar = None
                try:
                    local_tar = download_tar_xet(self.danbooru_repo, rel_shard, self.hf_token)
                    entries: list[tuple[bytes, str]] = []
                    with tarfile.open(local_tar, "r") as tf:
                        for member in tf:
                            if not member.isfile() or not member.name.lower().endswith(img_exts):
                                continue
                            m = POST_ID_RE.search(Path(member.name).stem)
                            if not m:
                                continue
                            raw_cap = index.get(int(m.group(1)))
                            if not raw_cap:
                                continue
                            f_obj = tf.extractfile(member)
                            if f_obj is not None:
                                entries.append((f_obj.read(), raw_cap))
                except Exception:
                    entries = []
                finally:
                    if local_tar is not None:
                        cleanup_cached_tar(local_tar)

                rng.shuffle(entries)
                for raw_bytes, raw_cap in entries:
                    try:
                        with Image.open(io.BytesIO(raw_bytes)) as img:
                            img.load()
                            u8_crop, pos_map, log_ar = shifted_square_crop_pil(
                                img, crop_size=self.crop_px, token_stride=16
                            )
                    except Exception:
                        continue
                    cap = "" if rng.random() < self.cfg_drop_prob else normalize_anima_caption(
                        raw_cap, tag_shuffle=True, tag_dropout=self.tag_dropout, fad_stats=fad_stats
                    )
                    yield u8_crop, pos_map, float(log_ar), cap
                del entries


class StreamingWdsDataset(IterableDataset):
    """Streams WebDataset tar shards (image + .txt) from a HuggingFace dataset repo with immediate tar cleanup."""

    def __init__(
        self,
        repo_id: str,
        crop_lat_size: int = 32,
        tag_dropout: float = 0.1,
        cfg_drop_prob: float = 0.1,
        hf_token: str | None = None,
        seed: int = 42,
        fad_stats_path: str = "",
        required_tag: str = "",
    ):
        super().__init__()
        from huggingface_hub import HfApi

        self.repo_id = repo_id
        self.crop_px = int(crop_lat_size) * 16
        self.tag_dropout = float(tag_dropout)
        self.cfg_drop_prob = float(cfg_drop_prob)
        self.hf_token = hf_token or None
        self.seed = int(seed)
        self.fad_stats_path = fad_stats_path
        self.required_tag = required_tag.strip() or None
        self.shards = sorted(f for f in HfApi(token=self.hf_token).list_repo_files(repo_id, repo_type="dataset") if f.endswith(".tar"))
        if not self.shards:
            raise FileNotFoundError(f"No .tar shards found in {repo_id}!")

    def __iter__(self):
        from huggingface_hub import hf_hub_download

        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_initialized() else 1
        global_wid = rank * nw + wid
        total_workers = world * nw
        rng = random.Random(self.seed + global_wid * 10007)
        fad_stats = load_fad_stats(self.fad_stats_path) if self.fad_stats_path else None
        img_exts = (".jpg", ".jpeg", ".png", ".webp")

        epoch = 0
        while True:
            shard_list = list(self.shards)
            random.Random(self.seed + epoch).shuffle(shard_list)
            epoch += 1
            my_shards = shard_list[global_wid::total_workers] if len(shard_list) >= total_workers else shard_list
            for rel_shard in my_shards:
                local_tar = None
                grouped: dict[str, dict[str, bytes]] = {}
                try:
                    local_tar = hf_hub_download(self.repo_id, rel_shard, repo_type="dataset", token=self.hf_token)
                    with tarfile.open(local_tar, "r") as tf:
                        for member in tf:
                            if not member.isfile():
                                continue
                            stem, ext = os.path.splitext(member.name)
                            ext = ext.lower()
                            if ext in img_exts or ext == ".txt":
                                f_obj = tf.extractfile(member)
                                if f_obj is not None:
                                    grouped.setdefault(stem, {})[ext] = f_obj.read()
                except Exception:
                    grouped = {}
                finally:
                    if local_tar is not None:
                        cleanup_cached_tar(local_tar)

                entries = [
                    (v.get(".webp") or v.get(".jpg") or v.get(".jpeg") or v.get(".png"), v[".txt"].decode("utf-8", errors="replace").strip())
                    for v in grouped.values()
                    if ".txt" in v and any(e in v for e in img_exts)
                ]
                del grouped
                rng.shuffle(entries)
                for raw_bytes, raw_cap in entries:
                    if not raw_bytes or not raw_cap:
                        continue
                    try:
                        with Image.open(io.BytesIO(raw_bytes)) as img:
                            img.load()
                            u8_crop, pos_map, log_ar = shifted_square_crop_pil(
                                img, crop_size=self.crop_px, token_stride=16
                            )
                    except Exception:
                        continue
                    cap = "" if rng.random() < self.cfg_drop_prob else normalize_anima_caption(
                        raw_cap,
                        tag_shuffle=True,
                        tag_dropout=self.tag_dropout,
                        required_tag=self.required_tag,
                        fad_stats=fad_stats,
                    )
                    yield u8_crop, pos_map, float(log_ar), cap
                del entries


class MixedStreamingDataset(IterableDataset):
    """Per-sample probabilistic mix of two infinite IterableDatasets inside each DataLoader worker."""

    def __init__(self, primary: IterableDataset, secondary: IterableDataset, secondary_prob: float = 0.20, seed: int = 42):
        super().__init__()
        self.primary = primary
        self.secondary = secondary
        self.secondary_prob = float(secondary_prob)
        self.seed = int(seed)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        rank = dist.get_rank() if dist.is_initialized() else 0
        rng = random.Random(self.seed + rank * 1009 + wid * 97 + 13)
        it_p = iter(self.primary)
        it_s = iter(self.secondary)
        p_sec = self.secondary_prob
        while True:
            if rng.random() < p_sec:
                yield next(it_s)
            else:
                yield next(it_p)


def collate_fn(batch):
    zs, pms, ars, caps = zip(*batch)
    return torch.stack(zs, dim=0), torch.stack(pms, dim=0), torch.tensor(ars, dtype=torch.float32), list(caps)


class TokenizingCollator:
    """Runs HuggingFace tokenization inside DataLoader worker processes so tensors arrive pre-pinned on CPU."""

    def __init__(self, tokenizer, max_len: int, pad_mult: int = 0):
        self.tokenizer = tokenizer
        self.max_len = int(max_len)
        self.pad_kw = {"pad_to_multiple_of": int(pad_mult)} if pad_mult > 0 else {}

    def __call__(self, batch):
        zs, pms, ars, caps = zip(*batch)
        z_b = torch.stack(zs, dim=0)
        pm_b = torch.stack(pms, dim=0)
        ar_b = torch.tensor(ars, dtype=torch.float32)
        non_empty_idx = [i for i, t in enumerate(caps) if t]
        if not non_empty_idx:
            return z_b, pm_b, ar_b, torch.empty((0, 0), dtype=torch.long), torch.empty((0, 0), dtype=torch.long), torch.empty((0,), dtype=torch.long)
        ne_texts = [caps[i] for i in non_empty_idx]
        toks = self.tokenizer(
            ne_texts,
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
            **self.pad_kw,
        )
        idx_t = torch.tensor(non_empty_idx, dtype=torch.long)
        return z_b, pm_b, ar_b, toks["input_ids"], toks["attention_mask"], idx_t


_EMPTY_EMB_CACHE: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}


@torch.no_grad()
def encode_hdm_tokens(
    pad_token_id: int,
    te: MultiLayerTextEncoder,
    batch_size: int,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    non_empty_idx: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
    out_dim: int,
) -> torch.Tensor:
    n_ne = int(non_empty_idx.numel())
    if n_ne == 0 or int(input_ids.size(1)) == 0:
        return torch.zeros((batch_size, 8, out_dim), device=device, dtype=amp_dtype)

    ids_gpu = input_ids.to(device, non_blocking=True)
    mask_gpu = attention_mask.to(device, non_blocking=True)
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        emb_ne = te(ids_gpu, mask_gpu).to(amp_dtype)

    if n_ne == batch_size:
        return emb_ne

    seq_len = int(ids_gpu.size(1))
    cache_key = (id(te), seq_len, str(device), amp_dtype)
    empty_emb = _EMPTY_EMB_CACHE.get(cache_key)
    if empty_emb is None:
        e_ids = torch.full((1, seq_len), pad_token_id, device=device, dtype=torch.long)
        e_mask = torch.zeros((1, seq_len), device=device, dtype=torch.long)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            empty_emb = te(e_ids, e_mask).to(amp_dtype)
        if len(_EMPTY_EMB_CACHE) > 256:
            _EMPTY_EMB_CACHE.clear()
        _EMPTY_EMB_CACHE[cache_key] = empty_emb

    out = empty_emb.expand(batch_size, -1, -1).clone()
    idx_gpu = non_empty_idx.to(device, non_blocking=True)
    out.index_copy_(0, idx_gpu, emb_ne)
    return out


@torch.no_grad()
def encode_hdm_text(tokenizer, te: MultiLayerTextEncoder, texts: list[str], device: torch.device, amp_dtype: torch.dtype, max_len: int, out_dim: int, pad_mult: int = 0):
    # Skip CFG-dropped empty prompts in Qwen3 TE (reuses cached empty-string embedding -> ~10% faster TE)
    pad_kw = {"pad_to_multiple_of": pad_mult} if pad_mult > 0 else {}
    non_empty_idx = [i for i, t in enumerate(texts) if t]
    if not non_empty_idx:
        return torch.zeros((len(texts), 8, out_dim), device=device, dtype=amp_dtype)

    if len(non_empty_idx) == len(texts):
        toks = tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt", **pad_kw)
        if toks["input_ids"].size(1) == 0:
            return torch.zeros((len(texts), 8, out_dim), device=device, dtype=amp_dtype)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            emb = te(toks["input_ids"].to(device, non_blocking=True), toks["attention_mask"].to(device, non_blocking=True))
        return emb.to(amp_dtype)

    non_empty_texts = [texts[i] for i in non_empty_idx]
    toks = tokenizer(non_empty_texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt", **pad_kw)
    seq_len = int(toks["input_ids"].size(1))
    if seq_len == 0:
        return torch.zeros((len(texts), 8, out_dim), device=device, dtype=amp_dtype)

    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        emb_ne = te(toks["input_ids"].to(device, non_blocking=True), toks["attention_mask"].to(device, non_blocking=True)).to(amp_dtype)

    cache_key = (id(te), seq_len, str(device), amp_dtype)
    empty_emb = _EMPTY_EMB_CACHE.get(cache_key)
    if empty_emb is None:
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        e_ids = torch.full((1, seq_len), pad_id, device=device, dtype=torch.long)
        e_mask = torch.zeros((1, seq_len), device=device, dtype=torch.long)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            empty_emb = te(e_ids, e_mask).to(amp_dtype)
        if len(_EMPTY_EMB_CACHE) > 256:
            _EMPTY_EMB_CACHE.clear()
        _EMPTY_EMB_CACHE[cache_key] = empty_emb

    out = empty_emb.expand(len(texts), -1, -1).clone()
    idx_t = torch.tensor(non_empty_idx, device=device, dtype=torch.long)
    out.index_copy_(0, idx_t, emb_ne)
    return out


# ---------------------------------------------------------------------------
# 3. Validation, EMA, Checkpointing
# ---------------------------------------------------------------------------
def compute_dual_t_split(
    mu_low: float, std_low: float, mu_high: float, std_high: float, p_high: float = 0.5
) -> float:
    """Bayes equal-density crossover t = sigmoid(z*) where p_high * N(z; mu_high, std_high^2) == (1-p_high) * N(z; mu_low, std_low^2)."""
    p_h = min(max(float(p_high), 1e-4), 1.0 - 1e-4)
    lo, hi = min(float(mu_low), float(mu_high)), max(float(mu_low), float(mu_high))
    if hi - lo < 1e-6:
        return 1.0 / (1.0 + math.exp(-0.5 * (lo + hi)))
    log_prior = math.log(p_h / (1.0 - p_h))
    log_std_ratio = math.log(max(float(std_low), 1e-6) / max(float(std_high), 1e-6))

    def log_odds(z: float) -> float:
        return (
            log_prior
            + log_std_ratio
            - 0.5 * ((z - mu_high) / max(float(std_high), 1e-6)) ** 2
            + 0.5 * ((z - mu_low) / max(float(std_low), 1e-6)) ** 2
        )

    zs = [lo + (hi - lo) * i / 2000.0 for i in range(2001)]
    best_z = min(zs, key=lambda z: abs(log_odds(z)))
    return 1.0 / (1.0 + math.exp(-best_z))


def unpatchify_flux2_latents(z128: torch.Tensor) -> torch.Tensor:
    b, c, h, w = z128.shape
    return z128.view(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)


@torch.no_grad()
def run_validation(raw_model: LatentMoEHDM, ema_sd, te, tokenizer, val_prompts, args, out_dir: Path, step: int, device, amp_dtype, ctx_dim: int, hf_token, wandb_run=None):
    raw_model.eval()
    backup_sd = None
    if ema_sd is not None and step >= args.ema_start_step:
        backup_sd = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
        raw_model.load_state_dict({k: v.to(device=device) for k, v in ema_sd.items()}, strict=False)

    use_dual_val = bool(
        getattr(args, "dual_schedule", False)
        and getattr(args, "top_k_high", args.top_k) > args.top_k
        and not args.dense
        and args.num_routed_experts > 0
    )
    n_high_m = max(1, min(args.grad_accum - 1, int(getattr(args, "dual_high_micros", args.grad_accum // 2)))) if args.grad_accum > 1 else 1
    val_t_split = (
        float(args.dual_t_split)
        if getattr(args, "dual_t_split", 0.0) > 0.0
        else compute_dual_t_split(args.ln_mean, args.ln_std, args.ln_mean_high, args.ln_std_high, p_high=n_high_m / float(args.grad_accum))
    )
    req_tag = getattr(args, "wds_required_tag", "").strip()
    variants: list[tuple[str, str, list[str]]] = [("", "val/grid", val_prompts)]
    if req_tag:
        variants.append((f"_{req_tag}", f"val/grid_{req_tag}", [f"{p}, {req_tag}" for p in val_prompts]))

    dual_msg = f", dual_k={args.top_k_high}->{args.top_k}@t={val_t_split:.3f}" if use_dual_val else ""
    var_msg = f", 2 variants (base + {req_tag})" if req_tag else ""
    print(f"[val] Step {step}: generating {len(val_prompts)} images ({args.val_steps} Euler steps, CFG={args.val_cfg}{dual_msg}{var_msg})...", flush=True)
    t0 = time.time()
    n = len(val_prompts)
    lh = lw = args.crop_lat_size
    pos_map = make_axial_pos(lh, lw, dtype=amp_dtype, device=device).unsqueeze(0).expand(n, -1, -1)
    log_ar = torch.zeros((n, 1), device=device, dtype=torch.float32)

    gen = torch.Generator(device=device).manual_seed(args.seed)
    z_init = torch.randn((n, 128, lh, lw), device=device, dtype=torch.float32, generator=gen)
    s_val = float(args.val_shift)

    z_variants: list[tuple[str, str, torch.Tensor]] = []
    for suffix, wb_key, prompts_v in variants:
        ctx_both = encode_hdm_text(tokenizer, te, prompts_v + [VAL_NEG_PROMPT] * n, device, amp_dtype, args.max_txt_len, ctx_dim)
        z = z_init.clone()
        if args.val_sampler == "look_ahead":
            ctx_pos, ctx_neg = ctx_both.chunk(2, dim=0)
            z = sample_look_ahead(
                raw_model, z, ctx_pos, ctx_neg, pos_map, log_ar,
                steps=max(1, args.val_steps // 2), cfg=args.val_cfg, shift=s_val,
                percentile=args.pf_percentile, alpha=args.pf_alpha, amp_dtype=amp_dtype,
            )
        elif args.val_sampler == "dual_loop":
            ctx_pos, ctx_neg = ctx_both.chunk(2, dim=0)
            inner = max(1, int(args.pf_inner_steps))
            outer = max(1, args.val_steps // inner)
            z = sample_dual_loop(
                raw_model, z, ctx_pos, ctx_neg, pos_map, log_ar,
                outer_steps=outer, inner_steps=inner, cfg=args.val_cfg, shift=s_val,
                percentile=args.pf_percentile, amp_dtype=amp_dtype,
            )
        else:
            u_grid = torch.linspace(1.0, 0.0, args.val_steps + 1, device=device, dtype=torch.float32)
            sigmas = (s_val * u_grid) / (1.0 + (s_val - 1.0) * u_grid) if s_val != 1.0 else u_grid
            for i in range(args.val_steps):
                t_val = float(sigmas[i].item())
                dt = float((sigmas[i] - sigmas[i + 1]).item())
                step_k = int(args.top_k_high) if (use_dual_val and t_val >= val_t_split) else int(args.top_k)
                t_vec = torch.full((2 * n,), t_val, device=device, dtype=torch.float32)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    v_both = raw_model(
                        z.to(amp_dtype).repeat(2, 1, 1, 1),
                        t_vec,
                        ctx=ctx_both,
                        pos_map=pos_map.repeat(2, 1, 1),
                        addon_info=log_ar.repeat(2, 1),
                        top_k=step_k,
                    ).float()
                v_pos, v_neg = v_both.chunk(2, dim=0)
                z = z - dt * (v_neg + args.val_cfg * (v_pos - v_neg))
        z_variants.append((suffix, wb_key, z))

    if backup_sd is not None:
        raw_model.load_state_dict(backup_sd, strict=False)
        del backup_sd

    vae = AutoencoderKLFlux2.from_pretrained(args.flux2_repo, subfolder="vae", torch_dtype=amp_dtype, token=hf_token).to(device).eval()
    bn_mean = vae.bn.running_mean.to(device=device, dtype=torch.float32).view(1, 128, 1, 1)
    bn_std = torch.sqrt(vae.bn.running_var.to(device=device, dtype=torch.float32).view(1, 128, 1, 1) + float(vae.config.batch_norm_eps))
    val_dir = out_dir / "val"
    val_dir.mkdir(parents=True, exist_ok=True)
    wb_imgs = {}
    saved_paths = []
    for suffix, wb_key, z in z_variants:
        z32 = unpatchify_flux2_latents(z * bn_std + bn_mean).to(amp_dtype)
        pils = []
        for i in range(n):
            dec = (vae.decode(z32[i : i + 1]).sample.float() / 2.0 + 0.5).clamp(0.0, 1.0)
            pils.append(Image.fromarray((dec[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype("uint8")))
        w, h = pils[0].size
        cols = 4
        rows = math.ceil(len(pils) / cols)
        grid = Image.new("RGB", (cols * w, rows * h))
        for i, im in enumerate(pils):
            r, c = divmod(i, cols)
            grid.paste(im, (c * w, r * h))
        gp = val_dir / f"val_step_{step:07d}{suffix}.png"
        grid.save(gp)
        saved_paths.append(gp.name)
        if wandb_run is not None:
            import wandb

            wb_imgs[wb_key] = wandb.Image(grid, caption=f"step {step}{suffix}")

    del vae, bn_mean, bn_std, z_variants, z_init
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[val] Saved {', '.join(saved_paths)} in {time.time() - t0:.1f}s", flush=True)
    if wandb_run is not None and wb_imgs:
        wandb_run.log(wb_imgs, step=step)
    raw_model.train()


def lr_mult(step: int, warmup: int, total: int, min_ratio: float, schedule: str = "cosine") -> float:
    if warmup > 0 and step < warmup:
        return float(step + 1) / float(warmup)
    if schedule == "constant":
        return 1.0
    prog = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


_MOSS_CDF_CACHE: dict[tuple[float, float, float, float], torch.Tensor] = {}


def _get_moss_truncated_probs(mu: float, s: float, cutoff_a: float, rho: float, device: torch.device, T: int = 1000) -> torch.Tensor:
    key = (mu, s, cutoff_a, rho)
    probs = _MOSS_CDF_CACHE.get(key)
    if probs is None:
        # Exact MOSS-Image Eq. (4): F(x) = 1 - Phi((log((1-x)/x) - mu) / s)
        edges = torch.linspace(0.0, cutoff_a, T + 1, dtype=torch.float64)
        # F(0) = 0, F(x) for x in (0, 1)
        x_in = edges[1:].clamp(1e-9, 1.0 - 1e-9)
        z_arg = (torch.log((1.0 - x_in) / x_in) - mu) / s
        f_vals = torch.zeros(T + 1, dtype=torch.float64)
        f_vals[1:] = 1.0 - 0.5 * (1.0 + torch.erf(z_arg / math.sqrt(2.0)))
        fa = f_vals[-1].clamp_min(1e-12)
        p = (1.0 - rho) * (f_vals[1:] - f_vals[:-1]) / fa + (rho / float(T))
        p = (p / p.sum()).to(dtype=torch.float32)
        _MOSS_CDF_CACHE[key] = p
        probs = p
    return probs.to(device)


def sample_timesteps(
    batch_size: int,
    step: int,
    total_steps: int,
    schedule: str,
    device: torch.device,
    moss_phase: int = 0,
    ln_mean: float = 0.0,
    ln_std: float = 1.0,
) -> torch.Tensor:
    """Returns timesteps t in (0, 1] of shape [B, 1, 1, 1]."""
    if schedule != "moss":
        return torch.sigmoid(torch.randn(batch_size, 1, 1, 1, device=device) * float(ln_std) + float(ln_mean))

    frac = float(step) / float(max(1, total_steps))
    T = 1000
    if moss_phase == 0:
        if frac <= 0.4516:
            phase = 1
        elif frac <= 0.6677:
            phase = 2
        elif frac <= 0.8839:
            phase = 3
        else:
            phase = 4
    else:
        phase = moss_phase

    if phase == 1:
        # Phase 1 (Table 6: steps 1-140k/310k): shift=3, (mu=0, s=1), full-noise override=0.01
        u = torch.sigmoid(torch.randn(batch_size, device=device))
        k = torch.clamp((u * T).floor().long(), 0, T - 1)
        u_grid = 1.0 - k.float() / float(T)  # descending grid in (0, 1]
        t = (3.0 * u_grid) / (1.0 + 2.0 * u_grid)
        override = torch.rand(batch_size, device=device) < 0.01
        t = torch.where(override, torch.ones_like(t), t)
    elif phase == 2:
        # Phase 2 (140k-207k/310k): shift=1, (mu=-1.45, s=1.05), S=1-sigmoid(Z), full-noise override=0.01
        z = torch.randn(batch_size, device=device) * 1.05 - 1.45
        t = (1.0 - torch.sigmoid(z)).clamp(1.0 / T, 1.0)
        override = torch.rand(batch_size, device=device) < 0.01
        t = torch.where(override, torch.ones_like(t), t)
    elif phase == 3:
        # Phase 3 (207k-274k/310k): shift=1, (mu=-1.45, s=1.05), cutoff=0.95, rho=0
        probs = _get_moss_truncated_probs(-1.45, 1.05, 0.95, 0.0, device, T=T)
        idx = torch.multinomial(probs, batch_size, replacement=True)
        t = (idx.float() + 1.0) / float(T)
    else:
        # Phase 4 (274k-310k/310k): shift=1, (mu=-1.09, s=0.95), cutoff=0.95, rho=0.01
        probs = _get_moss_truncated_probs(-1.09, 0.95, 0.95, 0.01, device, T=T)
        idx = torch.multinomial(probs, batch_size, replacement=True)
        t = (idx.float() + 1.0) / float(T)
    return t.view(batch_size, 1, 1, 1)


def save_checkpoint(raw_model: LatentMoEHDM, ema_sd, out_dir: Path, step: int, save_dtype, keep_last_n: int):
    raw_sd = cast_state_dict_floating(
        {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v.detach().cpu() for k, v in raw_model.state_dict().items()},
        save_dtype,
    )
    sp = out_dir / f"hdm_moe_step_{step:07d}.safetensors"
    lp = out_dir / "hdm_moe_latest.safetensors"
    atomic_save_safetensors(raw_sd, sp)
    atomic_save_safetensors(raw_sd, lp)
    meta = json.dumps({"step": int(step), "time": time.time()}, indent=2)
    sp.with_suffix(".json").write_text(meta, encoding="utf-8")
    lp.with_suffix(".json").write_text(meta, encoding="utf-8")
    if ema_sd is not None:
        atomic_save_safetensors(cast_state_dict_floating(ema_sd, save_dtype), out_dir / "hdm_moe_ema_latest.safetensors")
    removed = prune_old_checkpoints(out_dir, keep_last_n=keep_last_n, prefix="hdm_moe_step_")
    for rp in removed:
        (out_dir / rp).with_suffix(".json").unlink(missing_ok=True)
    print(f"[ckpt] Saved {sp.name} (pruned {len(removed)} old)", flush=True)


def main():
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_ddp = world_size > 1
    if is_ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    save_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.save_dtype]
    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = args.hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)

    # 1. Load 3-scale Qwen3-0.6B TE
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    tokenizer = AutoTokenizer.from_pretrained(args.te_repo, token=hf_token)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    qwen = AutoModel.from_pretrained(args.te_repo, torch_dtype=amp_dtype, token=hf_token).to(device).eval()
    qwen.requires_grad_(False)
    te_layers = parse_te_layers(args.te_layers, int(qwen.config.num_hidden_layers))
    te = MultiLayerTextEncoder(qwen, te_layers).to(device).eval()
    ctx_dim = int(qwen.config.hidden_size) * len(te_layers)

    # 2. Build LatentMoE-HDM (or Dense DiT-HDM when --dense / --num_routed_experts 0)
    n_routed = 0 if args.dense else int(args.num_routed_experts)
    cfg = LatentMoEConfig(
        num_layers=args.num_layers,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        shared_ffn_dim=args.shared_ffn_dim,
        num_routed_experts=n_routed,
        text_in_dim=ctx_dim,
        vae_channels=128,
        patch_size=1,
        top_k=args.top_k,
        tread_rate=args.tread_rate,
        tread_start=args.tread_start,
        tread_end=args.tread_end,
        use_logit_qb=args.logit_qb,
        qb_low_mult=args.qb_low_mult,
        qb_high_mult=args.qb_high_mult,
        qb_alpha=args.qb_alpha,
        fp8_moe=args.fp8_moe,
        edm2_mp=args.edm2_mp,
        use_res_cnn=args.use_res_cnn,
        res_cnn_dim=args.res_cnn_dim,
        use_patch_forcing=args.patch_forcing,
    )
    raw_model = LatentMoEHDM(cfg).to(device)
    raw_model.set_grad_ckpt(args.grad_ckpt)

    start_step = 0
    resume_file = args.resume or (str(out_dir / "hdm_moe_latest.safetensors") if args.auto_resume and (out_dir / "hdm_moe_latest.safetensors").is_file() else "")
    if resume_file and Path(resume_file).is_file():
        sd = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in load_file(resume_file, device="cpu").items()}
        allow_missing_prefixes = []
        if args.use_res_cnn and not any(k.startswith("res_cnn.") for k in sd):
            allow_missing_prefixes.append("res_cnn.")
        if args.patch_forcing and not any(k.startswith("logvar_head.") for k in sd):
            allow_missing_prefixes.append("logvar_head.")
        if allow_missing_prefixes:
            res_load = raw_model.load_state_dict(sd, strict=False)
            assert not res_load.unexpected_keys, f"Unexpected keys: {res_load.unexpected_keys}"
            assert all(any(k.startswith(pref) for pref in allow_missing_prefixes) for k in res_load.missing_keys), (
                f"Unexpected missing keys: {res_load.missing_keys}"
            )
            if rank == 0:
                print(f"[init] Hot-swapped zero-init modules {allow_missing_prefixes} onto {resume_file}", flush=True)
        else:
            raw_model.load_state_dict(sd, strict=True)
        mp = Path(resume_file).with_suffix(".json")
        if mp.is_file() and not args.reset_step:
            start_step = int(json.loads(mp.read_text(encoding="utf-8")).get("step", 0))
        if rank == 0:
            print(f"[init] Resumed LatentMoE-HDM from {resume_file} (step={start_step}, reset_step={args.reset_step})", flush=True)
        if args.reset_expert_bias:
            raw_model.reset_expert_biases()
            if rank == 0:
                print("[init] Reset expert_bias buffers to 0.0 for Logit-QB hot-switch", flush=True)

    # Store 2.72B routed expert weights natively in BF16 (zero forward casts for F.grouped_mm, saves ~11GB VRAM)
    if device.type == "cuda":
        raw_model.cast_experts_dtype(amp_dtype)
    if args.edm2_mp:
        raw_model.normalize_edm2_weights()
        if rank == 0:
            print("[edm2] Enabled magnitude-preserving mode (input/post RMSNorm, mp_sum, mp_silu, forced weight norm, muon_wd=0)", flush=True)

    if args.compile and device.type == "cuda":
        global _zeropower_via_newtonschulz5, _apply_normuon_scaling
        if args.act_mem_budget < 1.0:
            _ = torch._dynamo
            import torch._functorch.config as _ft_cfg

            _ft_cfg.activation_memory_budget = float(args.act_mem_budget)
        cmode = args.compile_mode
        raw_model.compile_blocks(mode=cmode, dynamic=True)
        te = torch.compile(te, mode=cmode, dynamic=True)
        _zeropower_via_newtonschulz5 = torch.compile(_zeropower_via_newtonschulz5, mode="default")
        _apply_normuon_scaling = torch.compile(_apply_normuon_scaling, mode="default")
        if rank == 0:
            opt_tag = f"NorMuon(beta2={args.normuon_beta2})" if args.normuon else "Muon"
            print(f"[perf] Compiled LatentMoE blocks, Qwen3 TE (mode={cmode}, act_mem_budget={args.act_mem_budget}), and {opt_tag} Newton-Schulz with Triton", flush=True)

    if rank == 0:
        tot_p, act_p = raw_model.count_params()
        print(f"[model] LatentMoE-HDM: total={tot_p/1e9:.2f}B | active={act_p/1e6:.1f}M | TE={te_layers}", flush=True)

    model = DDP(raw_model, device_ids=[local_rank]) if is_ddp else raw_model

    # 3. Hybrid Muon + AdamW Optimizers
    opts = build_hybrid_muon_adamw(raw_model, args)
    adamw_base_lrs = [pg["lr"] for pg in opts[-1][1].param_groups]

    ema_sd = None
    if rank == 0 and args.ema_decay > 0.0:
        ep = out_dir / "hdm_moe_ema_latest.safetensors"
        if start_step > 0 and ep.is_file():
            ema_sd = {k: v.float().cpu() for k, v in load_file(str(ep), device="cpu").items()}
        else:
            ema_sd = {k: v.detach().float().cpu().clone() for k, v in raw_model.state_dict().items() if v.is_floating_point()}

    # 4. DataLoader (tokenize inside background worker processes when txt_bucket_pool <= 1)
    vae_enc = None
    bn_mean = None
    bn_std = None
    dataset_high = None
    if args.stream_danbooru or args.stream_wds_repo:
        if args.stream_danbooru:
            if rank == 0:
                CompactDanbooruIndex.load_or_build(
                    Path(args.danbooru_index_dir),
                    danbooru_repo=args.danbooru_repo,
                    rating_filter=args.rating_filter,
                    min_score=args.min_score,
                    min_year=args.min_year,
                    hf_token=hf_token,
                )
            if is_ddp:
                dist.barrier()
        vae_tmp = AutoencoderKLFlux2.from_pretrained(args.flux2_repo, subfolder="vae", torch_dtype=amp_dtype, token=hf_token)
        if device.type == "cuda":
            from xut.modules.triton_flux2_vae import TritonFlux2VAEEncoder

            vae_enc = TritonFlux2VAEEncoder(vae_tmp, dtype=torch.float16, chunk_size=24).to(device).eval()
            del vae_tmp
            if rank == 0:
                print("[perf] Using TritonFlux2VAEEncoder (NHWC FP16, chunk=24, fused u8 conv_in + GroupNorm+SiLU + CDNA3 Conv3x3)", flush=True)
        else:
            vae_enc = vae_tmp.to(device).eval()
            vae_enc.requires_grad_(False)
            bn_mean = vae_enc.bn.running_mean.to(device=device, dtype=torch.float32).view(1, 128, 1, 1)
            bn_std = torch.sqrt(vae_enc.bn.running_var.to(device=device, dtype=torch.float32).view(1, 128, 1, 1) + float(vae_enc.config.batch_norm_eps))
        if args.stream_danbooru and args.stream_wds_repo:
            dan_ds = StreamingDanbooruDataset(
                args.danbooru_repo,
                args.danbooru_index_dir,
                crop_lat_size=args.crop_lat_size,
                tag_dropout=args.tag_dropout,
                cfg_drop_prob=args.cfg_drop_prob,
                min_score=args.min_score,
                min_year=args.min_year,
                rating_filter=args.rating_filter,
                hf_token=hf_token,
                seed=args.seed + start_step,
                fad_stats_path=args.fad_stats_path,
            )
            wds_ds = StreamingWdsDataset(
                args.stream_wds_repo,
                crop_lat_size=args.crop_lat_size,
                tag_dropout=args.tag_dropout,
                cfg_drop_prob=args.cfg_drop_prob,
                hf_token=hf_token,
                seed=args.seed + start_step + 777,
                fad_stats_path=args.fad_stats_path,
                required_tag=args.wds_required_tag,
            )
            if args.dual_split_datasets and args.dual_schedule:
                dataset = dan_ds
                dataset_high = wds_ds
                if rank == 0:
                    print(
                        f"[data] Dual-split streaming: heavy-noise (K={args.top_k_high}) <- {args.stream_wds_repo} "
                        f"(required_tag={args.wds_required_tag!r}, {len(wds_ds.shards)} shards) | "
                        f"normal-noise (K={args.top_k}) <- {args.danbooru_repo}",
                        flush=True,
                    )
            else:
                dataset = MixedStreamingDataset(dan_ds, wds_ds, secondary_prob=args.wds_mix_prob, seed=args.seed + start_step)
                if rank == 0:
                    print(
                        f"[data] Mixed streaming: {100.0 * (1.0 - args.wds_mix_prob):.0f}% {args.danbooru_repo} + "
                        f"{100.0 * args.wds_mix_prob:.0f}% {args.stream_wds_repo} "
                        f"(required_tag={args.wds_required_tag!r}, {len(wds_ds.shards)} shards)",
                        flush=True,
                    )
        elif args.stream_wds_repo:
            dataset = StreamingWdsDataset(
                args.stream_wds_repo,
                crop_lat_size=args.crop_lat_size,
                tag_dropout=args.tag_dropout,
                cfg_drop_prob=args.cfg_drop_prob,
                hf_token=hf_token,
                seed=args.seed + start_step,
                fad_stats_path=args.fad_stats_path,
                required_tag=args.wds_required_tag,
            )
        else:
            dataset = StreamingDanbooruDataset(
                args.danbooru_repo,
                args.danbooru_index_dir,
                crop_lat_size=args.crop_lat_size,
                tag_dropout=args.tag_dropout,
                cfg_drop_prob=args.cfg_drop_prob,
                min_score=args.min_score,
                min_year=args.min_year,
                rating_filter=args.rating_filter,
                hf_token=hf_token,
                seed=args.seed + start_step,
                fad_stats_path=args.fad_stats_path,
            )
    else:
        if not args.cache_dir:
            raise ValueError("Must specify --cache_dir, --stream_danbooru, or --stream_wds_repo!")
        dataset = PrecachedFlux2Dataset(args.cache_dir, crop_lat_size=args.crop_lat_size, tag_dropout=args.tag_dropout, cfg_drop_prob=args.cfg_drop_prob, seed=args.seed + start_step)

    use_worker_tok = args.txt_bucket_pool <= 1
    pad_mult = 16 if args.txt_bucket_pool > 1 else 0
    active_collate = TokenizingCollator(tokenizer, args.max_txt_len, pad_mult=pad_mult) if use_worker_tok else collate_fn
    if dataset_high is not None:
        nw_lo = max(1, args.num_workers // 2) if args.num_workers > 0 else 0
        nw_hi = max(1, args.num_workers - nw_lo) if args.num_workers > 0 else 0
        loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=nw_lo, collate_fn=active_collate, pin_memory=(device.type == "cuda"), persistent_workers=(nw_lo > 0))
        loader_high = DataLoader(dataset_high, batch_size=args.batch_size, num_workers=nw_hi, collate_fn=active_collate, pin_memory=(device.type == "cuda"), persistent_workers=(nw_hi > 0))
        data_iter = iter(loader)
        data_iter_high = iter(loader_high)
    else:
        loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=active_collate, pin_memory=(device.type == "cuda"), persistent_workers=(args.num_workers > 0))
        data_iter = iter(loader)
        data_iter_high = None
    val_prompts = load_val_prompts(args.val_prompts_file, num_prompts=args.val_num_prompts)

    wandb_run = None
    if rank == 0 and args.wandb_project:
        import wandb

        wandb_run = wandb.init(project=args.wandb_project, name=args.wandb_run_name or None, config=vars(args))

    if rank == 0 and args.val_at_step0 and start_step == 0:
        run_validation(raw_model, ema_sd, te, tokenizer, val_prompts, args, out_dir, 0, device, amp_dtype, ctx_dim, hf_token, wandb_run)
    if is_ddp:
        dist.barrier()

    # 5. Training Loop (zero per-microbatch / per-step CPU-GPU .item() sync stalls)
    model.train()
    last_val_t = time.time()
    last_save_t = time.time()
    t_log = time.time()
    loss_acc_gpu = torch.zeros((), device=device, dtype=torch.float32)
    loss_high_gpu = torch.zeros((), device=device, dtype=torch.float32)
    loss_norm_gpu = torch.zeros((), device=device, dtype=torch.float32)
    log_n = 0

    use_dual = bool(args.dual_schedule and args.top_k_high > args.top_k and n_routed > 0)
    dual_high_micros = max(1, min(args.grad_accum - 1, int(args.dual_high_micros))) if (use_dual and args.grad_accum > 1) else (1 if use_dual else 0)
    dual_norm_micros = max(1, args.grad_accum - dual_high_micros)
    if rank == 0 and use_dual:
        auto_ts = args.dual_t_split if args.dual_t_split > 0.0 else compute_dual_t_split(
            args.ln_mean, args.ln_std, args.ln_mean_high, args.ln_std_high, p_high=dual_high_micros / float(args.grad_accum)
        )
        print(
            f"[dual-schedule] Enabled: heavy={dual_high_micros}/{args.grad_accum} micros "
            f"(LN({args.ln_mean_high}, {args.ln_std_high}), top_k={args.top_k_high}, sub_bs={args.dual_high_sub_bs}) | "
            f"normal={dual_norm_micros}/{args.grad_accum} micros "
            f"(LN({args.ln_mean}, {args.ln_std}), top_k={args.top_k}, bs={args.batch_size}) | "
            f"infer t_split={auto_ts:.4f}",
            flush=True,
        )

    def _next_microbatch(queue: list, it):
        if use_worker_tok:
            return next(it)
        if not queue:
            zs_l, pms_l, ars_l, caps_l = [], [], [], []
            for _ in range(args.txt_bucket_pool):
                zb, pmb, arb, cb = next(it)
                zs_l.append(zb)
                pms_l.append(pmb)
                ars_l.append(arb)
                caps_l.extend(cb)
            z_all = torch.cat(zs_l, dim=0)
            pm_all = torch.cat(pms_l, dim=0)
            ar_all = torch.cat(ars_l, dim=0)
            order = sorted(range(len(caps_l)), key=lambda i: len(caps_l[i]))
            bs = args.batch_size
            buckets = []
            for s in range(0, len(order), bs):
                idx = order[s : s + bs]
                idx_t = torch.tensor(idx, dtype=torch.long)
                buckets.append((z_all[idx_t], pm_all[idx_t], ar_all[idx_t], [caps_l[i] for i in idx]))
            random.shuffle(buckets)
            queue.extend(buckets)
        return queue.pop()

    mb_queue: list = []
    mb_queue_high: list = []
    inv_ga = 1.0 / float(args.grad_accum)
    base_muon_wd = 0.0 if args.edm2_mp else float(args.muon_wd)

    for step in range(start_step + 1, args.steps + 1):
        is_log_step = (step % args.log_every == 0) or (step == start_step + 1) or (step == args.steps)
        mult = lr_mult(step - 1, args.warmup_steps, args.steps, args.min_lr_ratio, args.lr_schedule)
        wd_mult = (
            max(0.0, 1.0 - float((step - 1) - start_step) / float(args.muon_wd_decay_steps))
            if args.muon_wd_decay_steps > 0
            else 1.0
        )
        cur_muon_wd = base_muon_wd * wd_mult
        for name, opt, base_lr in opts:
            if base_lr is not None:
                for pg in opt.param_groups:
                    pg["lr"] = base_lr * mult
                    if args.muon_wd_decay_steps > 0:
                        pg["weight_decay"] = cur_muon_wd
            else:
                for pg, blr in zip(opt.param_groups, adamw_base_lrs):
                    pg["lr"] = blr * mult
            opt.zero_grad(set_to_none=True)

        for micro in range(args.grad_accum):
            is_high = bool(use_dual and (micro < dual_high_micros) and (not args.patch_forcing))
            batch_item = _next_microbatch(mb_queue_high, data_iter_high) if (is_high and data_iter_high is not None) else _next_microbatch(mb_queue, data_iter)
            if use_worker_tok:
                z0, pos_map, log_ar, input_ids, attention_mask, non_empty_idx = batch_item
                if vae_enc is not None:
                    if bn_mean is None:
                        z0 = vae_enc(z0.to(device, non_blocking=True))
                    else:
                        with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                            x_px = z0.to(device, dtype=amp_dtype, non_blocking=True).mul_(1.0 / 127.5).sub_(1.0)
                            z32 = vae_enc.encode(x_px).latent_dist.mode()
                        z0 = (patchify_flux2_latents(z32.float()) - bn_mean) / bn_std
                else:
                    z0 = z0.to(device, dtype=torch.float32, non_blocking=True)
                pos_map = pos_map.to(device, non_blocking=True)
                log_ar = log_ar.to(device, non_blocking=True)
                ctx = encode_hdm_tokens(pad_token_id, te, z0.size(0), input_ids, attention_mask, non_empty_idx, device, amp_dtype, ctx_dim)
            else:
                z0, pos_map, log_ar, caps = batch_item
                if vae_enc is not None:
                    if bn_mean is None:
                        z0 = vae_enc(z0.to(device, non_blocking=True))
                    else:
                        with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                            x_px = z0.to(device, dtype=amp_dtype, non_blocking=True).mul_(1.0 / 127.5).sub_(1.0)
                            z32 = vae_enc.encode(x_px).latent_dist.mode()
                        z0 = (patchify_flux2_latents(z32.float()) - bn_mean) / bn_std
                else:
                    z0 = z0.to(device, dtype=torch.float32, non_blocking=True)
                pos_map = pos_map.to(device, non_blocking=True)
                log_ar = log_ar.to(device, non_blocking=True)
                ctx = encode_hdm_text(tokenizer, te, caps, device, amp_dtype, args.max_txt_len, ctx_dim, pad_mult=pad_mult)

            cur_k = int(args.top_k_high) if is_high else int(args.top_k)
            cur_ln_mean = float(args.ln_mean_high) if is_high else float(args.ln_mean)
            cur_ln_std = float(args.ln_std_high) if is_high else float(args.ln_std)

            noise = torch.randn_like(z0)
            if args.patch_forcing:
                t_pf_max_ov = None
                if args.pf_use_moss_tmax:
                    t_moss = sample_timesteps(
                        z0.size(0), step, args.steps, args.timestep_schedule, device,
                        moss_phase=args.moss_phase, ln_mean=cur_ln_mean, ln_std=cur_ln_std,
                    )
                    t_pf_max_ov = 1.0 - t_moss.view(-1)
                t = sample_ltg_timesteps(
                    z0.size(0), z0.size(2), z0.size(3), device,
                    loc=args.pf_ltg_loc, scale=args.pf_ltg_scale, std=args.pf_ltg_std,
                    t_pf_max_override=t_pf_max_ov,
                )
            else:
                t = sample_timesteps(
                    z0.size(0),
                    step,
                    args.steps,
                    "logit_normal" if is_high else args.timestep_schedule,
                    device,
                    moss_phase=args.moss_phase,
                    ln_mean=cur_ln_mean,
                    ln_std=cur_ln_std,
                )
            z_t = (1.0 - t) * z0 + t * noise
            v_target = noise - z0

            b_full = z0.size(0)
            sub_bs = min(b_full, int(args.dual_high_sub_bs)) if (is_high and args.dual_high_sub_bs > 0) else b_full
            for s0 in range(0, b_full, sub_bs):
                s1 = min(b_full, s0 + sub_bs)
                frac_sub = float(s1 - s0) / float(b_full)
                slice_weight = inv_ga * frac_sub
                is_last_sub = (micro == args.grad_accum - 1) and (s1 == b_full)
                sync_ctx = model.no_sync() if (is_ddp and not is_last_sub) else torch.enable_grad()

                zt_s = z_t[s0:s1]
                vt_s = v_target[s0:s1]
                t_s = t[s0:s1]
                ctx_s = ctx[s0:s1]
                pm_s = pos_map[s0:s1]
                lar_s = log_ar[s0:s1]

                with sync_ctx:
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                        if args.patch_forcing:
                            v_pred, logvar = model(
                                zt_s.to(amp_dtype), t_s.squeeze(1), ctx=ctx_s, pos_map=pm_s, addon_info=lar_s,
                                return_logvar=True, top_k=cur_k,
                            )
                            fm_loss = F.mse_loss(v_pred.float(), vt_s)
                            nll_loss = patch_forcing_nll_loss(v_pred, vt_s, logvar)
                            loss = fm_loss + float(args.pf_nll_weight) * nll_loss
                        else:
                            v_pred = model(
                                zt_s.to(amp_dtype), t_s.view(-1), ctx=ctx_s, pos_map=pm_s, addon_info=lar_s,
                                top_k=cur_k,
                            )
                            loss = F.mse_loss(v_pred.float(), vt_s)
                    (loss * slice_weight).backward()

                det_l = fm_loss.detach() if args.patch_forcing else loss.detach()
                loss_acc_gpu.add_(det_l * slice_weight)
                if use_dual:
                    if is_high:
                        loss_high_gpu.add_(det_l * (frac_sub / float(dual_high_micros)))
                    else:
                        loss_norm_gpu.add_(det_l * (frac_sub / float(dual_norm_micros)))

        gn_t = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        for _, opt, _ in opts:
            opt.step()
        if args.edm2_mp:
            raw_model.normalize_edm2_weights()

        # Aux-loss-free expert_bias update (decay gamma to 0 during final 10% of training)
        gamma = args.bias_gamma if step < int(0.9 * args.steps) else args.bias_gamma * max(0.0, 1.0 - (step - 0.9 * args.steps) / (0.1 * args.steps))
        moe_stats = raw_model.update_expert_biases(gamma=gamma, distributed=is_ddp, log_stats=is_log_step)

        if rank == 0 and ema_sd is not None and step >= args.ema_start_step:
            for k, v in raw_model.state_dict().items():
                if k in ema_sd and v.is_floating_point():
                    ema_sd[k].mul_(args.ema_decay).add_(v.detach().float().cpu(), alpha=1.0 - args.ema_decay)

        log_n += 1

        if rank == 0 and is_log_step:
            dt = max(1e-3, time.time() - t_log)
            sps = log_n / dt
            l_vec = (torch.stack([loss_acc_gpu, loss_high_gpu, loss_norm_gpu, gn_t.float()]) / torch.tensor([float(log_n), float(log_n), float(log_n), 1.0], device=device)).cpu()
            avg_l = float(l_vec[0].item())
            avg_hi = float(l_vec[1].item())
            avg_lo = float(l_vec[2].item())
            gn = float(l_vec[3].item())
            peak_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
            m2m = moe_stats.get("moe/max_to_mean_load", 0.0)
            dead = moe_stats.get("moe/dead_experts_avg", 0.0)
            dual_str = f" (k{args.top_k_high}={avg_hi:.4f}, k{args.top_k}={avg_lo:.4f})" if use_dual else ""
            print(
                f"[HDM-MoE {step:07d}/{args.steps}] loss={avg_l:.4f}{dual_str} | gn={gn:.2f} | "
                f"m2m={m2m:.2f} | dead={dead:.1f} | lr_m={mult:.3f} | {sps:.2f} st/s | peak={peak_gb:.1f}GB",
                flush=True,
            )
            if wandb_run is not None:
                wb_payload = {"train/loss": avg_l, "train/gn": gn, "train/lr_mult": mult, **moe_stats}
                if use_dual:
                    wb_payload["train/loss_high"] = avg_hi
                    wb_payload["train/loss_normal"] = avg_lo
                wandb_run.log(wb_payload, step=step)
            loss_acc_gpu.zero_()
            loss_high_gpu.zero_()
            loss_norm_gpu.zero_()
            log_n = 0
            t_log = time.time()
        elif is_log_step:
            loss_acc_gpu.zero_()
            loss_high_gpu.zero_()
            loss_norm_gpu.zero_()
            log_n = 0

        if is_log_step:
            now = time.time()
            do_val = 1 if (rank == 0 and args.val_every_mins > 0 and (now - last_val_t) >= args.val_every_mins * 60.0) else 0
            do_save = 1 if (rank == 0 and args.save_every_mins > 0 and (now - last_save_t) >= args.save_every_mins * 60.0) else 0
            if is_ddp:
                flags = torch.tensor([do_val, do_save], device=device, dtype=torch.int32)
                dist.broadcast(flags, src=0)
                do_val, do_save = int(flags[0].item()), int(flags[1].item())

            if do_save:
                if rank == 0:
                    save_checkpoint(raw_model, ema_sd, out_dir, step, save_dtype, args.keep_last_n)
                    last_save_t = time.time()
                if is_ddp:
                    dist.barrier()
            if do_val:
                if rank == 0:
                    run_validation(raw_model, ema_sd, te, tokenizer, val_prompts, args, out_dir, step, device, amp_dtype, ctx_dim, hf_token, wandb_run)
                    last_val_t = time.time()
                if is_ddp:
                    dist.barrier()

    if rank == 0:
        save_checkpoint(raw_model, ema_sd, out_dir, args.steps, save_dtype, args.keep_last_n)
        if wandb_run is not None:
            wandb_run.finish()
    if is_ddp:
        dist.destroy_process_group()
    gc.collect()


if __name__ == "__main__":
    main()
