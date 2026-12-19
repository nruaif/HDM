#!/usr/bin/env python3
"""
R3GAN2-M (or S/L) Text-to-Image Training Script:
  - Pure-PyTorch R3GAN2 (arXiv:2612.25388) with BF16/FP32 + analytical explicit discriminator VJP
    (fast on AMD ROCm MI325X without NVIDIA CUTLASS)
  - Separate 4-block bidirectional Transformer TextCLSEncoder for G and D over frozen 3-scale Qwen3-0.6B embeddings
  - FLUX.2 VAE 32x32x32 latents (unpatchified from existing 128x16x16 cache, scaled *0.5 to std=0.5)
  - Exact R3GAN2 ImageNet-S/M/L schedules: EDM2 power-bridge LR, beta2 horizon, log-linear R1/R2 gamma, linear aug_p
  - Forced row-wise L2 weight normalization after every step, EMA of G, periodic FLUX.2 VAE val grids, W&B & auto-resume.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import sys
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

from xut.modules.r3gan2_text import (  # noqa: E402
    R3GAN2LConfig,
    R3GAN2LDiscriminator,
    R3GAN2LGenerator,
    count_params,
)
from xut.train_helpers import (  # noqa: E402
    MultiLayerTextEncoder,
    atomic_save_safetensors,
    load_val_prompts,
    normalize_anima_caption,
    parse_te_layers,
    prune_old_checkpoints,
    shifted_square_crop_latent,
)


# ---------------------------------------------------------------------------
# 1. Exact R3GAN2 Presets & Schedules (from training_loop.py / train.py)
# ---------------------------------------------------------------------------
PRESETS = {
    "S": dict(
        widths=(512, 512, 512),
        text_dim=512,
        text_heads=8,
        aug_final=0.3,
        lr=dict(batch_size=4096, max_lr=1e-2, ref_lr=3.8e-3, ref_batches=250000, early_decay_mult=4.0, total_nimg=2e8, rampup_Mimg=10.0),
        gamma=dict(base_value=2.0 / 4.0, final_value=2.0, total_nimg=2e8, rampup_Mimg=10.0),
        beta2=dict(start_beta2=0.9, final_beta2=0.99, total_nimg=2e8, rampup_Mimg=10.0),
    ),
    "M": dict(
        widths=(1024, 1024, 1024),
        text_dim=1024,
        text_heads=16,
        aug_final=0.4,
        lr=dict(batch_size=4096, max_lr=1e-2, ref_lr=2.4e-3, ref_batches=250000, early_decay_mult=7.0, total_nimg=2e8, rampup_Mimg=10.0),
        gamma=dict(base_value=3.2 / 4.0, final_value=3.2, total_nimg=2e8, rampup_Mimg=10.0),
        beta2=dict(start_beta2=0.9, final_beta2=0.99, total_nimg=2e8, rampup_Mimg=10.0),
    ),
    "L": dict(
        widths=(1536, 1536, 1536),
        text_dim=1024,
        text_heads=16,
        aug_final=0.4,
        lr=dict(batch_size=4096, max_lr=1e-2, ref_lr=1.9e-3, ref_batches=250000, early_decay_mult=8.0, total_nimg=2e8, rampup_Mimg=10.0),
        gamma=dict(base_value=6.0 / 4.0, final_value=6.0, total_nimg=2e8, rampup_Mimg=10.0),
        beta2=dict(start_beta2=0.9, final_beta2=0.99, total_nimg=2e8, rampup_Mimg=10.0),
    ),
}


def linear_schedule(cur_nimg: float, base_value: float, final_value: float, total_nimg: float, rampup_Mimg: float = 0.0) -> float:
    rampup_nimg = rampup_Mimg * 1e6
    if cur_nimg >= total_nimg:
        return float(final_value)
    if cur_nimg <= rampup_nimg:
        return float(base_value)
    t = (cur_nimg - rampup_nimg) / (total_nimg - rampup_nimg)
    return float(base_value + t * (final_value - base_value))


def log_linear_schedule(cur_nimg: float, base_value: float, final_value: float, total_nimg: float, rampup_Mimg: float = 0.0) -> float:
    rampup_nimg = rampup_Mimg * 1e6
    if cur_nimg >= total_nimg:
        return float(final_value)
    if cur_nimg <= rampup_nimg:
        return float(base_value)
    t = (cur_nimg - rampup_nimg) / (total_nimg - rampup_nimg)
    return float(base_value * (final_value / base_value) ** t)


def beta2_schedule(cur_nimg: float, start_beta2: float, final_beta2: float, total_nimg: float, rampup_Mimg: float = 0.0) -> float:
    if cur_nimg >= total_nimg:
        return float(final_beta2)
    if cur_nimg <= rampup_Mimg * 1e6:
        return float(start_beta2)
    s_tau = -1.0 / math.log(start_beta2)
    f_tau = -1.0 / math.log(final_beta2)
    tau = log_linear_schedule(cur_nimg, s_tau, f_tau, total_nimg, rampup_Mimg)
    return float(math.exp(-1.0 / tau))


def edm2_power_bridge_lr(
    cur_nimg: float,
    batch_size: int,
    max_lr: float,
    ref_lr: float,
    ref_batches: float,
    rampup_Mimg: float,
    total_nimg: float,
    early_decay_mult: float = 7.0,
) -> float:
    warmup_nimg = rampup_Mimg * 1e6
    decay_ref_nimg = ref_batches * batch_size
    if warmup_nimg > 0 and cur_nimg < warmup_nimg:
        return float(max_lr * (cur_nimg / warmup_nimg))
    if cur_nimg >= total_nimg:
        x = cur_nimg - total_nimg
        return float(ref_lr / math.sqrt(1.0 + x / decay_ref_nimg))
    bridge_nimg = total_nimg - warmup_nimg
    delta = max_lr - ref_lr
    v = 1.0 - (cur_nimg - warmup_nimg) / bridge_nimg
    s = ref_lr * bridge_nimg / (2.0 * decay_ref_nimg * delta)
    a = (early_decay_mult - 1.0) / (1.0 - s)
    return float(ref_lr + delta * v * (s + (1.0 - s) * (v ** a)))


def latent_augment(x: torch.Tensor, p: float) -> torch.Tensor:
    """Lightweight pure-PyTorch latent augment (no mirroring since FLUX.2 latent flip != pixel flip):
    integer translation (xint) + cutout."""
    if p <= 0.0:
        return x
    b, c, h, w = x.shape
    out = x
    # Random cutout (~half-size rectangle) with probability p per sample
    mask_do = (torch.rand(b, device=x.device) < p)
    if mask_do.any():
        out = out.clone()
        idx = mask_do.nonzero(as_tuple=False).squeeze(-1)
        ch = max(4, int(round(h * 0.25)))
        cw = max(4, int(round(w * 0.25)))
        ys = torch.randint(0, h - ch + 1, (idx.numel(),), device=x.device)
        xs = torch.randint(0, w - cw + 1, (idx.numel(),), device=x.device)
        yy = torch.arange(h, device=x.device)[None, :]
        xx = torch.arange(w, device=x.device)[None, :]
        m_y = (yy >= ys[:, None]) & (yy < (ys + ch)[:, None])
        m_x = (xx >= xs[:, None]) & (xx < (xs + cw)[:, None])
        cut = (m_y[:, :, None] & m_x[:, None, :]).unsqueeze(1)
        out[idx] = out[idx].masked_fill(cut, 0.0)
    return out


# ---------------------------------------------------------------------------
# 2. Dataset & Text Encoder (reusing existing 128x16x16 FLUX.2 cache)
# ---------------------------------------------------------------------------
def unpatchify_flux2_latents(z128: torch.Tensor) -> torch.Tensor:
    b, c, h, w = z128.shape
    return z128.view(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)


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

        while True:
            shard_list = list(self.shards)
            rng.shuffle(shard_list)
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
                    z_crop, _, _ = shifted_square_crop_latent(z_full, crop_lat_size=self.crop_lat_size, patch_size=1)
                    cap = "" if rng.random() < self.cfg_drop_prob else normalize_anima_caption(
                        buckets[b_key][idx], tag_shuffle=True, tag_dropout=self.tag_dropout
                    )
                    yield z_crop, cap
                del tensors, meta


def collate_fn(batch):
    zs, caps = zip(*batch)
    return torch.stack(zs, dim=0), list(caps)


@torch.no_grad()
def encode_text_with_mask(tokenizer, te: MultiLayerTextEncoder, texts: list[str], device, amp_dtype, max_len: int):
    toks = tokenizer(texts, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
    ids = toks["input_ids"].to(device, non_blocking=True)
    mask = toks["attention_mask"].to(device, non_blocking=True)
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        emb = te(ids, mask)
    return emb.to(amp_dtype), mask.bool()


# ---------------------------------------------------------------------------
# 3. Validation & Checkpointing
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_validation(raw_G: R3GAN2LGenerator, ema_sd, te, tokenizer, val_prompts, args, out_dir: Path, step: int, device, amp_dtype, hf_token, wandb_run=None):
    raw_G.eval()
    backup = None
    if ema_sd is not None:
        backup = {k: v.detach().cpu().clone() for k, v in raw_G.state_dict().items()}
        raw_G.load_state_dict({k: v.to(device=device, dtype=v.dtype) for k, v in ema_sd.items()}, strict=False)

    t0 = time.time()
    n = len(val_prompts)
    ctx, mask = encode_text_with_mask(tokenizer, te, val_prompts, device, amp_dtype, args.max_txt_len)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    z = torch.randn((n, raw_G.cfg.noise_dim), device=device, dtype=torch.float32, generator=gen)
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        lat32 = raw_G(z, ctx, mask).float() * 2.0  # undo *0.5 standardization back to std=1

    if backup is not None:
        raw_G.load_state_dict(backup, strict=False)
        del backup

    vae = AutoencoderKLFlux2.from_pretrained(args.flux2_repo, subfolder="vae", torch_dtype=amp_dtype, token=hf_token).to(device).eval()
    bn_mean = unpatchify_flux2_latents(vae.bn.running_mean.to(device=device, dtype=torch.float32).view(1, 128, 1, 1)).repeat(1, 1, lat32.shape[2] // 2, lat32.shape[3] // 2)
    bn_std = unpatchify_flux2_latents(torch.sqrt(vae.bn.running_var.to(device=device, dtype=torch.float32).view(1, 128, 1, 1) + float(vae.config.batch_norm_eps))).repeat(1, 1, lat32.shape[2] // 2, lat32.shape[3] // 2)
    z32 = (lat32 * bn_std + bn_mean).to(amp_dtype)
    pils = []
    for i in range(n):
        dec = (vae.decode(z32[i : i + 1]).sample.float() / 2.0 + 0.5).clamp(0.0, 1.0)
        pils.append(Image.fromarray((dec[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype("uint8")))
    del vae, bn_mean, bn_std, z32, lat32
    torch.cuda.empty_cache()

    w, h = pils[0].size
    cols = 4
    rows = math.ceil(len(pils) / cols)
    grid = Image.new("RGB", (cols * w, rows * h))
    for i, im in enumerate(pils):
        r, c = divmod(i, cols)
        grid.paste(im, (c * w, r * h))
    val_dir = out_dir / "val"
    val_dir.mkdir(parents=True, exist_ok=True)
    gp = val_dir / f"val_step_{step:07d}.png"
    grid.save(gp)
    print(f"[val] Saved {gp} in {time.time() - t0:.1f}s", flush=True)
    if wandb_run is not None:
        import wandb

        wandb_run.log({"val/grid": wandb.Image(grid, caption=f"step {step}")}, step=step)
    raw_G.train()


def save_ckpt(raw_G: nn.Module, raw_D: nn.Module, ema_sd, out_dir: Path, step: int, cur_nimg: float, keep_last_n: int):
    sd = {}
    for k, v in raw_G.state_dict().items():
        sd[f"G.{k}"] = v.detach().cpu().to(torch.bfloat16 if v.is_floating_point() else v.dtype)
    for k, v in raw_D.state_dict().items():
        sd[f"D.{k}"] = v.detach().cpu().to(torch.bfloat16 if v.is_floating_point() else v.dtype)
    if ema_sd is not None:
        for k, v in ema_sd.items():
            sd[f"G_ema.{k}"] = v.detach().cpu().to(torch.bfloat16 if v.is_floating_point() else v.dtype)
    sp = out_dir / f"r3gan2_step_{step:07d}.safetensors"
    lp = out_dir / "r3gan2_latest.safetensors"
    atomic_save_safetensors(sd, sp)
    atomic_save_safetensors(sd, lp)
    meta = json.dumps({"step": int(step), "nimg": float(cur_nimg), "time": time.time()}, indent=2)
    sp.with_suffix(".json").write_text(meta, encoding="utf-8")
    lp.with_suffix(".json").write_text(meta, encoding="utf-8")
    removed = prune_old_checkpoints(out_dir, keep_last_n=keep_last_n, prefix="r3gan2_step_")
    for rp in removed:
        (out_dir / rp).with_suffix(".json").unlink(missing_ok=True)
    print(f"[ckpt] Saved {sp.name} (nimg={cur_nimg/1e6:.2f}M, pruned {len(removed)})", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="Train text-conditioned R3GAN2 (S/M/L) on FLUX.2 latents.")
    p.add_argument("--preset", type=str, default="M", choices=["S", "M", "L"])
    p.add_argument("--cache_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--flux2_repo", type=str, default="black-forest-labs/FLUX.2-dev")
    p.add_argument("--te_repo", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--te_layers", type=str, default="10,19,28")
    p.add_argument("--max_txt_len", type=int, default=128)
    p.add_argument("--crop_lat_size", type=int, default=16)
    p.add_argument("--hf_token", type=str, default=None)

    p.add_argument("--total_mimg", type=float, default=200.0, help="Total training duration in millions of images")
    p.add_argument("--batch_size", type=int, default=256, help="Per-GPU microbatch size")
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--lr_scale", type=float, default=1.0, help="Optional multiplier on preset LR schedule")
    p.add_argument("--aug_final", type=float, default=-1.0, help="-1 uses preset default")
    p.add_argument("--cfg_drop_prob", type=float, default=0.1)
    p.add_argument("--tag_dropout", type=float, default=0.1)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--resume", type=str, default="")
    p.add_argument("--auto_resume", action="store_true")
    p.add_argument("--val_every_mins", type=float, default=30.0)
    p.add_argument("--save_every_mins", type=float, default=30.0)
    p.add_argument("--val_prompts_file", type=str, default="")
    p.add_argument("--val_num_prompts", type=int, default=12)
    p.add_argument("--keep_last_n", type=int, default=3)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--wandb_project", type=str, default="")
    p.add_argument("--wandb_run_name", type=str, default="")
    return p.parse_args()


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
    amp_dtype = torch.bfloat16
    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = args.hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)

    preset = PRESETS[args.preset]
    lr_cfg = dict(preset["lr"])
    gamma_cfg = dict(preset["gamma"])
    beta2_cfg = dict(preset["beta2"])
    aug_final = preset["aug_final"] if args.aug_final < 0 else float(args.aug_final)

    # 1. Frozen 3-scale Qwen3-0.6B TE
    tokenizer = AutoTokenizer.from_pretrained(args.te_repo, token=hf_token)
    qwen = AutoModel.from_pretrained(args.te_repo, dtype=amp_dtype, token=hf_token).to(device).eval()
    qwen.requires_grad_(False)
    te_layers = parse_te_layers(args.te_layers, int(qwen.config.num_hidden_layers))
    te = MultiLayerTextEncoder(qwen, te_layers).to(device).eval()
    ctx_dim = int(qwen.config.hidden_size) * len(te_layers)

    # 2. Build R3GAN2 G & D (+ separate 4-block TextCLSEncoder)
    cfg = R3GAN2LConfig(
        widths=preset["widths"],
        text_in_dim=ctx_dim,
        text_dim=preset["text_dim"],
        text_heads=preset["text_heads"],
    )
    raw_G = R3GAN2LGenerator(cfg).to(device)
    raw_D = R3GAN2LDiscriminator(cfg).to(device)

    start_step = 0
    cur_nimg = 0.0
    ema_sd = None
    resume_file = args.resume or (str(out_dir / "r3gan2_latest.safetensors") if args.auto_resume and (out_dir / "r3gan2_latest.safetensors").is_file() else "")
    if resume_file and Path(resume_file).is_file():
        sd = load_file(resume_file, device="cpu")
        g_sd = {k[2:]: v for k, v in sd.items() if k.startswith("G.")}
        d_sd = {k[2:]: v for k, v in sd.items() if k.startswith("D.")}
        e_sd = {k[6:]: v.float() for k, v in sd.items() if k.startswith("G_ema.")}
        raw_G.load_state_dict(g_sd, strict=True)
        raw_D.load_state_dict(d_sd, strict=True)
        if e_sd and rank == 0:
            ema_sd = e_sd
        mp = Path(resume_file).with_suffix(".json")
        if mp.is_file():
            meta = json.loads(mp.read_text(encoding="utf-8"))
            start_step = int(meta.get("step", 0))
            cur_nimg = float(meta.get("nimg", 0.0))
        if rank == 0:
            print(f"[init] Resumed R3GAN2-{args.preset} from {resume_file} (step={start_step}, nimg={cur_nimg/1e6:.2f}M)", flush=True)

    if rank == 0 and ema_sd is None:
        ema_sd = {k: v.detach().float().cpu().clone() for k, v in raw_G.state_dict().items()}

    if rank == 0:
        print(
            f"[model] R3GAN2-{args.preset} | G={count_params(raw_G)/1e6:.1f}M (text4={count_params(raw_G.text_enc)/1e6:.1f}M) | "
            f"D={count_params(raw_D)/1e6:.1f}M (text4={count_params(raw_D.text_enc)/1e6:.1f}M)",
            flush=True,
        )

    # 3. Optimizers (exact R3GAN2: Adam(betas=[0, beta2], eps=1e-8))
    opt_G = torch.optim.Adam(raw_G.parameters(), lr=1e-4, betas=(0.0, 0.9), eps=1e-8)
    opt_D = torch.optim.Adam(raw_D.parameters(), lr=1e-4, betas=(0.0, 0.9), eps=1e-8)

    # Separate compiled entrypoints for GP vs no-GP to prevent Dynamo requires_grad recompiles
    if args.compile and device.type == "cuda":
        G_fn = torch.compile(raw_G, mode="default")
        D_txt_fn = torch.compile(raw_D.text_enc, mode="default")
        D_gp_fn = torch.compile(lambda x, y: raw_D.forward_with_explicit_vjp(x, y, return_gp=True), mode="default")
        D_nogp_fn = torch.compile(lambda x, y: raw_D.forward_with_explicit_vjp(x, y, return_gp=False), mode="default")
        te_fn = torch.compile(te, mode="default")
        if rank == 0:
            print("[perf] Compiled G, D.text_enc, D_gp, D_nogp, and Qwen3 TE", flush=True)
    else:
        G_fn = raw_G
        D_txt_fn = raw_D.text_enc
        D_gp_fn = lambda x, y: raw_D.forward_with_explicit_vjp(x, y, return_gp=True)
        D_nogp_fn = lambda x, y: raw_D.forward_with_explicit_vjp(x, y, return_gp=False)
        te_fn = te

    # 4. DataLoader
    dataset = PrecachedFlux2Dataset(args.cache_dir, crop_lat_size=args.crop_lat_size, tag_dropout=args.tag_dropout, cfg_drop_prob=args.cfg_drop_prob, seed=args.seed + start_step)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True, persistent_workers=(args.num_workers > 0))
    data_iter = iter(loader)
    val_prompts = load_val_prompts(args.val_prompts_file, num_prompts=args.val_num_prompts)

    wandb_run = None
    if rank == 0 and args.wandb_project:
        import wandb

        wandb_run = wandb.init(project=args.wandb_project, name=args.wandb_run_name or None, config=vars(args))

    global_bs = args.batch_size * args.grad_accum * world_size
    total_nimg = args.total_mimg * 1e6

    # 5. Training Loop (manual DDP all-reduce of gradients avoids compile/DDPOptimizer issues on 2-step GAN)
    def allreduce_grads(mod: nn.Module):
        if not is_ddp:
            return
        for p in mod.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

    last_val_t = time.time()
    last_save_t = time.time()
    t_log = time.time()
    acc = dict(d_loss=0.0, g_loss=0.0, r1=0.0, r2=0.0, rel=0.0, n=0)
    step = start_step

    while cur_nimg < total_nimg:
        step += 1
        cur_lr = edm2_power_bridge_lr(cur_nimg, **lr_cfg) * args.lr_scale
        cur_beta2 = beta2_schedule(cur_nimg, **beta2_cfg)
        cur_gamma = log_linear_schedule(cur_nimg, **gamma_cfg)
        cur_aug_p = linear_schedule(cur_nimg, 0.0, aug_final, lr_cfg["total_nimg"], lr_cfg["rampup_Mimg"])

        for pg in opt_G.param_groups:
            pg["lr"] = cur_lr
            pg["betas"] = (0.0, cur_beta2)
        for pg in opt_D.param_groups:
            pg["lr"] = cur_lr
            pg["betas"] = (0.0, cur_beta2)

        opt_D.zero_grad(set_to_none=True)
        opt_G.zero_grad(set_to_none=True)

        # Prefetch microbatches so D and G share the same batch & noise per R3GAN2
        micros = []
        for _ in range(args.grad_accum):
            z128, caps = next(data_iter)
            real = unpatchify_flux2_latents(z128.to(device, dtype=torch.float32, non_blocking=True)) * 0.5
            real = latent_augment(real, cur_aug_p)
            ctx, mask = encode_text_with_mask(tokenizer, te_fn, caps, device, amp_dtype, args.max_txt_len)
            z = torch.randn((real.size(0), cfg.noise_dim), device=device, dtype=torch.float32)
            micros.append((real, ctx, mask, z))

        inv_ga = 1.0 / float(args.grad_accum)
        s_dl = s_gl = s_r1 = s_r2 = s_rel = 0.0

        # --- D step (RpGAN + R1 + R2) ---
        for p in raw_G.parameters():
            p.requires_grad_(False)
        for p in raw_D.parameters():
            p.requires_grad_(True)
        for real, ctx, mask, z in micros:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                with torch.no_grad():
                    fake_d = G_fn(z, ctx, mask)
                y_d = D_txt_fn(ctx, mask)
                lr_l, r1 = D_gp_fn(real.to(amp_dtype), y_d)
                lf_l, r2 = D_gp_fn(fake_d.to(amp_dtype), y_d)
                rel = lr_l.float() - lf_l.float()
                adv_d = F.softplus(-rel)
                d_loss = (adv_d + 0.5 * cur_gamma * (r1 + r2)).mean()
            (d_loss * inv_ga).backward()
            s_dl += float(adv_d.detach().mean().item()) * inv_ga
            s_r1 += float(r1.detach().mean().item()) * inv_ga
            s_r2 += float(r2.detach().mean().item()) * inv_ga
            s_rel += float(rel.detach().mean().item()) * inv_ga
        allreduce_grads(raw_D)
        opt_D.step()
        raw_D.normalize_weights()

        # --- G step (RpGAN) ---
        for p in raw_G.parameters():
            p.requires_grad_(True)
        for p in raw_D.parameters():
            p.requires_grad_(False)
        for real, ctx, mask, z in micros:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                fake_g = G_fn(z, ctx, mask)
                y_d = D_txt_fn(ctx, mask)
                lf_g, _ = D_nogp_fn(fake_g.to(amp_dtype), y_d)
                lr_g, _ = D_nogp_fn(real.to(amp_dtype), y_d)
                g_loss = F.softplus(-(lf_g.float() - lr_g.float())).mean()
            (g_loss * inv_ga).backward()
            s_gl += float(g_loss.detach().item()) * inv_ga
        allreduce_grads(raw_G)
        opt_G.step()
        raw_G.normalize_weights()

        if rank == 0 and ema_sd is not None:
            for k, v in raw_G.state_dict().items():
                ema_sd[k].mul_(args.ema_decay).add_(v.detach().float().cpu(), alpha=1.0 - args.ema_decay)

        cur_nimg += float(global_bs)
        acc["d_loss"] += s_dl
        acc["g_loss"] += s_gl
        acc["r1"] += s_r1
        acc["r2"] += s_r2
        acc["rel"] += s_rel
        acc["n"] += 1

        if rank == 0 and (step % args.log_every == 0 or step == start_step + 1):
            dt = max(1e-3, time.time() - t_log)
            ips = (acc["n"] * global_bs) / dt
            n = acc["n"]
            peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
            print(
                f"[R3GAN2-{args.preset} {step:07d} | {cur_nimg/1e6:6.2f}M] "
                f"d={acc['d_loss']/n:.3f} g={acc['g_loss']/n:.3f} rel={acc['rel']/n:+.3f} "
                f"r1={acc['r1']/n:.2f} r2={acc['r2']/n:.2f} | gam={cur_gamma:.2f} lr={cur_lr:.2e} b2={cur_beta2:.4f} aug={cur_aug_p:.2f} | "
                f"{ips:.0f} img/s | peak={peak_gb:.1f}GB",
                flush=True,
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "d/loss": acc["d_loss"] / n,
                        "g/loss": acc["g_loss"] / n,
                        "d/rel_logits": acc["rel"] / n,
                        "d/r1": acc["r1"] / n,
                        "d/r2": acc["r2"] / n,
                        "train/lr": cur_lr,
                        "train/gamma": cur_gamma,
                        "train/beta2": cur_beta2,
                        "train/aug_p": cur_aug_p,
                        "train/nimg_M": cur_nimg / 1e6,
                        "train/ips": ips,
                    },
                    step=step,
                )
            acc = dict(d_loss=0.0, g_loss=0.0, r1=0.0, r2=0.0, rel=0.0, n=0)
            t_log = time.time()

        now = time.time()
        do_val = 1 if (rank == 0 and args.val_every_mins > 0 and (now - last_val_t) >= args.val_every_mins * 60.0) else 0
        do_save = 1 if (rank == 0 and args.save_every_mins > 0 and (now - last_save_t) >= args.save_every_mins * 60.0) else 0
        if is_ddp:
            flags = torch.tensor([do_val, do_save], device=device, dtype=torch.int32)
            dist.broadcast(flags, src=0)
            do_val, do_save = int(flags[0].item()), int(flags[1].item())

        if do_save:
            if rank == 0:
                save_ckpt(raw_G, raw_D, ema_sd, out_dir, step, cur_nimg, args.keep_last_n)
                last_save_t = time.time()
            if is_ddp:
                dist.barrier()
        if do_val:
            if rank == 0:
                run_validation(raw_G, ema_sd, te, tokenizer, val_prompts, args, out_dir, step, device, amp_dtype, hf_token, wandb_run)
                last_val_t = time.time()
            if is_ddp:
                dist.barrier()

    if rank == 0:
        save_ckpt(raw_G, raw_D, ema_sd, out_dir, step, cur_nimg, args.keep_last_n)
        if wandb_run is not None:
            wandb_run.finish()
    if is_ddp:
        dist.destroy_process_group()
    gc.collect()


if __name__ == "__main__":
    main()
