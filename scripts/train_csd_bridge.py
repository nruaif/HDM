"""
Stage 1 (Cross-Space Distillation, arXiv:2606.32020): Train `EQSDXLToAnimaBridge`
mapping `EQ-SDXL 4ch` (`[B, 4, H/8, W/8]`) -> `Anima Wan 16ch` (`[B, 16, H/8, W/8]`).

No captions or text encoders needed — streams raw images zero-disk from `nyanko-devs/danbooru2026`
and/or `Shio-Koube/Anima-gen` (starts in seconds, ~4.5 GB static VRAM!):
  1. Frozen `EQ-SDXL-VAE` encodes `x -> z_eq_norm` and decodes `z_eq_norm -> rgb_eq` (spatial prior).
  2. Frozen `Anima Wan 16ch VAE` encodes `x -> z_wan_gt` (exact Anima normalization).
  3. Trainable `EQSDXLToAnimaBridge` (~5.2M params) predicts `z_wan_pred = bridge(z_eq_norm, rgb_eq)`.
  4. Objectives (arXiv:2606.32020):
       - Latent Reconstruction: `MSE + 0.5 * L1 + 0.1 * SpatialGradL1`
       - Teacher Attention / Block Fidelity (`--attn_fidelity_weight 0.25` after `--attn_warmup_steps`):
         Hooks the first `K=4` blocks of frozen Anima `CosmosTransformer3DModel` (with `StopForward`
         so blocks `4..27` never run!) on shared-noise `z_t = (1 - t) * z + t * eps` and matches
         internal teacher block representations so Anima perceives bridged latents identically to real Wan latents.
  5. Periodic 4-column visual validation grid logged to W&B:
       `[GT RGB | EQ-SDXL Recon | Bridge -> Wan Decode | Wan GT Recon]` + exact PSNR & Latent Cosine Sim.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import queue
import random
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL, AutoencoderKLWan, CosmosTransformer3DModel
from huggingface_hub.utils import get_token
from PIL import Image, ImageDraw
from safetensors.torch import load_file

from xut.modules.csd_bridge import EQSDXLToAnimaBridge
from xut.train_helpers import (
    atomic_save_safetensors,
    cleanup_cached_tar,
    composite_rgb,
    download_tar_xet,
    get_eq_sdxl_stats,
    list_anima_shards,
    list_danbooru_shards,
    prune_old_checkpoints,
)

IMAGE_EXTS = (".webp", ".jpg", ".jpeg", ".png")


# ---------------------------------------------------------------------------
# 1. VAE Helpers & Image Cropping
# ---------------------------------------------------------------------------
def get_wan_stats(vae: AutoencoderKLWan, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    z_dim = int(vae.config.z_dim)
    mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, z_dim, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, z_dim, 1, 1, 1)
    return mean, std


@torch.no_grad()
def encode_eq_and_decode_prior(
    eq_vae: AutoencoderKL,
    u8_imgs: torch.Tensor,
    eq_mean: torch.Tensor,
    eq_std: torch.Tensor,
    amp_dtype: torch.dtype,
    chunk: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`u8 [B,3,H,W]` -> `(z_eq_norm [B,4,H/8,W/8] FP32, rgb_eq_m11 [B,3,H,W] FP32)`."""
    x = u8_imgs.to(dtype=amp_dtype).mul_(1.0 / 127.5).sub_(1.0)
    z_outs, rgb_outs = [], []
    with torch.amp.autocast(u8_imgs.device.type, dtype=amp_dtype, enabled=(u8_imgs.device.type == "cuda")):
        for i in range(0, x.shape[0], chunk):
            z_raw = eq_vae.encode(x[i : i + chunk]).latent_dist.mode()
            rgb_rec = eq_vae.decode(z_raw).sample
            z_outs.append(z_raw.float())
            rgb_outs.append(rgb_rec.float())
    z_raw_all = torch.cat(z_outs, dim=0)
    z_norm = (z_raw_all - eq_mean.float()) / eq_std.float()
    rgb_all = torch.cat(rgb_outs, dim=0).clamp(-1.0, 1.0)
    return z_norm, rgb_all


@torch.no_grad()
def encode_wan_gt(
    wan_vae: AutoencoderKLWan,
    u8_imgs: torch.Tensor,
    wan_mean: torch.Tensor,
    wan_std: torch.Tensor,
    amp_dtype: torch.dtype,
    chunk: int = 8,
) -> torch.Tensor:
    """`u8 [B,3,H,W]` -> normalized Anima Wan `[B, 16, H/8, W/8]` FP32."""
    x_5d = u8_imgs.to(dtype=amp_dtype).mul_(1.0 / 127.5).sub_(1.0).unsqueeze(2)
    outs = []
    with torch.amp.autocast(u8_imgs.device.type, dtype=amp_dtype, enabled=(u8_imgs.device.type == "cuda")):
        for i in range(0, x_5d.shape[0], chunk):
            z_raw = wan_vae.encode(x_5d[i : i + chunk]).latent_dist.mode()
            outs.append(z_raw.float())
    z_5d = (torch.cat(outs, dim=0) - wan_mean) / wan_std
    return z_5d[:, :, 0]


@torch.no_grad()
def decode_wan_m11(
    wan_vae: AutoencoderKLWan,
    z_wan_norm: torch.Tensor,
    wan_mean: torch.Tensor,
    wan_std: torch.Tensor,
    chunk: int = 4,
) -> torch.Tensor:
    z_5d = (z_wan_norm.float().unsqueeze(2) * wan_std + wan_mean).to(wan_vae.dtype)
    outs = [wan_vae.decode(z_5d[i : i + chunk], return_dict=False)[0][:, :, 0].float() for i in range(0, z_5d.shape[0], chunk)]
    return torch.cat(outs, dim=0).clamp(-1.0, 1.0)


def random_square_crop_u8(img: Image.Image, crop_size: int = 512, hflip: bool = True) -> torch.Tensor | None:
    w, h = img.size
    if min(w, h) < 256:
        return None
    img = composite_rgb(img)
    if min(w, h) != crop_size:
        scale = float(crop_size) / float(min(w, h))
        new_w = max(crop_size, int(round(w * scale)))
        new_h = max(crop_size, int(round(h * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.BILINEAR, reducing_gap=3.0)
        w, h = new_w, new_h
    x0 = random.randint(0, w - crop_size) if w > crop_size else 0
    y0 = random.randint(0, h - crop_size) if h > crop_size else 0
    img = img.crop((x0, y0, x0 + crop_size, y0 + crop_size))
    if hflip and random.random() < 0.5:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    arr = np.asarray(img, dtype=np.uint8).transpose(2, 0, 1).copy()
    return torch.from_numpy(arr)


def spatial_grad_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx = F.l1_loss(pred[:, :, :, 1:] - pred[:, :, :, :-1], target[:, :, :, 1:] - target[:, :, :, :-1])
    dy = F.l1_loss(pred[:, :, 1:, :] - pred[:, :, :-1, :], target[:, :, 1:, :] - target[:, :, :-1, :])
    return 0.5 * (dx + dy)


# ---------------------------------------------------------------------------
# 2. Teacher Attention / Block Fidelity Extractor (arXiv:2606.32020)
# ---------------------------------------------------------------------------
class _StopAtBlock(Exception):
    pass


class AnimaBlockFidelityLoss:
    """
    Runs ONLY the first `num_blocks` of frozen Anima `CosmosTransformer3DModel` via forward hooks
    and `StopForward` early-exit, matching internal transformer block outputs between bridged
    and ground-truth Wan latents under shared flow-matching noise.
    """

    def __init__(
        self,
        anima_repo: str,
        num_blocks: int,
        device: torch.device,
        dtype: torch.dtype,
        hf_token: str | None = None,
    ):
        print(f"[fidelity] Loading frozen Anima transformer (first {num_blocks} blocks hooked) from {anima_repo}...", flush=True)
        self.transformer = CosmosTransformer3DModel.from_pretrained(
            anima_repo, subfolder="transformer", dtype=dtype, token=hf_token
        ).to(device)
        self.transformer.eval().requires_grad_(False)
        self.num_blocks = min(int(num_blocks), len(self.transformer.transformer_blocks))
        self.text_embed_dim = int(self.transformer.config.text_embed_dim)
        self.dtype = dtype
        self.device = device
        self._captured: list[torch.Tensor] = []

        for idx in range(self.num_blocks):
            def _make_hook(i: int):
                def _hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    self._captured.append(h)
                    if i == self.num_blocks - 1:
                        raise _StopAtBlock()
                return _hook
            self.transformer.transformer_blocks[idx].register_forward_hook(_make_hook(idx))

    def _extract_blocks(self, z_5d: torch.Tensor, t: torch.Tensor, enc_hidden: torch.Tensor, pad_mask: torch.Tensor) -> list[torch.Tensor]:
        self._captured = []
        try:
            self.transformer(
                hidden_states=z_5d.to(self.dtype),
                timestep=t.to(self.dtype),
                encoder_hidden_states=enc_hidden,
                padding_mask=pad_mask,
                return_dict=False,
            )
        except _StopAtBlock:
            pass
        feats = self._captured
        self._captured = []
        return feats

    def __call__(self, z_pred: torch.Tensor, z_gt: torch.Tensor, t_min: float = 0.05, t_max: float = 0.85) -> torch.Tensor:
        b, _, lh, lw = z_pred.shape
        t = torch.empty((b,), device=self.device, dtype=torch.float32).uniform_(t_min, t_max)
        eps = torch.randn_like(z_gt)
        t_4d = t.view(b, 1, 1, 1)
        zt_pred = ((1.0 - t_4d) * z_pred + t_4d * eps).unsqueeze(2)
        zt_gt = ((1.0 - t_4d) * z_gt + t_4d * eps).unsqueeze(2)

        enc_hidden = torch.zeros((b, 16, self.text_embed_dim), device=self.device, dtype=self.dtype)
        pad_mask = torch.zeros((1, 1, lh * 8, lw * 8), device=self.device, dtype=self.dtype)

        with torch.no_grad(), torch.amp.autocast(self.device.type, dtype=self.dtype, enabled=(self.device.type == "cuda")):
            gt_feats = [f.detach().float() for f in self._extract_blocks(zt_gt, t, enc_hidden, pad_mask)]

        with torch.amp.autocast(self.device.type, dtype=self.dtype, enabled=(self.device.type == "cuda")):
            pred_feats = self._extract_blocks(zt_pred, t, enc_hidden, pad_mask)

        # Scale-invariant cosine distance (`1 - cos_sim` in [0, 2]) because Cosmos residual
        # streams have large unnormalized magnitudes (~50-100+).
        losses = []
        for pf, gf in zip(pred_feats, gt_feats):
            pf_n = F.normalize(pf.float(), dim=-1, eps=1e-6)
            gf_n = F.normalize(gf, dim=-1, eps=1e-6)
            losses.append((1.0 - (pf_n * gf_n).sum(dim=-1)).mean())
        return sum(losses) / float(len(losses))


# ---------------------------------------------------------------------------
# 3. Zero-Disk Image-Only Streamer (Zero Parquet Indexing!)
# ---------------------------------------------------------------------------
class ImageOnlyStream:
    def __init__(
        self,
        danbooru_repo: str,
        danbooru_ratio: float,
        anima_repo: str,
        start_shard: int,
        num_shards: int,
        crop_size: int,
        batch_size: int,
        decode_workers: int,
        shuffle_buf: int,
        seed: int,
        hf_token: str | None,
    ):
        self.danbooru_repo = danbooru_repo
        self.danbooru_ratio = float(danbooru_ratio)
        self.anima_repo = anima_repo
        self.crop_size = int(crop_size)
        self.batch_size = int(batch_size)
        self.decode_workers = int(decode_workers)
        self.shuffle_buf = int(shuffle_buf)
        self.seed = int(seed)
        self.hf_token = hf_token

        self.danbooru_shards = list_danbooru_shards(danbooru_repo, hf_token=hf_token) if self.danbooru_ratio > 0.0 else []
        self.anima_shards = (
            list_anima_shards(anima_repo, start_shard=start_shard, num_shards=num_shards, hf_token=hf_token)[1]
            if self.danbooru_ratio < 1.0 and anima_repo
            else []
        )
        print(
            f"[stream] Ready (image-only, zero indexing): danbooru_shards={len(self.danbooru_shards)} "
            f"(ratio={self.danbooru_ratio:.2f}), anima_shards={len(self.anima_shards)}",
            flush=True,
        )

    def _decode_one(self, img_bytes: bytes) -> torch.Tensor | None:
        try:
            return random_square_crop_u8(Image.open(io.BytesIO(img_bytes)), crop_size=self.crop_size)
        except Exception:
            return None

    def _producer(self, repo: str, shards: list[str], out_q: queue.Queue, stop_evt: threading.Event, rng_seed: int):
        rng = random.Random(rng_seed)
        pool = ThreadPoolExecutor(max_workers=max(1, self.decode_workers // (2 if 0.0 < self.danbooru_ratio < 1.0 else 1)))
        try:
            while not stop_evt.is_set():
                order = list(shards)
                rng.shuffle(order)
                for shard_rel in order:
                    if stop_evt.is_set():
                        break
                    local_tar = None
                    try:
                        local_tar = download_tar_xet(repo, shard_rel, self.hf_token)
                        pending = []
                        with tarfile.open(local_tar, "r:*") as tf:
                            for m in tf:
                                if stop_evt.is_set():
                                    break
                                if not m.isfile():
                                    continue
                                if os.path.splitext(m.name)[1].lower() not in IMAGE_EXTS:
                                    continue
                                fobj = tf.extractfile(m)
                                if fobj is None:
                                    continue
                                pending.append(pool.submit(self._decode_one, fobj.read()))
                                while len(pending) >= self.decode_workers * 4:
                                    res = pending.pop(0).result()
                                    if res is not None:
                                        while not stop_evt.is_set():
                                            try:
                                                out_q.put(res, timeout=0.25)
                                                break
                                            except queue.Full:
                                                continue
                        for fut in pending:
                            if stop_evt.is_set():
                                break
                            res = fut.result()
                            if res is not None:
                                while not stop_evt.is_set():
                                    try:
                                        out_q.put(res, timeout=0.25)
                                        break
                                    except queue.Full:
                                        continue
                    except Exception as exc:
                        print(f"[stream] Shard {shard_rel} error: {exc}", flush=True)
                    finally:
                        if local_tar is not None:
                            cleanup_cached_tar(local_tar)
        finally:
            pool.shutdown(wait=False)

    def batches(self, stop_evt: threading.Event):
        q_dan: queue.Queue = queue.Queue(maxsize=max(64, self.batch_size * 4))
        q_ani: queue.Queue = queue.Queue(maxsize=max(64, self.batch_size * 4))
        if self.danbooru_shards:
            threading.Thread(
                target=self._producer, args=(self.danbooru_repo, self.danbooru_shards, q_dan, stop_evt, self.seed + 11), daemon=True
            ).start()
        if self.anima_shards:
            threading.Thread(
                target=self._producer, args=(self.anima_repo, self.anima_shards, q_ani, stop_evt, self.seed + 29), daemon=True
            ).start()

        buf: list[torch.Tensor] = []
        rng = random.Random(self.seed + 97)
        while not stop_evt.is_set():
            use_dan = bool(self.danbooru_shards) and (not self.anima_shards or rng.random() < self.danbooru_ratio)
            q_src = q_dan if use_dan else q_ani
            try:
                item = q_src.get(timeout=0.5)
            except queue.Empty:
                continue
            buf.append(item)
            if len(buf) >= max(self.shuffle_buf, self.batch_size):
                items = [buf.pop(rng.randrange(len(buf))) for _ in range(self.batch_size)]
                yield torch.stack(items, dim=0).pin_memory()


# ---------------------------------------------------------------------------
# 4. Visual Validation Grid (GT | EQ-SDXL | Bridge->Wan | Wan GT)
# ---------------------------------------------------------------------------
def _psnr_db(pred_m11: torch.Tensor, gt_m11: torch.Tensor) -> float:
    p01 = (pred_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)
    g01 = (gt_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)
    mse = F.mse_loss(p01, g01).item()
    return 10.0 * math.log10(1.0 / max(mse, 1e-10))


def _m11_to_pils(t_m11: torch.Tensor) -> list[Image.Image]:
    arr = ((t_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype("uint8")
    return [Image.fromarray(a) for a in arr]


@torch.no_grad()
def run_validation(
    bridge: EQSDXLToAnimaBridge,
    val_u8: torch.Tensor,
    eq_vae: AutoencoderKL,
    eq_mean: torch.Tensor,
    eq_std: torch.Tensor,
    wan_vae: AutoencoderKLWan,
    wan_mean: torch.Tensor,
    wan_std: torch.Tensor,
    out_dir: Path,
    step: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> tuple[Path, dict[str, float]]:
    was_training = bridge.training
    bridge.eval()

    u8 = val_u8.to(device)
    gt_m11 = u8.float().mul(1.0 / 127.5).sub(1.0)
    z_eq, rgb_eq = encode_eq_and_decode_prior(eq_vae, u8, eq_mean, eq_std, amp_dtype, chunk=8)
    z_wan_gt = encode_wan_gt(wan_vae, u8, wan_mean, wan_std, amp_dtype, chunk=4)

    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        z_wan_pred = bridge(z_eq.to(amp_dtype), rgb_eq.to(amp_dtype)).float()

    rgb_bridge_wan = decode_wan_m11(wan_vae, z_wan_pred, wan_mean, wan_std, chunk=4)
    rgb_wan_gt = decode_wan_m11(wan_vae, z_wan_gt, wan_mean, wan_std, chunk=4)

    lat_mse = F.mse_loss(z_wan_pred, z_wan_gt).item()
    lat_cos = F.cosine_similarity(z_wan_pred.flatten(1), z_wan_gt.flatten(1), dim=1).mean().item()
    eq_psnr = _psnr_db(rgb_eq, gt_m11)
    br_psnr = _psnr_db(rgb_bridge_wan, gt_m11)
    wan_psnr = _psnr_db(rgb_wan_gt, gt_m11)

    cols = [
        ("GT RGB", _m11_to_pils(gt_m11)),
        (f"EQ-SDXL ({eq_psnr:.1f}dB)", _m11_to_pils(rgb_eq)),
        (f"Bridge->Wan ({br_psnr:.1f}dB)", _m11_to_pils(rgb_bridge_wan)),
        (f"Wan GT ({wan_psnr:.1f}dB)", _m11_to_pils(rgb_wan_gt)),
    ]
    n_rows = len(cols[0][1])
    w, h = cols[0][1][0].size
    hdr_h = 28
    grid = Image.new("RGB", (w * len(cols), hdr_h + h * n_rows), (18, 18, 22))
    draw = ImageDraw.Draw(grid)
    for c_i, (title, imgs) in enumerate(cols):
        draw.text((c_i * w + 10, 7), title, fill=(240, 240, 245))
        for r_i, im in enumerate(imgs):
            grid.paste(im, (c_i * w, hdr_h + r_i * h))

    grid_path = out_dir / f"val_bridge_step_{step:06d}.jpg"
    grid.save(grid_path, "JPEG", quality=90, optimize=True)
    if was_training:
        bridge.train()

    metrics = {
        "val/bridge_latent_mse": lat_mse,
        "val/bridge_latent_cos": lat_cos,
        "val/eq_sdxl_psnr": eq_psnr,
        "val/bridge_psnr": br_psnr,
        "val/wan_gt_psnr": wan_psnr,
    }
    return grid_path, metrics


# ---------------------------------------------------------------------------
# 5. Main Stage 1 Bridge Training Loop
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Stage 1 Cross-Space Distillation Bridge: EQ-SDXL 4ch -> Anima Wan 16ch")
    p.add_argument("--hdm_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime")
    p.add_argument("--anima_repo", type=str, default="CalamitousFelicitousness/Anima-1.0-Aesthetic-Diffusers")
    p.add_argument("--danbooru_repo", type=str, default="nyanko-devs/danbooru2026")
    p.add_argument("--danbooru_ratio", type=float, default=0.5, help="0.5 = 50/50 Danbooru2026 + Anima-gen, 1.0 = Danbooru only")
    p.add_argument("--hf_repo", type=str, default="Shio-Koube/Anima-gen")
    p.add_argument("--start_shard", type=int, default=120)
    p.add_argument("--num_shards", type=int, default=80)

    p.add_argument("--crop_size", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--decode_workers", type=int, default=8)
    p.add_argument("--shuffle_buf", type=int, default=256)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)

    # arXiv:2606.32020 Teacher Attention / Block Fidelity loss
    p.add_argument("--attn_fidelity_weight", type=float, default=0.25, help="Weight on frozen Anima block fidelity loss (0.0 disables)")
    p.add_argument("--attn_fidelity_blocks", type=int, default=4, help="Number of leading Anima transformer blocks to match")
    p.add_argument("--attn_warmup_steps", type=int, default=500, help="Latent-recon-only warmup steps before enabling fidelity loss")

    # Checkpointing & logging
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--start_step", type=int, default=0)
    p.add_argument("--val_num_images", type=int, default=6)
    p.add_argument("--val_every_minutes", type=float, default=20.0)
    p.add_argument("--save_every_minutes", type=float, default=30.0)
    p.add_argument("--keep_last_n", type=int, default=3)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--out_dir", type=str, default="/data/outputs/csd_bridge_eqsdxl_wan")
    p.add_argument("--wandb_project", type=str, default="")
    p.add_argument("--wandb_run_name", type=str, default="")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    hf_token = get_token()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    # 1. Load frozen EQ-SDXL-VAE & Anima Wan 16ch VAE
    print(f"[vae] Loading EQ-SDXL-VAE ({args.hdm_repo}) + Anima Wan 16ch VAE ({args.anima_repo})...", flush=True)
    eq_vae = AutoencoderKL.from_pretrained(args.hdm_repo, subfolder="vae", dtype=amp_dtype, token=hf_token).to(device)
    eq_vae.eval().requires_grad_(False)
    eq_mean, eq_std = get_eq_sdxl_stats(eq_vae, device, torch.float32)

    wan_vae = AutoencoderKLWan.from_pretrained(args.anima_repo, subfolder="vae", dtype=amp_dtype, token=hf_token).to(device)
    wan_vae.eval().requires_grad_(False)
    wan_mean, wan_std = get_wan_stats(wan_vae, device)

    # 2. Build EQSDXLToAnimaBridge (~5.2M trainable params)
    bridge = EQSDXLToAnimaBridge(in_latent_ch=4, out_latent_ch=int(wan_vae.config.z_dim)).to(device)
    bridge.set_stats(eq_mean, eq_std, wan_mean, wan_std)
    if args.resume and Path(args.resume).is_file():
        bridge.load_state_dict(load_file(args.resume, device="cpu"), strict=True)
        print(f"[bridge] Resumed from {args.resume}", flush=True)
    print(f"[bridge] Trainable params: {sum(p.numel() for p in bridge.parameters())/1e6:.2f}M", flush=True)

    # 3. Optional frozen Anima transformer block fidelity loss (arXiv:2606.32020)
    fidelity_fn = None
    if args.attn_fidelity_weight > 0.0:
        fidelity_fn = AnimaBlockFidelityLoss(
            args.anima_repo, num_blocks=args.attn_fidelity_blocks, device=device, dtype=amp_dtype, hf_token=hf_token
        )

    optimizer = torch.optim.AdamW(bridge.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=args.weight_decay, fused=(device.type == "cuda"))

    if device.type == "cuda":
        print(f"[vram] Static resident VRAM: {torch.cuda.memory_allocated(device)/(1024**3):.2f} GB", flush=True)

    # 4. Start zero-disk image streamer
    stream = ImageOnlyStream(
        danbooru_repo=args.danbooru_repo,
        danbooru_ratio=args.danbooru_ratio,
        anima_repo=args.hf_repo,
        start_shard=args.start_shard,
        num_shards=args.num_shards,
        crop_size=args.crop_size,
        batch_size=args.batch_size,
        decode_workers=args.decode_workers,
        shuffle_buf=args.shuffle_buf,
        seed=args.seed,
        hf_token=hf_token,
    )

    wandb_run = None
    if args.wandb_project:
        try:
            import wandb

            wandb_run = wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name or None,
                config=vars(args),
                resume="allow",
            )
        except Exception as exc:
            print(f"[wandb] Disabled ({exc})", flush=True)

    def _save_ckpt(step_i: int, tag: str):
        sd_cpu = {k: v.detach().cpu() for k, v in bridge.state_dict().items()}
        atomic_save_safetensors(sd_cpu, out_dir / "csd_bridge_latest.safetensors")
        tagged = out_dir / f"csd_bridge_{tag}.safetensors"
        atomic_save_safetensors(sd_cpu, tagged)
        removed = prune_old_checkpoints(out_dir, args.keep_last_n, prefix="csd_bridge_")
        (out_dir / "train_state.json").write_text(
            json.dumps({"step": step_i, "tag": tag, "time": time.time()}, indent=2),
            encoding="utf-8",
        )
        print(f"[ckpt] Saved {tagged.name} + csd_bridge_latest.safetensors (pruned={len(removed)})", flush=True)

    stop_evt = threading.Event()
    batch_iter = stream.batches(stop_evt)

    # Grab fixed held-out validation images from first batch
    val_u8 = next(batch_iter)[: args.val_num_images].clone()
    global_step = int(args.start_step)
    last_val_t = 0.0
    last_save_t = time.time()
    t_log = time.time()
    accum_cnt = 0
    acc_tot, acc_rec, acc_fid = [], [], []
    bridge.train()
    optimizer.zero_grad(set_to_none=True)

    try:
        for u8_cpu in batch_iter:
            # Cosine LR schedule with 200-step linear warmup
            if global_step < 200:
                lr_cur = args.lr * float(global_step + 1) / 200.0
            else:
                prog = min(1.0, float(global_step - 200) / float(max(1, args.steps - 200)))
                lr_cur = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_cur

            u8 = u8_cpu.to(device, non_blocking=True)
            z_eq, rgb_eq = encode_eq_and_decode_prior(eq_vae, u8, eq_mean, eq_std, amp_dtype, chunk=16)
            z_wan_gt = encode_wan_gt(wan_vae, u8, wan_mean, wan_std, amp_dtype, chunk=8)

            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                z_wan_pred = bridge(z_eq.to(amp_dtype), rgb_eq.to(amp_dtype)).float()

            loss_rec = (
                F.mse_loss(z_wan_pred, z_wan_gt)
                + 0.5 * F.l1_loss(z_wan_pred, z_wan_gt)
                + 0.1 * spatial_grad_l1(z_wan_pred, z_wan_gt)
            )

            use_fid = (fidelity_fn is not None) and (global_step >= args.attn_warmup_steps)
            if use_fid:
                loss_fid = fidelity_fn(z_wan_pred, z_wan_gt)
                loss = loss_rec + args.attn_fidelity_weight * loss_fid
                fid_v = float(loss_fid.detach().item())
            else:
                loss = loss_rec
                fid_v = 0.0

            (loss / float(args.grad_accum)).backward()
            acc_tot.append(float(loss.detach().item()))
            acc_rec.append(float(loss_rec.detach().item()))
            acc_fid.append(fid_v)
            accum_cnt += 1

            if accum_cnt >= args.grad_accum:
                gn = torch.nn.utils.clip_grad_norm_(bridge.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                m_tot, m_rec, m_fid = float(np.mean(acc_tot)), float(np.mean(acc_rec)), float(np.mean(acc_fid))
                gn_v = float(gn.item()) if torch.is_tensor(gn) else float(gn)
                acc_tot.clear()
                acc_rec.clear()
                acc_fid.clear()
                accum_cnt = 0

                if global_step % args.log_every == 0 or global_step == 1:
                    dt = (time.time() - t_log) / float(args.log_every if global_step > 1 else 1)
                    t_log = time.time()
                    print(
                        f"[step {global_step:06d}/{args.steps}] tot={m_tot:.4f} | rec={m_rec:.4f} | "
                        f"fid={m_fid:.4f} | gn={gn_v:.2f} | lr={lr_cur:.2e} | {dt:.2f}s/step",
                        flush=True,
                    )
                    if wandb_run is not None:
                        wandb_run.log(
                            {"train/loss": m_tot, "train/rec": m_rec, "train/fidelity": m_fid, "train/grad_norm": gn_v, "train/lr": lr_cur},
                            step=global_step,
                        )

                now = time.time()
                if args.val_every_minutes > 0 and (last_val_t == 0.0 or (now - last_val_t) >= args.val_every_minutes * 60.0):
                    grid_p, metrics = run_validation(
                        bridge, val_u8, eq_vae, eq_mean, eq_std, wan_vae, wan_mean, wan_std,
                        out_dir, global_step, device, amp_dtype,
                    )
                    print(
                        f"[val step {global_step:06d}] bridge_psnr={metrics['val/bridge_psnr']:.2f}dB "
                        f"(eq={metrics['val/eq_sdxl_psnr']:.2f}dB, wan={metrics['val/wan_gt_psnr']:.2f}dB) | "
                        f"lat_mse={metrics['val/bridge_latent_mse']:.4f} | cos={metrics['val/bridge_latent_cos']:.4f} -> {grid_p.name}",
                        flush=True,
                    )
                    if wandb_run is not None:
                        import wandb
                        log_d = dict(metrics)
                        log_d["val/grid"] = wandb.Image(str(grid_p))
                        wandb_run.log(log_d, step=global_step)
                    last_val_t = time.time()

                if args.save_every_minutes > 0 and (now - last_save_t) >= args.save_every_minutes * 60.0:
                    _save_ckpt(global_step, f"step_{global_step:06d}")
                    last_save_t = time.time()

                if global_step >= args.steps:
                    break
    finally:
        stop_evt.set()

    _save_ckpt(global_step, f"final_step_{global_step:06d}")
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
