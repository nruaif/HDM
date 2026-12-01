"""
Train a tiny (~1M-param encoder + ~1M-param decoder) CNN bridge between
SDXL / EQ-SDXL latent space (`[B, 4, H/8, W/8]`) and FLUX.2 latent space (`[B, 32, H/8, W/8]`).

Pipeline:
  1. Zero-disk Xet image streaming from `Shio-Koube/Anima-gen` + `nyanko-devs/danbooru2026`
     (no captions or text encoder needed — only the two frozen VAEs + our tiny 2M-param CNN!).
  2. Encodes random 512x512 crops on GPU with frozen compiled `AutoencoderKL` (EQ-SDXL / SDXL)
     and `AutoencoderKLFlux2` (`black-forest-labs/FLUX.2-dev/vae`) using deterministic `mode()`.
  3. Trains bidirectional `SDXLToFlux2Bridge` (`encoder: 4->32`, `decoder: 32->4`, ~0.97M params each):
       - Direct latent reconstruction (`L1 + 0.5 * MSE`) + spatial gradient L1 (sharp anime lines)
       - Cycle consistency (`SDXL -> FLUX.2 -> SDXL` and `FLUX.2 -> SDXL -> FLUX.2`)
       - Optional decoded-pixel patch supervision (`128x128` random even-aligned crops decoded
         through frozen VAEs with gradient checkpointing -> <0.5 GB VRAM, huge visual crispness gain!)
  4. Saves self-contained `.safetensors` checkpoints (~7.8 MB FP32, including both VAEs' exact
     normalization stats as buffers) + labeled 5-column visual validation grids:
       `[GT | SDXL Recon | SDXL->CNN->FLUX.2 | FLUX.2 Recon | FLUX.2->CNN->SDXL]`.

Usage:
    python3 -u scripts/train_sdxl_to_flux2_cnn.py \
        --hf_repo Shio-Koube/Anima-gen \
        --danbooru_repo nyanko-devs/danbooru2026 \
        --danbooru_ratio 0.5 \
        --steps 30000 \
        --batch_size 16 \
        --out_dir /data/outputs/sdxl_flux2_bridge \
        --wandb_project sdxl-flux2-bridge
"""

import argparse
import copy
import io
import json
import math
import os
import queue
import random
import re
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
from diffusers import AutoencoderKL, AutoencoderKLFlux2
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import get_token
from PIL import Image, ImageDraw
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint
from tqdm import tqdm

from xut.modules.latent_bridge import SDXLToFlux2Bridge

Image.MAX_IMAGE_PIXELS = 200_000_000
SHARD_ID_RE = re.compile(r"data-(\d+)")


# ---------------------------------------------------------------------------
# 1. VAE Stats & Image Preprocessing
# ---------------------------------------------------------------------------
def get_sdxl_stats(vae: AutoencoderKL, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Supports both EQ-SDXL (per-channel latents_mean/std) and standard SDXL (scaling_factor)."""
    cfg = vae.config
    if getattr(cfg, "latents_mean", None) is not None and getattr(cfg, "latents_std", None) is not None:
        mean = torch.tensor(cfg.latents_mean, device=device, dtype=dtype).view(1, -1, 1, 1)
        std = torch.tensor(cfg.latents_std, device=device, dtype=dtype).view(1, -1, 1, 1)
    else:
        scale = float(getattr(cfg, "scaling_factor", 0.13025))
        c = int(getattr(cfg, "latent_channels", 4))
        mean = torch.zeros(1, c, 1, 1, device=device, dtype=dtype)
        std = torch.full((1, c, 1, 1), 1.0 / scale, device=device, dtype=dtype)
    return mean, std


def get_flux2_bn_stats(
    vae: AutoencoderKLFlux2, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(device=device, dtype=dtype)
    bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(
        device=device, dtype=dtype
    )
    return bn_mean, bn_std


def composite_rgb(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return img.convert("RGB")


def random_square_crop_u8(
    img: Image.Image,
    crop_size: int = 512,
    hflip: bool = True,
    min_side: int = 256,
    max_ar: float = 3.0,
) -> torch.Tensor | None:
    """Resize shortest side to `crop_size`, random `crop_size x crop_size` crop -> uint8 `[3, S, S]`."""
    w, h = img.size
    if min(w, h) < min_side:
        return None
    ar = float(w) / float(max(1, h))
    if max_ar > 0 and (ar > max_ar or (1.0 / ar) > max_ar):
        return None
    img = composite_rgb(img)
    if min(w, h) != crop_size:
        scale = float(crop_size) / float(min(w, h))
        new_w = max(crop_size, int(round(w * scale)))
        new_h = max(crop_size, int(round(h * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
        w, h = new_w, new_h
    x0 = random.randint(0, w - crop_size) if w > crop_size else 0
    y0 = random.randint(0, h - crop_size) if h > crop_size else 0
    img = img.crop((x0, y0, x0 + crop_size, y0 + crop_size))
    if hflip and random.random() < 0.5:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    arr = np.asarray(img, dtype=np.uint8).transpose(2, 0, 1).copy()
    return torch.from_numpy(arr)


# ---------------------------------------------------------------------------
# 2. Zero-Disk Image-Only Streamer (Anima-gen + Danbooru2026 or Local Dir)
# ---------------------------------------------------------------------------
def _filter_shards(paths: list[str], start_shard: int, num_shards: int) -> list[str]:
    end_excl = start_shard + num_shards if num_shards > 0 else 10**9
    out: list[tuple[int, str]] = []
    for p in paths:
        m = SHARD_ID_RE.search(Path(p).name)
        if m is not None:
            sid = int(m.group(1))
            if start_shard <= sid < end_excl:
                out.append((sid, p))
    out.sort(key=lambda kv: kv[0])
    return [p for _, p in out]


def _list_repo_tars(repo_id: str, start_shard: int, num_shards: int, hf_token: str | None, prefer_original: bool = False) -> list[str]:
    api = HfApi(token=hf_token)
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    if prefer_original:
        tars = [f for f in files if f.startswith("original/") and f.endswith(".tar")]
        if not tars:
            tars = [f for f in files if f.endswith(".tar") and ("data-" in f or "shard" in f)]
    else:
        tars = [f for f in files if f.endswith(".tar") and ("data-" in f or "shard" in f)]
    chosen = _filter_shards(tars, start_shard, num_shards)
    if not chosen and num_shards <= 0:
        chosen = sorted(tars)
    assert chosen, f"No .tar shards found in {repo_id}!"
    return chosen


def _cleanup_cached_tar(local_path: str):
    try:
        p = Path(local_path)
        real_p = p.resolve()
        p.unlink(missing_ok=True)
        if real_p != p and real_p.exists():
            real_p.unlink(missing_ok=True)
    except Exception:
        pass


class ImageOnlyStream:
    """Fast background image streamer supporting local folders, local tars, and HF tar repos."""

    def __init__(
        self,
        sources: list[tuple[str, list[str], float]],  # (repo_or_local, paths, weight)
        crop_size: int = 512,
        hf_token: str | None = None,
        decode_workers: int = 4,
        keep_tar_cache: bool = False,
        seed: int = 42,
    ):
        self.sources = sources
        self.crop_size = crop_size
        self.hf_token = hf_token
        self.decode_workers = max(1, decode_workers)
        self.keep_tar_cache = keep_tar_cache
        self.seed = seed

    def _decode_bytes(self, raw: bytes) -> torch.Tensor | None:
        try:
            im = Image.open(io.BytesIO(raw))
            return random_square_crop_u8(im, crop_size=self.crop_size, hflip=True)
        except Exception:
            return None

    def _iter_source_samples(self, repo_or_local: str, paths: list[str], seed: int, stop_ev: threading.Event):
        is_local = repo_or_local == "__local__"
        dl_pool = ThreadPoolExecutor(max_workers=1)
        dec_pool = ThreadPoolExecutor(max_workers=self.decode_workers)
        cycle = 0
        try:
            while not stop_ev.is_set():
                rng = random.Random(seed + cycle * 10007)
                order = list(paths)
                rng.shuffle(order)

                # Handle loose local image files cleanly
                if is_local and order and not order[0].endswith(".tar"):
                    chunk: list[bytes] = []
                    for img_p in order:
                        if stop_ev.is_set():
                            break
                        try:
                            chunk.append(Path(img_p).read_bytes())
                        except Exception:
                            continue
                        if len(chunk) >= 64:
                            for t in dec_pool.map(self._decode_bytes, chunk):
                                if t is not None:
                                    yield t
                            chunk.clear()
                    if chunk and not stop_ev.is_set():
                        for t in dec_pool.map(self._decode_bytes, chunk):
                            if t is not None:
                                yield t
                    cycle += 1
                    continue

                next_dl = None
                if not is_local and order:
                    next_dl = dl_pool.submit(
                        hf_hub_download, repo_id=repo_or_local, filename=order[0], repo_type="dataset", token=self.hf_token
                    )

                for idx, sp in enumerate(order):
                    if stop_ev.is_set():
                        break
                    local_tar = sp
                    if not is_local:
                        try:
                            local_tar = next_dl.result()
                        except Exception as e:
                            print(f"[stream warn] {repo_or_local}/{sp}: {e}", flush=True)
                            if idx + 1 < len(order):
                                next_dl = dl_pool.submit(
                                    hf_hub_download, repo_id=repo_or_local, filename=order[idx + 1], repo_type="dataset", token=self.hf_token
                                )
                            continue
                        if idx + 1 < len(order):
                            next_dl = dl_pool.submit(
                                hf_hub_download, repo_id=repo_or_local, filename=order[idx + 1], repo_type="dataset", token=self.hf_token
                            )

                    raw_chunk: list[bytes] = []
                    try:
                        with tarfile.open(local_tar, "r") as tf:
                            for m in tf:
                                if stop_ev.is_set():
                                    break
                                if not m.isfile():
                                    continue
                                ext = m.name.rsplit(".", 1)[-1].lower() if "." in m.name else ""
                                if ext not in ("webp", "png", "jpg", "jpeg"):
                                    continue
                                fobj = tf.extractfile(m)
                                if fobj is None:
                                    continue
                                raw_chunk.append(fobj.read())
                                if len(raw_chunk) >= 64:
                                    for t in dec_pool.map(self._decode_bytes, raw_chunk):
                                        if t is not None:
                                            yield t
                                    raw_chunk.clear()
                        if raw_chunk and not stop_ev.is_set():
                            for t in dec_pool.map(self._decode_bytes, raw_chunk):
                                if t is not None:
                                    yield t
                            raw_chunk.clear()
                    except Exception as e:
                        print(f"[stream warn] Error reading {sp}: {e}", flush=True)
                    finally:
                        if not is_local and not self.keep_tar_cache:
                            _cleanup_cached_tar(local_tar)
                cycle += 1
        finally:
            dl_pool.shutdown(wait=False, cancel_futures=True)
            dec_pool.shutdown(wait=False, cancel_futures=True)

    def iter_batches(self, batch_size: int, pin_memory: bool = True, max_prefetch: int = 12):
        stop_ev = threading.Event()
        src_qs = [queue.Queue(maxsize=max(64, batch_size * 4)) for _ in self.sources]
        out_q: queue.Queue = queue.Queue(maxsize=max_prefetch)
        weights = [w for _, _, w in self.sources]
        w_sum = sum(weights)
        probs = [w / w_sum for w in weights]
        cum_probs = []
        acc = 0.0
        for p in probs:
            acc += p
            cum_probs.append(acc)

        def _src_worker(s_idx: int, repo_or_local: str, paths: list[str]):
            q_dst = src_qs[s_idx]
            try:
                for sample in self._iter_source_samples(repo_or_local, paths, self.seed + s_idx * 997, stop_ev):
                    while not stop_ev.is_set():
                        try:
                            q_dst.put(sample, timeout=0.2)
                            break
                        except queue.Full:
                            continue
                    if stop_ev.is_set():
                        break
            except Exception as exc:
                q_dst.put(exc)

        def _mixer():
            rng = random.Random(self.seed + 54321)
            buf: list[torch.Tensor] = []
            try:
                while not stop_ev.is_set():
                    u = rng.random()
                    pick = 0
                    for i, cp in enumerate(cum_probs):
                        if u <= cp:
                            pick = i
                            break
                    item = src_qs[pick].get()
                    if isinstance(item, Exception):
                        raise item
                    buf.append(item)
                    if len(buf) >= batch_size:
                        batch = torch.stack(buf[:batch_size])
                        del buf[:batch_size]
                        if pin_memory:
                            batch = batch.pin_memory()
                        while not stop_ev.is_set():
                            try:
                                out_q.put(batch, timeout=0.2)
                                break
                            except queue.Full:
                                continue
            except Exception as exc:
                out_q.put(exc)

        for i, (r, ps, _) in enumerate(self.sources):
            threading.Thread(target=_src_worker, args=(i, r, ps), daemon=True).start()
        threading.Thread(target=_mixer, daemon=True).start()

        try:
            while True:
                batch = out_q.get()
                if isinstance(batch, Exception):
                    raise batch
                yield batch
        finally:
            stop_ev.set()


# ---------------------------------------------------------------------------
# 3. Losses, Metrics, Validation Grid & Checkpoint Pruning
# ---------------------------------------------------------------------------
def spatial_grad_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx = F.l1_loss(pred[..., :, 1:] - pred[..., :, :-1], target[..., :, 1:] - target[..., :, :-1])
    dy = F.l1_loss(pred[..., 1:, :] - pred[..., :-1, :], target[..., 1:, :] - target[..., :-1, :])
    return 0.5 * (dx + dy)


def latent_recon_loss(pred: torch.Tensor, target: torch.Tensor, grad_w: float = 0.25) -> torch.Tensor:
    p = pred.float()
    t = target.float()
    loss = F.l1_loss(p, t) + 0.5 * F.mse_loss(p, t)
    if grad_w > 0.0:
        loss = loss + grad_w * spatial_grad_l1(p, t)
    return loss


def decoded_pixel_patch_loss(
    vae_flux2: AutoencoderKLFlux2,
    vae_sdxl: AutoencoderKL,
    bridge: SDXLToFlux2Bridge,
    pred_f_norm: torch.Tensor,
    pred_s_norm: torch.Tensor,
    gt_rgb: torch.Tensor,
    crop_lat: int = 16,
    pixel_batch: int = 2,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Decode a small random even-aligned latent patch (`crop_lat x crop_lat` -> `8*crop_lat` RGB,
    default `128x128` on 2 images) through the frozen VAEs with gradient checkpointing so the
    tiny CNN learns which FLUX.2 & SDXL channels matter most perceptually (<0.5 GB VRAM!).
    """
    b, _, lh, lw = pred_f_norm.shape
    pb = min(b, max(1, pixel_batch))
    cl = min(crop_lat, lh, lw)
    cl = max(2, (cl // 2) * 2)  # even for exact FLUX.2 2x2 patchify alignment!

    # Pick random EVEN (y0, x0) so FLUX.2 2x2 BN patch phase stays exact
    max_y2 = max(0, (lh - cl) // 2)
    max_x2 = max(0, (lw - cl) // 2)
    y0 = random.randint(0, max_y2) * 2
    x0 = random.randint(0, max_x2) * 2

    pf_crop = pred_f_norm[:pb, :, y0 : y0 + cl, x0 : x0 + cl]
    ps_crop = pred_s_norm[:pb, :, y0 : y0 + cl, x0 : x0 + cl]
    rgb_crop = gt_rgb[:pb, :, y0 * 8 : (y0 + cl) * 8, x0 * 8 : (x0 + cl) * 8].float()

    raw_f = bridge.denormalize_flux2(pf_crop).to(amp_dtype)
    raw_s = bridge.denormalize_sdxl(ps_crop).to(amp_dtype)

    def _dec_f(z):
        return vae_flux2.decode(z, return_dict=False)[0]

    def _dec_s(z):
        return vae_sdxl.decode(z, return_dict=False)[0]

    with torch.amp.autocast(gt_rgb.device.type, dtype=amp_dtype, enabled=(gt_rgb.device.type == "cuda")):
        rec_f = checkpoint(_dec_f, raw_f, use_reentrant=False).float()
        rec_s = checkpoint(_dec_s, raw_s, use_reentrant=False).float()

    loss_pf = F.l1_loss(rec_f, rgb_crop) + 0.25 * spatial_grad_l1(rec_f, rgb_crop)
    loss_ps = F.l1_loss(rec_s, rgb_crop) + 0.25 * spatial_grad_l1(rec_s, rgb_crop)
    return loss_pf, loss_ps


def _tensor_to_pils(x: torch.Tensor) -> list[Image.Image]:
    imgs = (x.float() * 0.5 + 0.5).clamp(0.0, 1.0)
    arrs = (imgs.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype("uint8")
    return [Image.fromarray(a) for a in arrs]


def _psnr_db(pred_m11: torch.Tensor, gt_m11: torch.Tensor) -> float:
    p = (pred_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)
    g = (gt_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)
    mse = F.mse_loss(p, g).item()
    return 10.0 * math.log10(1.0 / max(mse, 1e-10))


@torch.no_grad()
def run_validation(
    bridge_eval: SDXLToFlux2Bridge,
    vae_sdxl: AutoencoderKL,
    vae_flux2: AutoencoderKLFlux2,
    val_u8: torch.Tensor,
    out_dir: Path,
    step: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> tuple[Path, dict[str, float]]:
    """
    Render 5-column visual grid on held-out images:
      [GT | SDXL Recon | SDXL -> CNN -> FLUX.2 | FLUX.2 Recon | FLUX.2 -> CNN -> SDXL]
    """
    bridge_eval.eval()
    rgb = val_u8.to(device=device, dtype=amp_dtype) / 127.5 - 1.0
    n, _, h, w = rgb.shape

    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        z_s_raw = vae_sdxl.encode(rgb).latent_dist.mode()
        z_f_raw = vae_flux2.encode(rgb).latent_dist.mode()

        gt_s = bridge_eval.normalize_sdxl(z_s_raw.float())
        gt_f = bridge_eval.normalize_flux2(z_f_raw.float())

        pred_f = bridge_eval.encode(gt_s.to(amp_dtype)).float()
        pred_s = bridge_eval.decode(gt_f.to(amp_dtype)).float()

        s_rec = torch.cat([vae_sdxl.decode(z.unsqueeze(0)).sample for z in z_s_raw], dim=0)
        f_rec = torch.cat([vae_flux2.decode(z.unsqueeze(0)).sample for z in z_f_raw], dim=0)
        s2f_raw = bridge_eval.denormalize_flux2(pred_f).to(amp_dtype)
        f2s_raw = bridge_eval.denormalize_sdxl(pred_s).to(amp_dtype)
        s2f_img = torch.cat([vae_flux2.decode(z.unsqueeze(0)).sample for z in s2f_raw], dim=0)
        f2s_img = torch.cat([vae_sdxl.decode(z.unsqueeze(0)).sample for z in f2s_raw], dim=0)

    metrics = {
        "val/s2f_lat_mse": F.mse_loss(pred_f, gt_f).item(),
        "val/f2s_lat_mse": F.mse_loss(pred_s, gt_s).item(),
        "val/s2f_cos": F.cosine_similarity(pred_f.flatten(1), gt_f.flatten(1), dim=1).mean().item(),
        "val/f2s_cos": F.cosine_similarity(pred_s.flatten(1), gt_s.flatten(1), dim=1).mean().item(),
        "val/s2f_psnr_vs_gt": _psnr_db(s2f_img, rgb),
        "val/s2f_psnr_vs_sdxl": _psnr_db(s2f_img, s_rec),
        "val/f2s_psnr_vs_gt": _psnr_db(f2s_img, rgb),
        "val/sdxl_vae_psnr": _psnr_db(s_rec, rgb),
        "val/flux2_vae_psnr": _psnr_db(f_rec, rgb),
    }

    cols = [
        ("GT Image", _tensor_to_pils(rgb)),
        (f"SDXL Recon ({metrics['val/sdxl_vae_psnr']:.1f}dB)", _tensor_to_pils(s_rec)),
        (f"SDXL->CNN->FLUX2 ({metrics['val/s2f_psnr_vs_gt']:.1f}dB)", _tensor_to_pils(s2f_img)),
        (f"FLUX2 Recon ({metrics['val/flux2_vae_psnr']:.1f}dB)", _tensor_to_pils(f_rec)),
        (f"FLUX2->CNN->SDXL ({metrics['val/f2s_psnr_vs_gt']:.1f}dB)", _tensor_to_pils(f2s_img)),
    ]

    header_h = 28
    grid = Image.new("RGB", (w * len(cols), header_h + h * n), (18, 18, 22))
    draw = ImageDraw.Draw(grid)
    for c_idx, (title, pils) in enumerate(cols):
        draw.text((c_idx * w + 10, 7), title, fill=(240, 240, 245))
        for r_idx, im in enumerate(pils):
            grid.paste(im, (c_idx * w, header_h + r_idx * h))

    grid_path = out_dir / f"val_step_{step:06d}_grid.jpg"
    grid.save(grid_path, "JPEG", quality=92, optimize=True)
    print(
        f"[val step={step}] s2f={metrics['val/s2f_psnr_vs_gt']:.2f}dB (cos={metrics['val/s2f_cos']:.4f}) | "
        f"f2s={metrics['val/f2s_psnr_vs_gt']:.2f}dB (cos={metrics['val/f2s_cos']:.4f}) | "
        f"vaes: sdxl={metrics['val/sdxl_vae_psnr']:.1f}dB flux2={metrics['val/flux2_vae_psnr']:.1f}dB -> {grid_path.name}",
        flush=True,
    )
    return grid_path, metrics


def clean_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in sd.items()}


def prune_old_checkpoints(out_dir: Path, keep_last_n: int, prefix: str = "sdxl_flux2_bridge_") -> list[str]:
    if keep_last_n <= 0:
        return []
    tagged = [
        p for p in out_dir.glob(f"{prefix}*.safetensors")
        if p.is_file() and not p.name.endswith("_latest.safetensors")
    ]
    if len(tagged) <= keep_last_n:
        return []
    tagged.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    removed = []
    for old_p in tagged[keep_last_n:]:
        try:
            old_p.unlink(missing_ok=True)
            removed.append(old_p.name)
        except Exception:
            pass
    return removed


# ---------------------------------------------------------------------------
# 4. CLI & Main Training Loop
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Train ~1M+1M CNN bridge converting EQ-SDXL/SDXL <-> FLUX.2 latents")
    # VAEs
    p.add_argument("--sdxl_vae_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime", help="SDXL / EQ-SDXL VAE repo (or e.g. stabilityai/sdxl-vae)")
    p.add_argument("--sdxl_vae_subfolder", type=str, default="vae", help="Subfolder for SDXL VAE ('' if root)")
    p.add_argument("--flux2_vae_repo", type=str, default="black-forest-labs/FLUX.2-dev", help="FLUX.2 VAE repo")
    p.add_argument("--flux2_vae_subfolder", type=str, default="vae", help="Subfolder for FLUX.2 VAE")
    p.add_argument("--vae_sample_mode", type=str, default="mode", choices=["mode", "sample"], help="mode() = clean deterministic mean (recommended)")

    # Tiny CNN Architecture (~0.97M encoder + ~0.97M decoder at hidden=112, blocks=4)
    p.add_argument("--hidden_dim", type=int, default=112, help="CNN hidden channels (112 x 4 blocks -> ~0.97M enc + ~0.97M dec)")
    p.add_argument("--num_blocks", type=int, default=4, help="Residual blocks per direction")
    p.add_argument("--dilations", type=str, default="1,2,2,1", help="Comma-separated dilations per block")

    # Data Sources (zero-disk HF tar streaming or local dir)
    p.add_argument("--hf_repo", type=str, default="Shio-Koube/Anima-gen", help="Primary WDS image repo (set '' to disable)")
    p.add_argument("--start_shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=80)
    p.add_argument("--danbooru_repo", type=str, default="nyanko-devs/danbooru2026", help="Optional real Danbooru2026 image repo (set '' to disable)")
    p.add_argument("--danbooru_ratio", type=float, default=0.5, help="Mix ratio from Danbooru2026")
    p.add_argument("--danbooru_num_shards", type=int, default=0, help="0 = all original/data-*.tar shards")
    p.add_argument("--local_dir", type=str, default="", help="Optional local directory of .tar shards or images (overrides HF repos)")
    p.add_argument("--crop_size", type=int, default=512, help="Square crop pixel resolution (divisible by 16)")
    p.add_argument("--decode_workers", type=int, default=4)
    p.add_argument("--keep_tar_cache", action="store_true", default=False)

    # Loss Weights
    p.add_argument("--grad_loss_weight", type=float, default=0.25, help="Spatial gradient L1 weight in latent space")
    p.add_argument("--cycle_weight", type=float, default=0.25, help="Cycle consistency weight (SDXL->FLUX2->SDXL & FLUX2->SDXL->FLUX2)")
    p.add_argument("--pixel_loss_weight", type=float, default=0.5, help="Decoded 128x128 RGB patch loss weight through frozen VAEs (0 = latent-only)")
    p.add_argument("--pixel_crop_lat", type=int, default=16, help="Latent patch size for decoded-pixel loss (16 -> 128x128 RGB)")
    p.add_argument("--pixel_batch", type=int, default=2, help="How many images per batch get decoded-pixel patch loss")

    # Optimization & Runtime
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min_lr", type=float, default=1e-5)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--compile", action="store_true", default=True)
    p.add_argument("--no_compile", dest="compile", action="store_false")
    p.add_argument("--compile_vae", action="store_true", default=True)
    p.add_argument("--no_compile_vae", dest="compile_vae", action="store_false")

    # Checkpointing, Val & Logging
    p.add_argument("--resume", type=str, default="", help="Optional sdxl_flux2_bridge_*.safetensors to resume")
    p.add_argument("--val_num_images", type=int, default=4)
    p.add_argument("--val_every", type=int, default=500)
    p.add_argument("--save_every", type=int, default=2000)
    p.add_argument("--keep_last_n", type=int, default=3)
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--out_dir", type=str, default="./outputs/sdxl_flux2_bridge")
    p.add_argument("--wandb_project", type=str, default="")
    p.add_argument("--wandb_run_name", type=str, default="")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    assert args.crop_size % 16 == 0, f"--crop_size must be divisible by 16, got {args.crop_size}"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        bf16_ok = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(device)[0] >= 8
        amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    else:
        amp_dtype = torch.float32

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or get_token()

    wb = None
    if args.wandb_project:
        import wandb
        wb = wandb.init(project=args.wandb_project, name=args.wandb_run_name or None, config=vars(args))

    # 1. Load Frozen SDXL / EQ-SDXL VAE and FLUX.2 VAE
    print(f"Loading SDXL VAE from {args.sdxl_vae_repo} (subfolder={args.sdxl_vae_subfolder!r})...", flush=True)
    sdxl_kw = {"torch_dtype": amp_dtype}
    if args.sdxl_vae_subfolder:
        sdxl_kw["subfolder"] = args.sdxl_vae_subfolder
    vae_sdxl = AutoencoderKL.from_pretrained(args.sdxl_vae_repo, **sdxl_kw).to(device).eval().requires_grad_(False)
    sdxl_mean, sdxl_std = get_sdxl_stats(vae_sdxl, device, torch.float32)

    print(f"Loading FLUX.2 VAE from {args.flux2_vae_repo} (subfolder={args.flux2_vae_subfolder!r})...", flush=True)
    f2_kw = {"torch_dtype": amp_dtype}
    if args.flux2_vae_subfolder:
        f2_kw["subfolder"] = args.flux2_vae_subfolder
    vae_flux2 = AutoencoderKLFlux2.from_pretrained(args.flux2_vae_repo, **f2_kw).to(device).eval().requires_grad_(False)
    f2_bn_mean, f2_bn_std = get_flux2_bn_stats(vae_flux2, device, torch.float32)

    if args.compile_vae and device.type == "cuda":
        print("Compiling frozen SDXL & FLUX.2 VAE encoders...", flush=True)
        vae_sdxl.encoder = torch.compile(vae_sdxl.encoder, mode="default")
        vae_flux2.encoder = torch.compile(vae_flux2.encoder, mode="default")

    # 2. Build Tiny ~1M + ~1M CNN Bridge
    dilations = tuple(int(x.strip()) for x in args.dilations.split(",") if x.strip())
    bridge = SDXLToFlux2Bridge(
        sdxl_channels=int(getattr(vae_sdxl.config, "latent_channels", 4)),
        flux2_channels=int(getattr(vae_flux2.config, "latent_channels", 32)),
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        dilations=dilations,
    ).to(device)
    bridge.set_stats(sdxl_mean, sdxl_std, f2_bn_mean, f2_bn_std)

    if args.resume:
        sd = clean_state_dict(load_file(args.resume, device="cpu"))
        bridge.load_state_dict(sd, strict=True)
        print(f"Resumed SDXLToFlux2Bridge from {args.resume}", flush=True)

    enc_p = sum(p.numel() for p in bridge.encoder.parameters())
    dec_p = sum(p.numel() for p in bridge.decoder.parameters())
    print(
        f"[arch] SDXLToFlux2Bridge | encoder={enc_p / 1e6:.3f}M | decoder={dec_p / 1e6:.3f}M | "
        f"total={(enc_p + dec_p) / 1e6:.3f}M | hidden={args.hidden_dim} x {args.num_blocks} blocks (dilations={dilations})",
        flush=True,
    )
    (out_dir / "bridge_config.json").write_text(
        json.dumps(
            {
                "sdxl_channels": bridge.sdxl_channels,
                "flux2_channels": bridge.flux2_channels,
                "hidden_dim": args.hidden_dim,
                "num_blocks": args.num_blocks,
                "dilations": list(dilations),
                "sdxl_vae_repo": args.sdxl_vae_repo,
                "sdxl_vae_subfolder": args.sdxl_vae_subfolder,
                "flux2_vae_repo": args.flux2_vae_repo,
                "flux2_vae_subfolder": args.flux2_vae_subfolder,
                "encoder_params": enc_p,
                "decoder_params": dec_p,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    ema_bridge = copy.deepcopy(bridge).eval().requires_grad_(False)
    if args.compile and device.type == "cuda":
        bridge.encoder = torch.compile(bridge.encoder, mode="default")
        bridge.decoder = torch.compile(bridge.decoder, mode="default")

    # 3. Build Zero-Disk Image Stream
    sources: list[tuple[str, list[str], float]] = []
    if args.local_dir and Path(args.local_dir).is_dir():
        ld = Path(args.local_dir)
        tars = sorted(str(p) for p in ld.glob("*.tar"))
        if tars:
            sources.append(("__local__", tars, 1.0))
        else:
            imgs = sorted(
                str(p) for p in ld.rglob("*")
                if p.is_file() and p.suffix.lower() in (".webp", ".png", ".jpg", ".jpeg")
            )
            assert imgs, f"No .tar or image files found in {args.local_dir}!"
            sources.append(("__local__", imgs, 1.0))
    else:
        if args.hf_repo and args.hf_repo.strip():
            a_tars = _list_repo_tars(args.hf_repo, args.start_shard, args.num_shards, hf_token, prefer_original=False)
            w_a = 1.0 - args.danbooru_ratio if (args.danbooru_repo and args.danbooru_ratio > 0.0) else 1.0
            if w_a > 0.0:
                sources.append((args.hf_repo, a_tars, w_a))
                print(f"[data] {args.hf_repo}: {len(a_tars)} shards (weight={w_a:.2f})", flush=True)
        if args.danbooru_repo and args.danbooru_repo.strip() and args.danbooru_ratio > 0.0:
            d_tars = _list_repo_tars(args.danbooru_repo, 0, args.danbooru_num_shards, hf_token, prefer_original=True)
            sources.append((args.danbooru_repo, d_tars, args.danbooru_ratio))
            print(f"[data] {args.danbooru_repo}: {len(d_tars)} shards (weight={args.danbooru_ratio:.2f})", flush=True)
    assert sources, "No image sources configured!"

    stream = ImageOnlyStream(
        sources=sources,
        crop_size=args.crop_size,
        hf_token=hf_token,
        decode_workers=args.decode_workers,
        keep_tar_cache=args.keep_tar_cache,
        seed=args.seed,
    )
    batch_iter = iter(stream.iter_batches(batch_size=args.batch_size, pin_memory=(device.type == "cuda")))

    # Grab fixed held-out validation images first
    val_batch = next(batch_iter)[: args.val_num_images].clone()
    print(f"[val] Held out {val_batch.shape[0]} fixed validation images ({args.crop_size}x{args.crop_size}).", flush=True)

    # 4. Optimizer & Cosine Schedule
    optimizer = torch.optim.AdamW(
        bridge.parameters(),
        lr=args.lr,
        betas=(0.9, 0.99),
        weight_decay=args.weight_decay,
        fused=(device.type == "cuda"),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    def _get_lr(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        prog = min(1.0, max(0.0, prog))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    @torch.no_grad()
    def _update_ema(step: int):
        d = min(args.ema_decay, (1.0 + step) / (10.0 + step))
        w = 1.0 - d
        src = clean_state_dict(dict(bridge.named_parameters()))
        for k, ep in ema_bridge.named_parameters():
            ep.lerp_(src[k].detach().to(ep), w)

    def _save_ckpt(tag: str):
        sd = clean_state_dict(ema_bridge.state_dict())
        for fname in ("sdxl_flux2_bridge_latest.safetensors", f"sdxl_flux2_bridge_{tag}.safetensors"):
            dst = out_dir / fname
            tmp = out_dir / f"{fname}.tmp"
            save_file(sd, str(tmp))
            os.replace(tmp, dst)
        pruned = prune_old_checkpoints(out_dir, keep_last_n=args.keep_last_n)
        p_msg = f" | pruned {pruned}" if pruned else ""
        print(f"[ckpt] Saved sdxl_flux2_bridge_{tag}.safetensors ({os.path.getsize(out_dir / 'sdxl_flux2_bridge_latest.safetensors') / 1e6:.2f} MB){p_msg}", flush=True)

    # 5. Main Training Loop
    bridge.train()
    ema_loss = None
    t0 = time.time()
    imgs_win = 0
    pbar = tqdm(range(1, args.steps + 1), desc="SDXL<->FLUX2 CNN", dynamic_ncols=True)

    for step in pbar:
        cur_lr = _get_lr(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        u8_b = next(batch_iter).to(device=device, non_blocking=True)
        rgb_b = u8_b.to(dtype=amp_dtype).mul_(1.0 / 127.5).sub_(1.0)

        with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            ds = vae_sdxl.encode(rgb_b).latent_dist
            df = vae_flux2.encode(rgb_b).latent_dist
            z_s_raw = ds.mode() if args.vae_sample_mode == "mode" else ds.sample()
            z_f_raw = df.mode() if args.vae_sample_mode == "mode" else df.sample()
            gt_s = bridge.normalize_sdxl(z_s_raw.float())
            gt_f = bridge.normalize_flux2(z_f_raw.float())

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            pred_f = bridge.encode(gt_s.to(amp_dtype))
            pred_s = bridge.decode(gt_f.to(amp_dtype))

        l_s2f = latent_recon_loss(pred_f, gt_f, grad_w=args.grad_loss_weight)
        l_f2s = latent_recon_loss(pred_s, gt_s, grad_w=args.grad_loss_weight)
        total_loss = l_s2f + l_f2s

        if args.cycle_weight > 0.0:
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                cyc_s = bridge.decode(pred_f)
                cyc_f = bridge.encode(pred_s)
            l_cyc = F.l1_loss(cyc_s.float(), gt_s) + F.l1_loss(cyc_f.float(), gt_f)
            total_loss = total_loss + args.cycle_weight * l_cyc
        else:
            l_cyc = total_loss.new_zeros(())

        if args.pixel_loss_weight > 0.0:
            l_pix_f, l_pix_s = decoded_pixel_patch_loss(
                vae_flux2,
                vae_sdxl,
                bridge,
                pred_f,
                pred_s,
                rgb_b,
                crop_lat=args.pixel_crop_lat,
                pixel_batch=args.pixel_batch,
                amp_dtype=amp_dtype,
            )
            l_pix = l_pix_f + l_pix_s
            total_loss = total_loss + args.pixel_loss_weight * l_pix
        else:
            l_pix = total_loss.new_zeros(())

        scaler.scale(total_loss).backward()
        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(bridge.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        _update_ema(step)

        imgs_win += u8_b.shape[0]
        if step % args.log_every == 0 or step == 1:
            lv = float(total_loss.item())
            sf = float(l_s2f.item())
            fs = float(l_f2s.item())
            cv = float(l_cyc.item())
            pv = float(l_pix.item())
            ema_loss = lv if ema_loss is None else 0.96 * ema_loss + 0.04 * lv
            dt = max(time.time() - t0, 1e-6)
            ips = imgs_win / dt
            t0 = time.time()
            imgs_win = 0
            pbar.set_postfix(
                ema=f"{ema_loss:.4f}",
                s2f=f"{sf:.3f}",
                f2s=f"{fs:.3f}",
                cyc=f"{cv:.3f}",
                pix=f"{pv:.3f}",
                ips=f"{ips:.1f}",
            )
            if wb is not None:
                wb.log(
                    {
                        "train/loss": lv,
                        "train/ema_loss": ema_loss,
                        "train/l_s2f": sf,
                        "train/l_f2s": fs,
                        "train/l_cyc": cv,
                        "train/l_pix": pv,
                        "train/lr": cur_lr,
                        "train/img_per_sec": ips,
                    },
                    step=step,
                )

        if args.val_every > 0 and (step % args.val_every == 0 or step == 1):
            g_path, val_m = run_validation(
                ema_bridge, vae_sdxl, vae_flux2, val_batch, out_dir, step, device, amp_dtype
            )
            if wb is not None:
                import wandb
                wb.log({"val/grid": wandb.Image(str(g_path), caption=f"Step {step}"), **val_m}, step=step)

        if args.save_every > 0 and step % args.save_every == 0:
            _save_ckpt(f"step_{step:06d}")

    _save_ckpt(f"final_step_{args.steps:06d}")
    if wb is not None:
        wb.finish()
    print(f"Done! Checkpoints saved in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
