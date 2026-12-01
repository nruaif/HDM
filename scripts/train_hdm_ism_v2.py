"""
HDM v2 Trainer: Improved Shortcut Models (iSM, arXiv:2510.21250v1 / NeurIPS 2025)
+ HDM Shifted Square Crop ("patch training", TechReport Sec. 3.5)
on Native EQ-SDXL 4ch (HDM-xut-340M, p=2) + MMDiT4 + 3-layer Qwen3-0.6B TE.

Default dataset slice: 80 shards `data-0120.tar .. data-0199.tar` from `Shio-Koube/Anima-gen`
(1.2M images at 15k/shard; zero-disk Xet streaming + GPU-compiled EQ-SDXL-VAE encoder, OR
optional pre-encoded latent mode via `--latents_repo`).

Why Shifted Square Crop + iSM pair cleanly:
  - Every aspect ratio (9:16 .. 16:9) crops to a uniform `512x512` -> `[4, 64, 64]` latent
    with token-aligned `make_cropped_pos(...)` + `log_ar = log(W/H)` conditioning.
  - Uniform `[4, 64, 64]` power-of-2 latents unlock:
      1. Exact 5-level dyadic 2D Haar DWT Wavelet Packet Loss (`64->32->16->8->4->2`).
      2. Cross-AR global Scaling Optimal Transport (sOT, `K=32` -> `512` pooled samples).
      3. Single static-shape `torch.compile` forward pass covering `L_velocity + L_guidance + L_consistency`.
  - Twin EMA (`ema_target=0.95` for consistency/guidance targets, `ema_infer=0.9999` FP32 for eval/ckpts).
  - Single-NFE-per-step Intrinsic Guidance validation at `1, 2, 4, 8` steps + multi-AR check.

Usage:
    python3 -u scripts/train_hdm_ism_v2.py \
        --hf_repo Shio-Koube/Anima-gen \
        --start_shard 120 \
        --num_shards 80 \
        --crop_size 512 \
        --batch_size 16 \
        --ot_scale 32 \
        --wavelet_levels 5 \
        --out_dir /data/outputs/hdm_ism_v2 \
        --wandb_project hdm-ism-v2 \
        --wandb_run_name eqsdxl-mmdit4-te3-ism-crop-120_199
"""

import argparse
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
from collections import defaultdict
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
from diffusers import AutoencoderKL
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import get_token
from PIL import Image, ImageDraw
from safetensors.torch import load_file, save_file
from tqdm import tqdm
from transformers import AutoTokenizer, Qwen3Model

import xut.env
xut.env.TORCH_COMPILE = False
from xut.modules.axial_rope import make_axial_pos_no_cache, make_cropped_pos
from xut.modules.ism import (
    MultiLevelWaveletLoss,
    TwinEMA,
    clean_model_state_dict,
    compute_ism_batch_step,
    sample_ism_euler,
    solve_ot_noise_pairing,
)
from xut.optim import CautiousAdamW
from xut.xut import XUDiT


VAL_PROMPTS = [
    (
        "1girl, solo, silver hair, blue eyes, white sundress, sunflower field, "
        "blue sky, clouds, wind, smile, looking at viewer, masterpiece, newest, general, safe"
    ),
    (
        "1girl, solo, witch hat, library, floating books, warm candlelight, "
        "cozy atmosphere, detailed background, masterpiece, newest, general, safe"
    ),
    (
        "1girl, solo, school uniform, standing on train station platform, sunset, "
        "golden hour, lens flare, anime scenery, masterpiece, newest, general, safe"
    ),
    (
        "1boy, 1girl, sitting at a cafe table, coffee cups, rain outside window, "
        "warm indoor lighting, slice of life, masterpiece, newest, general, safe"
    ),
]

SHARD_ID_RE = re.compile(r"data-(\d+)")


# ---------------------------------------------------------------------------
# 1. EQ-SDXL-VAE Helpers & HDM Shifted Square Crop ("Patch Training")
# ---------------------------------------------------------------------------
def get_eq_sdxl_stats(vae: AutoencoderKL, device: torch.device, dtype: torch.dtype):
    mean = torch.tensor(vae.config.latents_mean, device=device, dtype=dtype).view(1, -1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device, dtype=dtype).view(1, -1, 1, 1)
    return mean, std


@torch.no_grad()
def encode_eq_sdxl_u8(
    vae: AutoencoderKL,
    u8_imgs: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    amp_dtype: torch.dtype,
    sample_mode: str = "sample",
) -> torch.Tensor:
    """Compact uint8 `[B, 3, H, W]` on GPU -> normalized EQ-SDXL `[B, 4, H/8, W/8]` FP32."""
    x = u8_imgs.to(dtype=amp_dtype).mul_(1.0 / 127.5).sub_(1.0)
    with torch.amp.autocast(u8_imgs.device.type, dtype=amp_dtype, enabled=(u8_imgs.device.type == "cuda")):
        dist = vae.encode(x).latent_dist
        z = dist.sample() if sample_mode == "sample" else dist.mode()
    return ((z.float() - mean.float()) / std.float())


@torch.no_grad()
def decode_eq_sdxl(
    vae: AutoencoderKL, latents: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
) -> list[Image.Image]:
    """Normalized `[B, 4, H/8, W/8]` -> list of PIL.Image."""
    latents = latents.to(mean.dtype) * std + mean
    imgs = torch.cat([vae.decode(z.unsqueeze(0)).sample for z in latents], dim=0)
    imgs = (imgs.float() / 2.0 + 0.5).clamp(0.0, 1.0)
    imgs = (imgs.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype("uint8")
    return [Image.fromarray(arr) for arr in imgs]


def composite_rgb(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return img.convert("RGB")


def normalize_anima_caption(raw: str, tag_shuffle: bool = True, tag_dropout: float = 0.1) -> str:
    """Convert Anima `@artist` tags to HDM's plain `artist` format + shuffle/drop general tags."""
    tags = [t.strip() for t in raw.split(",") if t.strip()]
    clean = [t[1:] if t.startswith("@") else t for t in tags]
    if tag_shuffle and len(clean) > 2:
        head, tail = clean[:2], clean[2:]
        random.shuffle(tail)
        clean = head + tail
    if tag_dropout > 0.0 and len(clean) > 3:
        kept = [t for t in clean if random.random() > tag_dropout]
        if kept:
            clean = kept
    return ", ".join(clean)


_CROP_POS_CACHE: dict[tuple[int, int, int, int], torch.Tensor] = {}


def get_cached_cropped_pos(crop_h_tok: int, crop_w_tok: int, target_h_tok: int, target_w_tok: int) -> torch.Tensor:
    """Cached token-level Shifted Square Crop position map `[S*S, 2]` (CPU FP32)."""
    key = (crop_h_tok, crop_w_tok, target_h_tok, target_w_tok)
    pm = _CROP_POS_CACHE.get(key)
    if pm is None:
        pm = make_cropped_pos(crop_h_tok, crop_w_tok, target_h_tok, target_w_tok)
        _CROP_POS_CACHE[key] = pm
    return pm


def shifted_square_crop_pil(
    img: Image.Image,
    crop_size: int = 512,
    token_stride: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """
    HDM Shifted Square Crop (TechReport Sec. 3.5):
      1. Resize shortest side to `crop_size` (no-op when already 512px shortest side!).
      2. Snap `(target_h, target_w)` down to multiples of `token_stride` (`16` for EQ-SDXL p=2).
      3. Sample a random token-aligned `crop_size x crop_size` square crop.
      4. Return `(u8_crop [3, S, S], pos_map [(S/16)^2, 2], log_ar)`.
    """
    img = composite_rgb(img)
    w, h = img.size
    if min(w, h) != crop_size:
        scale = float(crop_size) / float(min(w, h))
        new_w = max(crop_size, int(round(w * scale)))
        new_h = max(crop_size, int(round(h * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
        w, h = new_w, new_h

    target_w = max(crop_size, (w // token_stride) * token_stride)
    target_h = max(crop_size, (h // token_stride) * token_stride)
    if target_w != w or target_h != h:
        # Center-trim the sub-16px remainder cleanly
        x0 = (w - target_w) // 2
        y0 = (h - target_h) // 2
        img = img.crop((x0, y0, x0 + target_w, y0 + target_h))

    log_ar = math.log(float(target_w) / float(target_h))
    crop_h_tok, crop_w_tok = 0, 0
    if target_h > target_w:
        max_steps = (target_h - target_w) // token_stride
        crop_h_tok = random.randint(0, max_steps) if max_steps > 0 else 0
        y0 = crop_h_tok * token_stride
        img = img.crop((0, y0, crop_size, y0 + crop_size))
    elif target_w > target_h:
        max_steps = (target_w - target_h) // token_stride
        crop_w_tok = random.randint(0, max_steps) if max_steps > 0 else 0
        x0 = crop_w_tok * token_stride
        img = img.crop((x0, 0, x0 + crop_size, crop_size))

    arr = np.asarray(img, dtype=np.uint8).transpose(2, 0, 1).copy()
    u8_crop = torch.from_numpy(arr)
    pos_map = get_cached_cropped_pos(
        crop_h_tok, crop_w_tok, target_h // token_stride, target_w // token_stride
    )
    return u8_crop, pos_map, log_ar


def shifted_square_crop_latent(
    z: torch.Tensor,
    crop_lat_size: int = 64,
    patch_size: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """
    On-the-fly HDM Shifted Square Crop directly in latent space `[4, lat_h, lat_w]`:
    extracts a random patch-aligned `[4, crop_lat_size, crop_lat_size]` crop + `pos_map` + `log_ar`.
    """
    _, lat_h, lat_w = z.shape
    lat_h = (lat_h // patch_size) * patch_size
    lat_w = (lat_w // patch_size) * patch_size
    z = z[:, :lat_h, :lat_w]
    if min(lat_h, lat_w) < crop_lat_size:
        scale = float(crop_lat_size) / float(min(lat_h, lat_w))
        new_h = max(crop_lat_size, int(round(lat_h * scale / patch_size)) * patch_size)
        new_w = max(crop_lat_size, int(round(lat_w * scale / patch_size)) * patch_size)
        z = F.interpolate(z.unsqueeze(0).float(), size=(new_h, new_w), mode="bilinear", align_corners=False).squeeze(0).to(z.dtype)
        lat_h, lat_w = new_h, new_w

    log_ar = math.log(float(lat_w) / float(lat_h))
    crop_h_tok, crop_w_tok = 0, 0
    if lat_h > lat_w:
        max_steps = (lat_h - lat_w) // patch_size
        crop_h_tok = random.randint(0, max_steps) if max_steps > 0 else 0
        y0 = crop_h_tok * patch_size
        z_crop = z[:, y0 : y0 + crop_lat_size, :crop_lat_size]
    elif lat_w > lat_h:
        max_steps = (lat_w - lat_h) // patch_size
        crop_w_tok = random.randint(0, max_steps) if max_steps > 0 else 0
        x0 = crop_w_tok * patch_size
        z_crop = z[:, :crop_lat_size, x0 : x0 + crop_lat_size]
    else:
        z_crop = z[:, :crop_lat_size, :crop_lat_size]

    pos_map = get_cached_cropped_pos(
        crop_h_tok, crop_w_tok, lat_h // patch_size, lat_w // patch_size
    )
    return z_crop.contiguous(), pos_map, log_ar


# ---------------------------------------------------------------------------
# 2. Shard-Range Resolver (Shards 120..199) & Zero-Disk Xet Streaming Loader
# ---------------------------------------------------------------------------
def extract_shard_id(path_str: str) -> int | None:
    m = SHARD_ID_RE.search(Path(path_str).name)
    return int(m.group(1)) if m else None


def filter_shard_range(paths: list[str], start_shard: int, num_shards: int) -> list[str]:
    """Select shards whose numeric ID falls in `[start_shard, start_shard + num_shards)`."""
    end_excl = start_shard + num_shards if num_shards > 0 else 10**9
    selected: list[tuple[int, str]] = []
    for p in paths:
        sid = extract_shard_id(p)
        if sid is not None and start_shard <= sid < end_excl:
            selected.append((sid, p))
    selected.sort(key=lambda kv: kv[0])
    return [p for _, p in selected]


def list_wds_shard_range(
    hf_repo: str,
    local_wds_dir: str,
    start_shard: int,
    num_shards: int,
    hf_token: str | None,
) -> tuple[bool, list[str]]:
    if local_wds_dir and Path(local_wds_dir).is_dir():
        all_tars = sorted(str(p) for p in Path(local_wds_dir).glob("*.tar"))
        chosen = filter_shard_range(all_tars, start_shard, num_shards)
        if not chosen:
            chosen = all_tars[start_shard : start_shard + num_shards] if num_shards > 0 else all_tars
        assert chosen, f"No .tar shards matching [{start_shard}..{start_shard + num_shards - 1}] in {local_wds_dir}!"
        return True, chosen

    api = HfApi(token=hf_token)
    all_files = [
        f for f in api.list_repo_files(repo_id=hf_repo, repo_type="dataset")
        if f.endswith(".tar") and ("data-" in f or "shard" in f)
    ]
    chosen = filter_shard_range(all_files, start_shard, num_shards)
    assert chosen, (
        f"No .tar shards found in {hf_repo} for range [{start_shard:04d}..{start_shard + num_shards - 1:04d}]! "
        f"(Total tar files in repo: {len(all_files)})"
    )
    return False, chosen


def _download_tar_xet(hf_repo: str, rel_path: str, hf_token: str | None) -> str:
    return hf_hub_download(repo_id=hf_repo, filename=rel_path, repo_type="dataset", token=hf_token)


def _cleanup_cached_tar(local_path: str):
    try:
        p = Path(local_path)
        real_p = p.resolve()
        p.unlink(missing_ok=True)
        if real_p != p and real_p.exists():
            real_p.unlink(missing_ok=True)
    except Exception:
        pass


class StreamingShiftedCropLoader:
    """
    Zero-disk Xet-accelerated WebDataset streamer with:
      - Background pre-download of the next shard (`ThreadPoolExecutor(1)`) so shards never stall.
      - Parallel PIL decode + HDM Shifted Square Crop (`decode_workers` threads).
      - Yields uniform `[B, 3, crop_size, crop_size]` uint8 batches + `pos_map` + `log_ar` + captions.
    """

    def __init__(
        self,
        is_local: bool,
        hf_repo: str,
        shard_paths: list[str],
        crop_size: int = 512,
        token_stride: int = 16,
        tag_dropout: float = 0.1,
        hf_token: str | None = None,
        decode_workers: int = 4,
        keep_tar_cache: bool = False,
        refresh_fn=None,
    ):
        self.is_local = is_local
        self.hf_repo = hf_repo
        self.shard_paths = list(shard_paths)
        self.crop_size = crop_size
        self.token_stride = token_stride
        self.tag_dropout = tag_dropout
        self.hf_token = hf_token
        self.decode_workers = max(1, int(decode_workers))
        self.keep_tar_cache = bool(keep_tar_cache)
        self.refresh_fn = refresh_fn

    def _decode_one(self, pair: tuple[bytes, bytes]):
        img_bytes, txt_bytes = pair
        try:
            im = Image.open(io.BytesIO(img_bytes))
            u8_crop, pos_map, log_ar = shifted_square_crop_pil(
                im, crop_size=self.crop_size, token_stride=self.token_stride
            )
            raw_cap = txt_bytes.decode("utf-8", errors="replace").strip()
            cap = normalize_anima_caption(raw_cap, tag_shuffle=True, tag_dropout=self.tag_dropout)
            return u8_crop, pos_map, log_ar, cap
        except Exception:
            return None

    def iter_epoch_batches(
        self,
        batch_size: int,
        epoch_seed: int,
        max_prefetch: int = 16,
    ):
        """Async producer yielding `(u8_imgs [B,3,S,S], pos_maps [B,N,2], log_ars [B], captions)`."""
        if self.refresh_fn is not None:
            try:
                latest_paths = self.refresh_fn()
                if latest_paths and len(latest_paths) != len(self.shard_paths):
                    print(f"[data] Refreshed shard list: {len(self.shard_paths)} -> {len(latest_paths)} shards.", flush=True)
                    self.shard_paths = latest_paths
            except Exception as e:
                print(f"[data warn] Could not refresh shard list: {e}", flush=True)

        q: queue.Queue = queue.Queue(maxsize=max_prefetch)
        stop_ev = threading.Event()
        sentinel = object()

        def _producer():
            rng = random.Random(epoch_seed)
            order = list(self.shard_paths)
            rng.shuffle(order)

            buf_u8: list[torch.Tensor] = []
            buf_pos: list[torch.Tensor] = []
            buf_ar: list[float] = []
            buf_cap: list[str] = []

            def _emit_ready():
                while len(buf_u8) >= batch_size:
                    item = (
                        torch.stack(buf_u8[:batch_size]),
                        torch.stack(buf_pos[:batch_size]),
                        torch.tensor(buf_ar[:batch_size], dtype=torch.float32),
                        list(buf_cap[:batch_size]),
                    )
                    del buf_u8[:batch_size]
                    del buf_pos[:batch_size]
                    del buf_ar[:batch_size]
                    del buf_cap[:batch_size]
                    while not stop_ev.is_set():
                        try:
                            q.put(item, timeout=0.2)
                            break
                        except queue.Full:
                            continue
                    if stop_ev.is_set():
                        return

            dl_pool = ThreadPoolExecutor(max_workers=1)
            dec_pool = ThreadPoolExecutor(max_workers=self.decode_workers)
            try:
                next_dl = None
                if not self.is_local and order:
                    next_dl = dl_pool.submit(_download_tar_xet, self.hf_repo, order[0], self.hf_token)

                for idx, sp in enumerate(order):
                    if stop_ev.is_set():
                        break
                    local_tar = sp
                    if not self.is_local:
                        try:
                            local_tar = next_dl.result()
                        except Exception as e:
                            print(f"[stream warn] Failed downloading {sp}: {e}", flush=True)
                            if idx + 1 < len(order):
                                next_dl = dl_pool.submit(_download_tar_xet, self.hf_repo, order[idx + 1], self.hf_token)
                            continue
                        if idx + 1 < len(order):
                            next_dl = dl_pool.submit(_download_tar_xet, self.hf_repo, order[idx + 1], self.hf_token)

                    pending_raw: dict[str, dict[str, bytes]] = {}
                    raw_chunk: list[tuple[bytes, bytes]] = []
                    chunk_sz = max(64, batch_size * 4)

                    try:
                        with tarfile.open(local_tar, "r") as tf:
                            for m in tf:
                                if stop_ev.is_set():
                                    break
                                if not m.isfile():
                                    continue
                                name = m.name.rsplit("/", 1)[-1]
                                if "." not in name:
                                    continue
                                key, ext = name.rsplit(".", 1)
                                ext_l = ext.lower()
                                if ext_l not in ("webp", "png", "jpg", "jpeg", "txt"):
                                    continue
                                entry = pending_raw.setdefault(key, {})
                                fobj = tf.extractfile(m)
                                if fobj is None:
                                    continue
                                entry[ext_l] = fobj.read()
                                img_ext = next((e for e in ("webp", "png", "jpg", "jpeg") if e in entry), None)
                                if img_ext and "txt" in entry:
                                    raw_chunk.append((entry[img_ext], entry["txt"]))
                                    pending_raw.pop(key, None)
                                    if len(raw_chunk) >= chunk_sz:
                                        for res in dec_pool.map(self._decode_one, raw_chunk):
                                            if res is None:
                                                continue
                                            u8, pm, lar, cp = res
                                            buf_u8.append(u8)
                                            buf_pos.append(pm)
                                            buf_ar.append(lar)
                                            buf_cap.append(cp)
                                        raw_chunk.clear()
                                        _emit_ready()

                        if raw_chunk and not stop_ev.is_set():
                            for res in dec_pool.map(self._decode_one, raw_chunk):
                                if res is None:
                                    continue
                                u8, pm, lar, cp = res
                                buf_u8.append(u8)
                                buf_pos.append(pm)
                                buf_ar.append(lar)
                                buf_cap.append(cp)
                            raw_chunk.clear()
                            _emit_ready()
                    except Exception as e:
                        print(f"[stream warn] Error reading {sp}: {e}", flush=True)
                    finally:
                        if not self.is_local and not self.keep_tar_cache:
                            _cleanup_cached_tar(local_tar)
            except Exception as exc:
                q.put(exc)
            finally:
                dl_pool.shutdown(wait=False, cancel_futures=True)
                dec_pool.shutdown(wait=False, cancel_futures=True)
                while True:
                    try:
                        q.put(sentinel, timeout=0.2)
                        break
                    except queue.Full:
                        if stop_ev.is_set():
                            break

        th = threading.Thread(target=_producer, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop_ev.set()


class PreEncodedLatentShiftedCropStore:
    """
    Optional pre-encoded EQ-SDXL latent loader (`--latents_repo`) applying on-the-fly
    random HDM Shifted Square Crop directly in latent space `[4, lat_h, lat_w] -> [4, 64, 64]`.
    """

    def __init__(
        self,
        latents_repo: str,
        cache_dir: Path,
        start_shard: int,
        num_shards: int,
        crop_lat_size: int = 64,
        patch_size: int = 2,
        tag_dropout: float = 0.1,
        max_ram_shards: int = 20,
        hf_token: str | None = None,
        dl_workers: int = 4,
    ):
        self.crop_lat_size = crop_lat_size
        self.patch_size = patch_size
        self.tag_dropout = tag_dropout
        self.max_ram_shards = max(1, max_ram_shards)
        cache_dir.mkdir(parents=True, exist_ok=True)

        api = HfApi(token=hf_token)
        files = set(api.list_repo_files(repo_id=latents_repo, repo_type="dataset"))
        all_lat = sorted(
            f for f in files
            if f.endswith("_latents.safetensors")
            and f"{f[:-len('_latents.safetensors')]}_meta.json" in files
        )
        chosen = filter_shard_range(all_lat, start_shard, num_shards)
        if not chosen:
            chosen = all_lat[:num_shards] if num_shards > 0 else all_lat
        assert chosen, f"No pre-encoded EQ-SDXL shards found in {latents_repo}!"

        stems = [f[:-len("_latents.safetensors")] for f in chosen]
        self.pairs: list[tuple[Path, Path]] = []
        todo: list[str] = []
        for st in stems:
            lp = cache_dir / f"{st}_latents.safetensors"
            mp = cache_dir / f"{st}_meta.json"
            self.pairs.append((lp, mp))
            if not lp.exists():
                todo.append(f"{st}_latents.safetensors")
            if not mp.exists():
                todo.append(f"{st}_meta.json")

        if todo:
            print(f"[latents] Downloading {len(todo)} files for {len(stems)} shards from {latents_repo}...", flush=True)

            def _dl(fname: str):
                hf_hub_download(
                    repo_id=latents_repo,
                    filename=fname,
                    repo_type="dataset",
                    local_dir=str(cache_dir),
                    token=hf_token,
                )

            with ThreadPoolExecutor(max_workers=max(1, dl_workers)) as pool:
                list(tqdm(pool.map(_dl, todo), total=len(todo), desc="Downloading EQ-SDXL latents"))
        print(f"[latents] Ready: {len(self.pairs)} pre-encoded EQ-SDXL shards in {cache_dir}.", flush=True)

    def iter_epoch_batches(self, batch_size: int, epoch_seed: int):
        rng = random.Random(epoch_seed)
        order = list(self.pairs)
        rng.shuffle(order)

        for chunk_start in range(0, len(order), self.max_ram_shards):
            chunk_pairs = order[chunk_start : chunk_start + self.max_ram_shards]
            # Flatten references across buckets so mixed ARs shuffle globally!
            bucket_tensors: list[torch.Tensor] = []
            index_entries: list[tuple[int, int, str]] = []  # (tensor_idx, row_idx, raw_caption)

            for lp, mp in chunk_pairs:
                sd = load_file(str(lp), device="cpu")
                meta = json.loads(mp.read_text(encoding="utf-8"))
                for bkey, bmeta in meta.items():
                    tkey = f"lat_{bkey}"
                    if tkey not in sd:
                        continue
                    t_idx = len(bucket_tensors)
                    bucket_tensors.append(sd[tkey])
                    caps = bmeta["captions"]
                    for row_i, cap in enumerate(caps):
                        index_entries.append((t_idx, row_i, cap))

            rng.shuffle(index_entries)
            for s in range(0, len(index_entries) - batch_size + 1, batch_size):
                batch_entries = index_entries[s : s + batch_size]
                zs, pms, ars, caps = [], [], [], []
                for t_idx, row_i, raw_cap in batch_entries:
                    z_crop, pm, lar = shifted_square_crop_latent(
                        bucket_tensors[t_idx][row_i],
                        crop_lat_size=self.crop_lat_size,
                        patch_size=self.patch_size,
                    )
                    zs.append(z_crop)
                    pms.append(pm)
                    ars.append(lar)
                    caps.append(normalize_anima_caption(raw_cap, tag_shuffle=True, tag_dropout=self.tag_dropout))
                yield (
                    torch.stack(zs),
                    torch.stack(pms),
                    torch.tensor(ars, dtype=torch.float32),
                    caps,
                )


# ---------------------------------------------------------------------------
# 3. 3-Layer Qwen3-0.6B Extractor & Native 4ch MMDiT4 + iSM XUDiT Loader
# ---------------------------------------------------------------------------
def parse_te_layers(spec: str, num_hidden_layers: int) -> list[int]:
    layers = [int(x.strip()) for x in spec.split(",") if x.strip()]
    assert layers, "--te_layers must specify at least one 1-indexed layer (e.g. '10,19,28')"
    for l in layers:
        assert 1 <= l <= num_hidden_layers, f"Layer {l} out of bounds for Qwen3 ({num_hidden_layers} layers)"
    return layers


class MultiLayerTextEncoder(nn.Module):
    """Extracts & concatenates 1-indexed hidden states from Qwen3-0.6B -> `[B, L, hidden * len(layers)]`."""

    def __init__(self, base_model: Qwen3Model, layers: list[int]):
        super().__init__()
        self.model = base_model
        self.layers = list(layers)
        self.num_layers = int(base_model.config.num_hidden_layers)
        self.single_last = (len(self.layers) == 1 and self.layers[0] == self.num_layers)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.single_last:
            return self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        hs = out.hidden_states
        chunks = []
        for l_idx in self.layers:
            if l_idx == self.num_layers:
                chunks.append(out.last_hidden_state)
            else:
                h = hs[l_idx]
                chunks.append(F.rms_norm(h, (h.size(-1),), eps=1e-6))
        return torch.cat(chunks, dim=-1)


def _adapt_ctx_proj_weight(
    state_dict: dict[str, torch.Tensor],
    model: XUDiT,
    te_layers: list[int],
    num_hidden_layers: int,
    base_ctx_dim: int,
) -> str | None:
    """Zero-loss `ctx_proj.weight` widening: copies pretrained weight into last-layer slot, zeros others."""
    k = "ctx_proj.weight"
    if k not in state_dict or model.ctx_proj is None:
        return None
    w_ckpt = state_dict[k]
    w_model = model.ctx_proj.weight
    if w_ckpt.shape == w_model.shape:
        return None
    if w_ckpt.shape[0] == w_model.shape[0] and w_ckpt.shape[1] == base_ctx_dim and w_model.shape[1] == base_ctx_dim * len(te_layers):
        w_new = torch.zeros_like(w_model, dtype=w_ckpt.dtype, device=w_ckpt.device)
        slot = te_layers.index(num_hidden_layers) if num_hidden_layers in te_layers else (len(te_layers) - 1)
        w_new[:, slot * base_ctx_dim : (slot + 1) * base_ctx_dim] = w_ckpt
        state_dict[k] = w_new
        return f"widened ctx_proj {tuple(w_ckpt.shape)} -> {tuple(w_new.shape)} (pretrained in layer-{te_layers[slot]} slot)"
    raise RuntimeError(f"Incompatible {k}: checkpoint={tuple(w_ckpt.shape)} vs model={tuple(w_model.shape)}")


def _is_mmdit_txt_key(key: str) -> bool:
    return (
        "_txt" in key
        and (
            ".attn_txt_" in key
            or ".attn_pre_norm_txt." in key
            or ".mlp_txt." in key
            or ".mlp_pre_norm_txt." in key
            or ".xattn_txt_" in key
            or ".xattn_pre_norm_txt." in key
        )
    )


def _is_ism_cond_key(key: str) -> bool:
    return key.startswith("d_emb.") or key.startswith("w_emb.")


def load_hdm_eqsdxl_ism(
    hdm_repo: str,
    device: torch.device,
    grad_ckpt: str | bool = False,
    resume_path: str = "",
    init_ckpt_local: str = "",
    init_ckpt_repo: str = "Shio-Koube/HDM-xut-340M-anima-poc",
    init_ckpt_file: str = "hdm_epoch_002.safetensors",
    hf_token: str | None = None,
    mmdit_layers: int = 4,
    mmdit_separate_attn: bool = True,
    te_layers: list[int] | None = None,
    te_num_hidden_layers: int = 28,
) -> XUDiT:
    """
    Load native 4ch p=2 HDM-xut-340M with:
      - MMDiT first-N layers (`mmdit_layers=4`, cloned 1:1 from img stream if not in ckpt)
      - 3-layer Qwen3-0.6B (`te_layers=[10,19,28]`, zero-loss `ctx_proj` widening if 1-layer ckpt)
      - iSM AdaLN-Zero `d_emb` & `w_emb` (`ism_cond=True`, exact 0.0 Step-0 identity!)

    Weight priority:
      1. `resume_path` (continuing an existing iSM v2 run)
      2. `init_ckpt_local` (local `.safetensors` from a prior 250k experiment)
      3. `init_ckpt_repo` / `init_ckpt_file` (default: `Shio-Koube/HDM-xut-340M-anima-poc/hdm_epoch_002.safetensors`)
      4. Base `hdm_repo` (`KBlueLeaf/HDM-xut-340M-anime/transformer/diffusion_pytorch_model.safetensors`)
    """
    cfg_path = hf_hub_download(hdm_repo, "transformer/config.json", token=hf_token)
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    for k in list(cfg.keys()):
        if k.startswith("_"):
            cfg.pop(k)

    base_ctx_dim = int(cfg["ctx_dim"])
    te_layers = te_layers or [te_num_hidden_layers]
    cfg["ctx_dim"] = base_ctx_dim * len(te_layers)
    if mmdit_layers > 0:
        cfg["mmdit_layers"] = int(mmdit_layers)
        cfg["mmdit_separate_attn"] = bool(mmdit_separate_attn)
    cfg["ism_cond"] = True

    model = XUDiT(**cfg)

    if resume_path:
        src_path = resume_path
        src_label = resume_path
    elif init_ckpt_local:
        if not Path(init_ckpt_local).is_file():
            raise FileNotFoundError(f"--init_ckpt_local not found: {init_ckpt_local}")
        src_path = init_ckpt_local
        src_label = init_ckpt_local
    elif init_ckpt_repo and init_ckpt_repo.strip():
        src_path = hf_hub_download(repo_id=init_ckpt_repo, filename=init_ckpt_file, token=hf_token)
        src_label = f"{init_ckpt_repo}/{init_ckpt_file}"
    else:
        src_path = hf_hub_download(hdm_repo, "transformer/diffusion_pytorch_model.safetensors", token=hf_token)
        src_label = hdm_repo
    state_dict = clean_model_state_dict(load_file(src_path, device="cpu"))
    ctx_msg = _adapt_ctx_proj_weight(state_dict, model, te_layers, te_num_hidden_layers, base_ctx_dim)

    has_mmdit_in_ckpt = any(_is_mmdit_txt_key(k) for k in state_dict)
    has_ism_in_ckpt = any(_is_ism_cond_key(k) for k in state_dict)
    # Strip unrelated optional keys (e.g. tag_ple) cleanly if resuming from another trainer
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith("tag_ple.")}
    if mmdit_layers == 0 and has_mmdit_in_ckpt:
        state_dict = {k: v for k, v in state_dict.items() if not _is_mmdit_txt_key(k)}

    need_relaxed = (mmdit_layers > 0 and not has_mmdit_in_ckpt) or (not has_ism_in_ckpt)
    if need_relaxed:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        bad_missing = [k for k in missing if not (_is_mmdit_txt_key(k) or _is_ism_cond_key(k))]
        assert not bad_missing and not unexpected, (
            f"Checkpoint mismatch loading {src_label}: missing={bad_missing}, unexpected={unexpected}"
        )
        n_cloned = model.clone_mmdit_txt_from_img() if (mmdit_layers > 0 and not has_mmdit_in_ckpt) else 0
        print(f"Loaded EQ-SDXL HDM-340M from {src_label} (pretrained patch & backbone preserved!).", flush=True)
        if ctx_msg:
            print(f"  Multi-layer TE: {ctx_msg}", flush=True)
        if n_cloned:
            print(f"  Initialized {n_cloned} MMDiT block(s) (cloned 1:1 from img stream).", flush=True)
        if not has_ism_in_ckpt:
            print("  Initialized iSM AdaLN-Zero embeddings (d_emb, w_emb -> exact 0.0 Step-0 identity).", flush=True)
    else:
        model.load_state_dict(state_dict, strict=True)
        print(f"Resumed iSM v2 EQ-SDXL HDM-340M from {src_label} (strict=True).", flush=True)

    mm_mode = "separate-attn" if getattr(model, "mmdit_separate_attn", True) else "joint-attn"
    tot_p = sum(p.numel() for p in model.parameters())
    print(
        f"[arch] EQ-SDXL (4ch, p=2) + iSM | Total: {tot_p / 1e6:.2f}M | "
        f"mmdit_layers={model.mmdit_layers} ({mm_mode}) | te_layers={te_layers} (ctx_dim={model.ctx_dim})",
        flush=True,
    )
    model.set_grad_ckpt(grad_ckpt)
    return model.to(device)


def build_mup_optimizer(
    model: nn.Module,
    base_lr: float,
    weight_decay: float = 0.01,
    use_cuda: bool = True,
    cautious_wd: bool = True,
) -> torch.optim.Optimizer:
    grouped: dict[tuple[float, float], list[torch.nn.Parameter]] = defaultdict(list)
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2:
            fan_in = param.numel()
        elif param.ndim > 2:
            fan_in = math.prod(param.shape[1:])
        else:
            fan_in = param.shape[1]
        eff_lr = base_lr / fan_in
        eff_wd = 0.0 if param.ndim < 2 else weight_decay
        grouped[(eff_lr, eff_wd)].append(param)
    param_groups = [{"params": ps, "lr": lr_v, "weight_decay": wd_v} for (lr_v, wd_v), ps in grouped.items()]
    if cautious_wd:
        return CautiousAdamW(param_groups, lr=base_lr, betas=(0.9, 0.98), foreach=use_cuda)
    return torch.optim.AdamW(param_groups, lr=base_lr, betas=(0.9, 0.98), fused=use_cuda)


# ---------------------------------------------------------------------------
# 4. Multi-NFE (1/2/4/8-step) & Multi-AR Validation using `ema_infer`
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_ism_validation(
    eval_model: nn.Module,
    text_encoder: nn.Module,
    tokenizer,
    vae: AutoencoderKL,
    mean: torch.Tensor,
    std: torch.Tensor,
    out_dir: Path,
    step: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    prompts: list[str],
    resolution: int = 512,
    nfe_list: tuple[int, ...] = (1, 2, 4, 8),
    val_w: float = 2.5,
    base_steps: int = 128,
    seed: int = 42,
) -> tuple[Path, Path]:
    """
    Generate two labeled validation grids from `ema_infer` with Intrinsic Guidance (`w = val_w`, 1 NFE/step):
      1. Multi-NFE grid: `len(prompts)` rows x `[1-step | 2-step | 4-step | 8-step]` @ `512x512` (same seed!).
      2. Multi-AR 4-step grid: `[512x768 | 768x512 | 512x512 | 672x512]` verifying Shifted Square Crop AR generalization.
    """
    eval_model.eval()
    prompts = prompts[:4]
    tok = tokenizer(
        prompts,
        padding="longest",
        pad_to_multiple_of=8,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        pos_emb = text_encoder(
            input_ids=tok.input_ids.to(device),
            attention_mask=tok.attention_mask.to(device),
        )

    lat_s = resolution // 8
    gen = torch.Generator(device=device).manual_seed(seed)
    z0_base = torch.randn((len(prompts), 4, lat_s, lat_s), generator=gen, device=device, dtype=torch.float32)
    pos_sq = make_axial_pos_no_cache(lat_s // 2, lat_s // 2, device=device, dtype=amp_dtype)[None].expand(len(prompts), -1, -1)
    ar_sq = torch.zeros(len(prompts), device=device, dtype=amp_dtype)

    vae_was_cpu = next(vae.parameters()).device.type == "cpu"
    if vae_was_cpu:
        vae.to(device)

    # 1) Multi-NFE Grid (rows = prompts, cols = nfe_list)
    cols_imgs: list[list[Image.Image]] = []
    for nfe in nfe_list:
        z_out = sample_ism_euler(
            eval_model,
            z0_base,
            pos_emb,
            pos_sq,
            ar_sq,
            num_steps=nfe,
            w=val_w,
            base_steps=base_steps,
            amp_dtype=amp_dtype,
        )
        cols_imgs.append(decode_eq_sdxl(vae, z_out, mean, std))

    header_h = 28
    n_rows = len(prompts)
    n_cols = len(nfe_list)
    nfe_grid = Image.new("RGB", (resolution * n_cols, header_h + resolution * n_rows), (18, 18, 22))
    draw = ImageDraw.Draw(nfe_grid)
    for c_idx, nfe in enumerate(nfe_list):
        draw.text((c_idx * resolution + 12, 7), f"{nfe}-step (NFE={nfe}, w={val_w:.2f})", fill=(240, 240, 245))
        for r_idx in range(n_rows):
            nfe_grid.paste(cols_imgs[c_idx][r_idx], (c_idx * resolution, header_h + r_idx * resolution))

    nfe_path = out_dir / f"val_step_{step:06d}_nfe_grid.jpg"
    nfe_grid.save(nfe_path, "JPEG", quality=90, optimize=True)

    # 2) Multi-AR 4-step Check (verifies Shifted Square Crop uncropped arbitrary AR generation!)
    ar_specs = [(512, 768), (768, 512), (512, 512), (672, 512)]
    ar_imgs: list[tuple[str, Image.Image]] = []
    for idx, (aw, ah) in enumerate(ar_specs):
        p_idx = idx % len(prompts)
        g_ar = torch.Generator(device=device).manual_seed(seed + 100 + idx)
        z_ar = torch.randn((1, 4, ah // 8, aw // 8), generator=g_ar, device=device, dtype=torch.float32)
        pm_ar = make_axial_pos_no_cache(ah // 16, aw // 16, device=device, dtype=amp_dtype)[None]
        log_ar_t = torch.tensor([math.log(float(aw) / float(ah))], device=device, dtype=amp_dtype)
        z_gen = sample_ism_euler(
            eval_model,
            z_ar,
            pos_emb[p_idx : p_idx + 1],
            pm_ar,
            log_ar_t,
            num_steps=4,
            w=val_w,
            base_steps=base_steps,
            amp_dtype=amp_dtype,
        )
        ar_imgs.append((f"{aw}x{ah} (4-step)", decode_eq_sdxl(vae, z_gen, mean, std)[0]))

    if vae_was_cpu:
        vae.to("cpu")
    torch.cuda.empty_cache()

    cell_h = max(im.height for _, im in ar_imgs)
    total_w = sum(im.width for _, im in ar_imgs)
    ar_grid = Image.new("RGB", (total_w, header_h + cell_h), (18, 18, 22))
    draw_ar = ImageDraw.Draw(ar_grid)
    x_off = 0
    for label, im in ar_imgs:
        draw_ar.text((x_off + 10, 7), label, fill=(240, 240, 245))
        y_off = header_h + (cell_h - im.height) // 2
        ar_grid.paste(im, (x_off, y_off))
        x_off += im.width

    ar_path = out_dir / f"val_step_{step:06d}_ar_grid.jpg"
    ar_grid.save(ar_path, "JPEG", quality=90, optimize=True)
    print(f"[val] Saved iSM NFE grid -> {nfe_path.name} & Multi-AR 4-step grid -> {ar_path.name}", flush=True)
    return nfe_path, ar_path


def load_val_prompts(prompts_file: str) -> list[str]:
    if prompts_file and Path(prompts_file).exists():
        lines = [l.strip() for l in Path(prompts_file).read_text(encoding="utf-8").splitlines() if l.strip()]
        return [re.sub(r"^\[\d+\]\s*", "", l) for l in lines]
    return list(VAL_PROMPTS)


def prune_old_checkpoints(out_dir: Path, keep_last_n: int, prefix: str = "hdm_ism_v2_") -> list[str]:
    """Keep only the `keep_last_n` newest tagged checkpoints; never removes `*_latest.safetensors`."""
    if keep_last_n <= 0:
        return []
    tagged = [
        p for p in out_dir.glob(f"{prefix}*.safetensors")
        if p.is_file() and not p.name.endswith("_latest.safetensors")
    ]
    if len(tagged) <= keep_last_n:
        return []
    tagged.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    removed: list[str] = []
    for old_p in tagged[keep_last_n:]:
        try:
            old_p.unlink(missing_ok=True)
            removed.append(old_p.name)
        except Exception:
            pass
    return removed


def cast_state_dict_floating(sd: dict[str, torch.Tensor], dtype: torch.dtype | None) -> dict[str, torch.Tensor]:
    if dtype is None:
        return sd
    return {k: (v.to(dtype=dtype) if v.is_floating_point() else v) for k, v in sd.items()}


# ---------------------------------------------------------------------------
# 5. CLI & Main Training Loop
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="HDM v2 Trainer: iSM (arXiv:2510.21250v1) + Shifted Square Crop on EQ-SDXL 4ch + MMDiT4 + 3-layer Qwen3"
    )
    # Data & Shard Range (default: 80 shards 0120..0199 from Shio-Koube/Anima-gen)
    p.add_argument("--hf_repo", type=str, default="Shio-Koube/Anima-gen", help="HF WDS dataset repo")
    p.add_argument("--local_wds_dir", type=str, default="", help="Optional local directory of data-*.tar shards")
    p.add_argument("--latents_repo", type=str, default="", help="Optional pre-encoded EQ-SDXL latent repo (skips VAE encode)")
    p.add_argument("--cache_dir", type=str, default="./cache/hdm_ism_v2_latents", help="Local dir when using --latents_repo")
    p.add_argument("--start_shard", type=int, default=120, help="Inclusive start shard ID (default 120)")
    p.add_argument("--num_shards", type=int, default=80, help="Number of shards starting at --start_shard (default 80 -> 120..199)")
    p.add_argument("--decode_workers", type=int, default=4, help="Parallel CPU PIL decode/crop threads")
    p.add_argument("--keep_tar_cache", action="store_true", default=False, help="Keep downloaded .tar shards in HF cache (default: delete after reading)")
    p.add_argument("--max_ram_shards", type=int, default=20, help="Max pre-encoded latent shards kept in RAM (when --latents_repo is set)")

    # Shifted Square Crop ("Patch Training")
    p.add_argument("--crop_size", type=int, default=512, help="Square crop pixel size (512 -> 64x64 EQ-SDXL latent, exact L=5 Haar)")
    p.add_argument("--vae_batch_size", type=int, default=32, help="GPU chunk size for on-the-fly EQ-SDXL-VAE encoding")
    p.add_argument("--compile_vae", action="store_true", default=True)
    p.add_argument("--no_compile_vae", dest="compile_vae", action="store_false")

    # Backbone & Architecture (EQ-SDXL 4ch + MMDiT4 + 3-layer Qwen3)
    p.add_argument("--hdm_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime", help="Base HF repo for VAE/tokenizer/Qwen3/config")
    p.add_argument("--init_ckpt_repo", type=str, default="Shio-Koube/HDM-xut-340M-anima-poc", help="HF repo of 250k pretrained checkpoint (set '' for base --hdm_repo)")
    p.add_argument("--init_ckpt_file", type=str, default="hdm_epoch_002.safetensors", help="Filename inside --init_ckpt_repo")
    p.add_argument("--init_ckpt_local", type=str, default="", help="Optional local .safetensors checkpoint from prior 250k experiment (overrides --init_ckpt_repo)")
    p.add_argument("--te_layers", type=str, default="10,19,28", help="Comma-separated 1-indexed Qwen3 layers")
    p.add_argument("--mmdit_layers", type=int, default=4, help="First N layers converted to double-stream MMDiT")
    p.add_argument("--mmdit_separate_attn", action="store_true", default=True)
    p.add_argument("--mmdit_joint_attn", dest="mmdit_separate_attn", action="store_false")
    p.add_argument("--tread_rate", type=float, default=0.5)
    p.add_argument("--tread_grid_size", type=int, default=4)

    # iSM Framework Hyperparameters (Table 6 of arXiv:2510.21250v1)
    p.add_argument("--base_steps", type=int, default=128, help="Base shortcut discretization N (power of 2, paper=128)")
    p.add_argument("--w_max", type=float, default=3.5, help="Max Intrinsic Guidance scale w_max (paper=3.5)")
    p.add_argument("--w_step", type=float, default=0.25, help="Discrete Intrinsic Guidance step (paper=0.25)")
    p.add_argument("--t_interval", type=float, default=0.3, help="Interval guidance high-noise cutoff from noise (paper=0.3 -> active on HDM t <= 0.7)")
    p.add_argument("--consistency_ratio", type=float, default=0.25, help="Fraction of batch for self-consistency (paper=0.25)")
    p.add_argument("--guidance_ratio", type=float, default=0.25, help="Fraction of batch for intrinsic guidance (default=0.25)")
    p.add_argument("--cond_drop_prob", type=float, default=0.10, help="Caption dropout prob on velocity slice (paper=0.10)")
    p.add_argument("--t_sampling", type=str, default="uniform", choices=["uniform", "logit_normal"])
    p.add_argument("--alpha", type=float, default=1.0, help="Weight for L_velocity")
    p.add_argument("--beta", type=float, default=1.0, help="Weight for L_guidance")
    p.add_argument("--gamma", type=float, default=1.0, help="Weight for L_consistency")
    p.add_argument("--warmup_consistency_steps", type=int, default=500, help="Steps of FM+Guidance warmup before enabling L_consistency (0 on resume)")
    p.add_argument("--wavelet_levels", type=int, default=5, help="Multi-Level 2D Haar DWT levels L (paper=5)")
    p.add_argument("--wavelet_diff", type=str, default="pseudo_huber", choices=["pseudo_huber", "l1", "mse_hf", "mse"])
    p.add_argument("--wavelet_huber_c", type=float, default=0.5, help="Scale-matched Pseudo-Huber c for wavelet loss")
    p.add_argument("--wavelet_hf_weight", type=float, default=1.5, help="High-freq band weight when --wavelet_diff mse_hf")
    p.add_argument("--ot_scale", type=int, default=32, help="Scaling OT pool factor K (paper=32; 0=random noise, 1=minibatch OT)")
    p.add_argument("--ema_target_decay", type=float, default=0.95, help="Twin EMA fast target decay (paper=0.95)")
    p.add_argument("--ema_infer_decay", type=float, default=0.9999, help="Twin EMA slow inference decay (paper=0.9999)")
    p.add_argument("--ema_infer_cpu", action="store_true", default=False, help="Store slow ema_infer FP32 shadow weights in CPU RAM")
    p.add_argument("--compile_ema_target", action="store_true", default=True)
    p.add_argument("--no_compile_ema_target", dest="compile_ema_target", action="store_false")

    # Optimization & Runtime
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--start_epoch", type=int, default=1)
    p.add_argument("--start_step", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=0, help="Optional hard step cap (0 = train for --epochs)")
    p.add_argument("--lr", type=float, default=0.05, help="Base muP LR (divides by fan_in)")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--cautious_wd", action="store_true", default=True)
    p.add_argument("--no_cautious_wd", dest="cautious_wd", action="store_false")
    p.add_argument("--tag_dropout", type=float, default=0.1)
    p.add_argument("--max_ctx_len", type=int, default=128)
    p.add_argument("--grad_ckpt", type=str, default="false", choices=["auto", "true", "half", "false"])
    p.add_argument("--activation_memory_budget", type=float, default=1.0)
    p.add_argument("--compile", action="store_true", default=True)
    p.add_argument("--no_compile", dest="compile", action="store_false")
    p.add_argument("--compile_te", action="store_true", default=True)
    p.add_argument("--no_compile_te", dest="compile_te", action="store_false")

    # Resume, Validation, Saving & Logging
    p.add_argument("--resume", type=str, default="", help="Path to online checkpoint (auto-loads sibling ema_target/ema_infer if present)")
    p.add_argument("--val_prompts_file", type=str, default="")
    p.add_argument("--val_res", type=int, default=512)
    p.add_argument("--val_w", type=float, default=2.5, help="Intrinsic Guidance scale w for validation grids")
    p.add_argument("--val_every", type=int, default=0, help="Validate every N steps (0 = time/epoch based)")
    p.add_argument("--val_every_minutes", type=float, default=60.0)
    p.add_argument("--val_step0", action="store_true", default=False)
    p.add_argument("--save_every", type=int, default=1, help="Save checkpoint every N epochs")
    p.add_argument("--save_every_minutes", type=float, default=60.0)
    p.add_argument("--keep_last_n", type=int, default=3, help="Keep only the N newest tagged checkpoints (0 = keep all; *_latest always kept)")
    p.add_argument("--save_dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"], help="Dtype for tagged archival checkpoints (latest resume ckpts stay FP32)")
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--out_dir", type=str, default="./outputs/hdm_ism_v2")
    p.add_argument("--wandb_project", type=str, default="")
    p.add_argument("--wandb_run_name", type=str, default="")
    p.add_argument("--wandb_run_id", type=str, default="")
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
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    else:
        amp_dtype = torch.float32
        vram_gb = 0.0

    if args.grad_ckpt == "auto":
        grad_ckpt = False if vram_gb >= 24.0 else "half"
    elif args.grad_ckpt == "true":
        grad_ckpt = True
    elif args.grad_ckpt == "half":
        grad_ckpt = "half"
    else:
        grad_ckpt = False

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or get_token()

    end_shard_incl = args.start_shard + args.num_shards - 1 if args.num_shards > 0 else -1
    print(
        f"Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'} ({vram_gb:.1f} GB) | "
        f"AMP={amp_dtype} | grad_ckpt={grad_ckpt} | ShiftedSquareCrop={args.crop_size}px | "
        f"Shards={args.start_shard:04d}..{end_shard_incl:04d} ({args.num_shards})",
        flush=True,
    )

    wb = None
    if args.wandb_project:
        import wandb
        wb_kwargs = dict(project=args.wandb_project, name=args.wandb_run_name or None, config=vars(args))
        if args.wandb_run_id:
            wb_kwargs["id"] = args.wandb_run_id
            wb_kwargs["resume"] = "allow"
        wb = wandb.init(**wb_kwargs)
        print(f"W&B run initialized: {wb.url}", flush=True)

    # 1. Load native EQ-SDXL-VAE (kept on GPU for streaming mode, CPU for pre-encoded mode)
    use_preencoded = bool(args.latents_repo and args.latents_repo.strip())
    print(f"Loading native EQ-SDXL-VAE from {args.hdm_repo}/vae...", flush=True)
    vae = AutoencoderKL.from_pretrained(args.hdm_repo, subfolder="vae", torch_dtype=amp_dtype).eval().requires_grad_(False)
    vae_mean, vae_std = get_eq_sdxl_stats(vae, device, amp_dtype)
    if not use_preencoded:
        vae.to(device)
        if args.compile_vae and device.type == "cuda":
            print("Compiling EQ-SDXL-VAE encoder for static 512x512 square crops...", flush=True)
            vae.encoder = torch.compile(vae.encoder, mode="default")

    # 2. Prepare Data Source (Shards 120..199 with Shifted Square Crop)
    if use_preencoded:
        data_store = PreEncodedLatentShiftedCropStore(
            latents_repo=args.latents_repo,
            cache_dir=Path(args.cache_dir),
            start_shard=args.start_shard,
            num_shards=args.num_shards,
            crop_lat_size=args.crop_size // 8,
            patch_size=2,
            tag_dropout=args.tag_dropout,
            max_ram_shards=args.max_ram_shards,
            hf_token=hf_token,
        )
        print(f"[data] Pre-encoded latent Shifted Square Crop mode ({len(data_store.pairs)} shards).", flush=True)
    else:
        is_local, shard_paths = list_wds_shard_range(
            hf_repo=args.hf_repo,
            local_wds_dir=args.local_wds_dir,
            start_shard=args.start_shard,
            num_shards=args.num_shards,
            hf_token=hf_token,
        )
        first_sid = extract_shard_id(shard_paths[0])
        last_sid = extract_shard_id(shard_paths[-1])
        print(
            f"[data] Streaming Shifted Square Crop from {'local' if is_local else args.hf_repo}: "
            f"{len(shard_paths)} shards ({first_sid:04d}..{last_sid:04d})",
            flush=True,
        )
        data_store = StreamingShiftedCropLoader(
            is_local=is_local,
            hf_repo=args.hf_repo,
            shard_paths=shard_paths,
            crop_size=args.crop_size,
            token_stride=16,
            tag_dropout=args.tag_dropout,
            hf_token=hf_token,
            decode_workers=args.decode_workers,
            keep_tar_cache=args.keep_tar_cache,
            refresh_fn=(
                None
                if is_local
                else (lambda: list_wds_shard_range(args.hf_repo, "", args.start_shard, args.num_shards, hf_token)[1])
            ),
        )

    # 3. Load 3-Layer Qwen3-0.6B Text Encoder + Precompute Causal Null Context
    tokenizer = AutoTokenizer.from_pretrained(args.hdm_repo, subfolder="tokenizer")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    raw_te = Qwen3Model.from_pretrained(
        args.hdm_repo, subfolder="text_encoder", torch_dtype=amp_dtype
    ).to(device).eval().requires_grad_(False)
    te_num_layers = int(raw_te.config.num_hidden_layers)
    te_layers = parse_te_layers(args.te_layers, te_num_layers)
    text_encoder: nn.Module = MultiLayerTextEncoder(raw_te, te_layers).to(device).eval().requires_grad_(False)
    print(f"[te] Qwen3-0.6B layers={te_layers}/{te_num_layers} (ctx_dim={int(raw_te.config.hidden_size) * len(te_layers)})", flush=True)
    if args.compile_te and device.type == "cuda":
        from torch import _dynamo
        _dynamo.config.cache_size_limit = max(getattr(_dynamo.config, "cache_size_limit", 8), 64)
        print("Compiling Qwen3-0.6B multi-layer text encoder (dynamic=True)...", flush=True)
        text_encoder = torch.compile(text_encoder, mode="default", dynamic=True)

    # Precompute causal null embedding `[1, max_ctx_len, ctx_dim]` once (any prefix [:L] matches exact padded "")
    null_tok = tokenizer(
        [""],
        padding="max_length",
        truncation=True,
        max_length=args.max_ctx_len,
        return_tensors="pt",
    )
    with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        ctx_null_full = text_encoder(
            input_ids=null_tok.input_ids.to(device),
            attention_mask=null_tok.attention_mask.to(device),
        ).detach()

    # 4. Load EQ-SDXL 4ch HDM-340M (init from 250k PoC ckpt) + MMDiT4 + 3-Layer TE + iSM AdaLN-Zero Conditioning
    model = load_hdm_eqsdxl_ism(
        args.hdm_repo,
        device=device,
        grad_ckpt=grad_ckpt,
        resume_path=args.resume,
        init_ckpt_local=args.init_ckpt_local,
        init_ckpt_repo=args.init_ckpt_repo,
        init_ckpt_file=args.init_ckpt_file,
        hf_token=hf_token,
        mmdit_layers=args.mmdit_layers,
        mmdit_separate_attn=args.mmdit_separate_attn,
        te_layers=te_layers,
        te_num_hidden_layers=te_num_layers,
    )
    if getattr(model, "use_tread", False):
        model.dropout_ratio = args.tread_rate
        model.tread_grid_size = args.tread_grid_size
        print(f"[tread] dropout_ratio={model.dropout_ratio} | grid_size={model.tread_grid_size}x{model.tread_grid_size}", flush=True)

    # 5. Build Twin EMA BEFORE compiling `model` (keeps deep-copy uncompiled & clean!)
    twin_ema = TwinEMA(
        model,
        target_decay=args.ema_target_decay,
        infer_decay=args.ema_infer_decay,
        infer_on_cpu=args.ema_infer_cpu,
        warmup_ramp=True,
    )
    if args.resume:
        rp = Path(args.resume)
        tgt_p = rp.parent / "hdm_ism_v2_ema_target_latest.safetensors"
        inf_p = rp.parent / "hdm_ism_v2_ema_infer_latest.safetensors"
        if tgt_p.exists():
            twin_ema.load_target_state_dict(load_file(str(tgt_p), device="cpu"))
            print(f"[ema] Restored ema_target from {tgt_p.name}", flush=True)
        if inf_p.exists():
            twin_ema.load_infer_state_dict(load_file(str(inf_p), device="cpu"))
            print(f"[ema] Restored ema_infer from {inf_p.name}", flush=True)
    print(
        f"[ema] Twin EMA ready: target_decay={args.ema_target_decay}, infer_decay={args.ema_infer_decay}, "
        f"infer_on_cpu={args.ema_infer_cpu}",
        flush=True,
    )

    if args.compile and device.type == "cuda":
        act_budget = max(0.0, min(1.0, float(args.activation_memory_budget)))
        print(f"Compiling online XUDiT blocks (dynamic=True, functorch.activation_memory_budget={act_budget})...", flush=True)
        model.compile_blocks(mode="default", dynamic=True, activation_memory_budget=act_budget)
    if args.compile_ema_target and device.type == "cuda":
        print("Compiling ema_target XUDiT blocks (dynamic=True) for fast target evaluation...", flush=True)
        twin_ema.compile_target_blocks(mode="default", dynamic=True)

    # 6. Multi-Level Wavelet Loss + muP Optimizer
    wavelet_loss_fn = MultiLevelWaveletLoss(
        num_levels=args.wavelet_levels,
        diff_type=args.wavelet_diff,
        huber_c=args.wavelet_huber_c,
        hf_weight=args.wavelet_hf_weight,
    )
    optimizer = build_mup_optimizer(
        model,
        base_lr=args.lr,
        weight_decay=args.weight_decay,
        use_cuda=(device.type == "cuda"),
        cautious_wd=args.cautious_wd,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    print(
        f"[ism] N={args.base_steps} | w_max={args.w_max} (step {args.w_step}) | t_interval={args.t_interval} (HDM t<={1.0 - args.t_interval:.2f}) | "
        f"wavelet=Haar L={args.wavelet_levels} ({args.wavelet_diff}) | sOT K={args.ot_scale} (pool={max(1, args.ot_scale) * args.batch_size})",
        flush=True,
    )

    val_prompts = load_val_prompts(args.val_prompts_file)
    (out_dir / "val_prompts.txt").write_text("\n".join(f"[{i + 1}] {p}" for i, p in enumerate(val_prompts)), encoding="utf-8")

    # Helper: encode a pooled list of K batches (either uint8 images -> VAE or pre-encoded latents) and run sOT!
    def _sot_batch_stream(raw_batch_iter):
        k_pool = max(1, int(args.ot_scale)) if args.ot_scale > 0 else 1
        while True:
            pool_x0: list[torch.Tensor] = []
            pool_pos: list[torch.Tensor] = []
            pool_ar: list[torch.Tensor] = []
            pool_caps: list[str] = []

            for _ in range(k_pool):
                try:
                    batch_data, pos_b, ar_b, caps_b = next(raw_batch_iter)
                except StopIteration:
                    break
                if use_preencoded:
                    x0_b = batch_data.to(device=device, dtype=torch.float16, non_blocking=True)
                else:
                    # Encode uint8 square crops in fast GPU VAE chunks
                    u8_gpu = batch_data.to(device=device, non_blocking=True)
                    chunks = []
                    for i0 in range(0, u8_gpu.shape[0], args.vae_batch_size):
                        z_c = encode_eq_sdxl_u8(
                            vae, u8_gpu[i0 : i0 + args.vae_batch_size], vae_mean, vae_std, amp_dtype
                        )
                        chunks.append(z_c.to(torch.float16))
                    x0_b = torch.cat(chunks, dim=0)
                pool_x0.append(x0_b)
                pool_pos.append(pos_b)
                pool_ar.append(ar_b)
                pool_caps.extend(caps_b)

            if not pool_x0:
                return

            all_x0 = torch.cat(pool_x0, dim=0)
            all_pos = torch.cat(pool_pos, dim=0)
            all_ar = torch.cat(pool_ar, dim=0)
            n_tot = all_x0.shape[0]

            if args.ot_scale > 0 and n_tot > 1:
                all_eps, ot_stats = solve_ot_noise_pairing(all_x0)
            else:
                all_eps = torch.randn_like(all_x0, dtype=torch.float32)
                ot_stats = {"rand_l2": 0.0, "ot_l2": 0.0, "ot_gain_pct": 0.0}

            # Shuffle matched pairs across the K mini-batches so consecutive steps stay mixed
            perm = torch.randperm(n_tot)
            perm_gpu = perm.to(device)
            all_x0 = all_x0[perm_gpu]
            all_eps = all_eps[perm_gpu]
            all_pos = all_pos[perm]
            all_ar = all_ar[perm]
            perm_list = perm.tolist()
            all_caps = [pool_caps[i] for i in perm_list]

            for s0 in range(0, n_tot - args.batch_size + 1, args.batch_size):
                s1 = s0 + args.batch_size
                yield (
                    all_x0[s0:s1],
                    all_eps[s0:s1],
                    all_pos[s0:s1],
                    all_ar[s0:s1],
                    all_caps[s0:s1],
                    ot_stats,
                )

    last_val_t = time.time()
    last_save_t = time.time()

    def _do_val(step_idx: int, caption: str, extra_log: dict | None = None):
        nonlocal last_val_t
        with twin_ema.eval_infer_model() as infer_mod:
            nfe_path, ar_path = run_ism_validation(
                infer_mod,
                text_encoder,
                tokenizer,
                vae,
                vae_mean,
                vae_std,
                out_dir,
                step_idx,
                device,
                amp_dtype,
                prompts=val_prompts,
                resolution=args.val_res,
                nfe_list=(1, 2, 4, 8),
                val_w=args.val_w,
                base_steps=args.base_steps,
                seed=args.seed,
            )
        if wb is not None:
            import wandb
            payload = {
                "val/nfe_grid": wandb.Image(str(nfe_path), caption=f"{caption} (1/2/4/8-step)"),
                "val/ar_grid": wandb.Image(str(ar_path), caption=f"{caption} (Multi-AR 4-step)"),
            }
            if extra_log:
                payload.update(extra_log)
            wb.log(payload, step=step_idx)
        last_val_t = time.time()

    save_dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}
    tagged_save_dtype = save_dtype_map[args.save_dtype]

    def _save_ckpt(tag: str, epoch_idx: int, step_idx: int):
        nonlocal last_save_t
        online_sd = clean_model_state_dict(model.state_dict())
        target_sd = twin_ema.state_dict_target()
        infer_sd = twin_ema.state_dict_infer()

        def _atomic_save(sd: dict[str, torch.Tensor], fname: str):
            dst = out_dir / fname
            tmp = out_dir / f"{fname}.tmp"
            save_file(sd, str(tmp))
            os.replace(tmp, dst)

        # Save FP32 *_latest files for lossless resume + compact tagged archival checkpoint
        _atomic_save(infer_sd, "hdm_ism_v2_ema_infer_latest.safetensors")
        _atomic_save(cast_state_dict_floating(infer_sd, tagged_save_dtype), f"hdm_ism_v2_{tag}.safetensors")
        _atomic_save(online_sd, "hdm_ism_v2_online_latest.safetensors")
        _atomic_save(target_sd, "hdm_ism_v2_ema_target_latest.safetensors")

        pruned = prune_old_checkpoints(out_dir, keep_last_n=args.keep_last_n, prefix="hdm_ism_v2_")

        state_tmp = out_dir / "train_state.json.tmp"
        state_tmp.write_text(
            json.dumps(
                {
                    "epoch": epoch_idx,
                    "step": step_idx,
                    "tag": tag,
                    "latest_infer": "hdm_ism_v2_ema_infer_latest.safetensors",
                    "latest_online": "hdm_ism_v2_online_latest.safetensors",
                    "latest_target": "hdm_ism_v2_ema_target_latest.safetensors",
                    "vae": "eq-sdxl-4ch",
                    "framework": "ism-2510.21250v1",
                    "crop_size": args.crop_size,
                    "start_shard": args.start_shard,
                    "num_shards": args.num_shards,
                    "mmdit_layers": args.mmdit_layers,
                    "mmdit_separate_attn": args.mmdit_separate_attn,
                    "te_layers": te_layers,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(state_tmp, out_dir / "train_state.json")
        last_save_t = time.time()
        prune_msg = f" | pruned {len(pruned)} old: {pruned}" if pruned else ""
        print(
            f"[ckpt] Saved hdm_ism_v2_{tag}.safetensors ({args.save_dtype} ema_infer) + latest resume trio "
            f"(epoch={epoch_idx}, step={step_idx}, keep_last_n={args.keep_last_n}){prune_msg}",
            flush=True,
        )

    if args.val_step0:
        _do_val(args.start_step, f"Step {args.start_step} (init)")

    # 7. Main Training Loop
    global_step = int(args.start_step)
    warmup_cons_steps = 0 if args.resume else int(args.warmup_consistency_steps)
    synced_after_warmup = (global_step >= warmup_cons_steps)
    ema_loss = None
    micro_idx = 0
    zero_gpu = torch.zeros((), device=device, dtype=torch.float32)
    acc_loss = zero_gpu.clone()
    acc_vel = zero_gpu.clone()
    acc_guid = zero_gpu.clone()
    acc_cons = zero_gpu.clone()
    t_window = time.time()
    imgs_window = 0
    stop_all = False
    last_epoch = int(args.start_epoch)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(args.start_epoch, args.epochs + 1):
        if stop_all:
            break
        last_epoch = epoch
        raw_iter = iter(data_store.iter_epoch_batches(args.batch_size, epoch_seed=args.seed + epoch * 1009))
        pbar = tqdm(_sot_batch_stream(raw_iter), desc=f"iSM v2 Ep {epoch}/{args.epochs}", dynamic_ncols=True)

        for x0_b, eps_b, pos_b, ar_b, caps_b, ot_stats in pbar:
            toks = tokenizer(
                caps_b,
                padding="longest",
                pad_to_multiple_of=8,
                truncation=True,
                max_length=args.max_ctx_len,
                return_tensors="pt",
            )
            with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                ctx_cond = text_encoder(
                    input_ids=toks.input_ids.to(device, non_blocking=True),
                    attention_mask=toks.attention_mask.to(device, non_blocking=True),
                )

            pos_gpu = pos_b.to(device=device, dtype=amp_dtype, non_blocking=True)
            ar_gpu = ar_b.to(device=device, dtype=amp_dtype, non_blocking=True)

            cons_active = global_step >= warmup_cons_steps
            if cons_active and not synced_after_warmup:
                twin_ema.sync_from_online(model, sync_infer=False)
                synced_after_warmup = True
                print(f"[ism] Step {global_step}: Warmup finished -> synced ema_target and enabled L_consistency!", flush=True)

            loss, m = compute_ism_batch_step(
                model,
                twin_ema.ema_target,
                wavelet_loss_fn,
                x0_b,
                eps_b,
                ctx_cond,
                ctx_null_full,
                pos_gpu,
                ar_gpu,
                amp_dtype,
                enable_consistency=cons_active,
                consistency_ratio=args.consistency_ratio,
                guidance_ratio=args.guidance_ratio,
                cond_drop_prob=args.cond_drop_prob,
                w_max=args.w_max,
                w_step=args.w_step,
                t_interval=args.t_interval,
                base_steps=args.base_steps,
                t_sampling=args.t_sampling,
                alpha=args.alpha,
                beta=args.beta,
                gamma=args.gamma,
            )

            scale_loss = 1.0 / float(args.grad_accum)
            scaler.scale(loss * scale_loss).backward()
            acc_loss = acc_loss + m["loss"] * scale_loss
            acc_vel = acc_vel + m["l_vel"] * scale_loss
            acc_guid = acc_guid + m["l_guid"] * scale_loss
            acc_cons = acc_cons + m["l_cons"] * scale_loss
            imgs_window += x0_b.shape[0]
            micro_idx += 1

            if micro_idx % args.grad_accum != 0:
                continue

            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            twin_ema.update(model, global_step)

            if global_step % args.log_every == 0 or global_step == 1:
                l_val = float(acc_loss.item())
                v_val = float(acc_vel.item())
                g_val = float(acc_guid.item())
                c_val = float(acc_cons.item())
                ema_loss = l_val if ema_loss is None else 0.98 * ema_loss + 0.02 * l_val
                dt = max(time.time() - t_window, 1e-6)
                ips = imgs_window / dt
                t_window = time.time()
                imgs_window = 0

                pbar.set_postfix(
                    step=global_step,
                    ema=f"{ema_loss:.4f}",
                    vel=f"{v_val:.3f}",
                    guid=f"{g_val:.3f}",
                    cons=f"{c_val:.3f}",
                    ot=f"{ot_stats['ot_gain_pct']:.1f}%",
                    ips=f"{ips:.1f}",
                )
                if wb is not None:
                    wb.log(
                        {
                            "train/loss": l_val,
                            "train/ema_loss": ema_loss,
                            "train/l_vel": v_val,
                            "train/l_guid": g_val,
                            "train/l_cons": c_val,
                            "train/ot_gain_pct": ot_stats["ot_gain_pct"],
                            "train/img_per_sec": ips,
                            "train/epoch": epoch,
                        },
                        step=global_step,
                    )

            acc_loss.zero_()
            acc_vel.zero_()
            acc_guid.zero_()
            acc_cons.zero_()

            now = time.time()
            due_val_step = args.val_every > 0 and (global_step % args.val_every == 0)
            due_val_time = args.val_every_minutes > 0 and ((now - last_val_t) >= args.val_every_minutes * 60.0)
            if due_val_step or due_val_time:
                _do_val(global_step, f"Ep {epoch} Step {global_step}")

            due_save_time = args.save_every_minutes > 0 and ((now - last_save_t) >= args.save_every_minutes * 60.0)
            if due_save_time:
                _save_ckpt(f"step_{global_step:06d}", epoch, global_step)

            if args.max_steps > 0 and global_step >= args.max_steps:
                stop_all = True
                break

        if args.save_every > 0 and (epoch % args.save_every == 0):
            _save_ckpt(f"epoch_{epoch:03d}", epoch, global_step)
        if not stop_all and args.val_every == 0 and args.val_every_minutes <= 0:
            _do_val(global_step, f"Epoch {epoch} (Step {global_step})")

    _save_ckpt(f"final_step_{global_step:06d}", last_epoch, global_step)
    if wb is not None:
        wb.finish()
    print(f"Training complete! Final step={global_step}, outputs in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
