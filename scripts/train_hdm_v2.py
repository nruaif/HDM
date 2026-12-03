"""
HDM v2 Trainer: Pure Rectified Flow + HDM Shifted Square Crop ("patch training", TechReport Sec. 3.5)
on Native EQ-SDXL 4ch (HDM-xut-340M, p=2) + MMDiT4 + 3-layer Qwen3-0.6B TE.

Default dataset slice: 80 shards `data-0120.tar .. data-0199.tar` from `Shio-Koube/Anima-gen`
(1.2M images at 15k/shard; zero-disk Xet streaming + GPU-compiled EQ-SDXL-VAE encoder, OR
optional pre-encoded latent mode via `--latents_repo`).

Highlights:
  - HDM Shifted Square Crop (`512x512` random token-16-aligned square crop + `make_cropped_pos`
    + `log_ar = log(W/H)`): uniform static shape for `torch.compile` on both VAE & XUDiT while
    preserving full arbitrary aspect-ratio generalization at inference.
  - Native EQ-SDXL 4ch (`p=2`) + first-4 separate-attention MMDiT layers + 3-layer Qwen3-0.6B
    (`10,19,28`, RMSNorm on intermediate layers) + 4x4 stratified TREAD + CautiousAdamW muP LR.
  - Clean OG unshifted Logit-Normal(0, 1) Rectified Flow MSE loss + 24-step Euler CFG validation
    (both `512x512` prompt grid and multi-AR `512x768 / 768x512 / 512x512 / 672x512` grid).
  - Async background shard pre-download, parallel PIL decode/crop, async tokenization + pinned H2D.
  - Atomic checkpointing with `--keep_last_n 3` rotation + `--save_dtype bf16` tagged archives
    (while keeping `hdm_v2_latest.safetensors` in FP32 for lossless resume).

Usage:
    python3 -u scripts/train_hdm_v2.py \
        --hf_repo Shio-Koube/Anima-gen \
        --start_shard 120 \
        --num_shards 80 \
        --init_ckpt_local /data/outputs/hdm_eqsdxl_arch_ablation/hdm_eqsdxl_step_274872.safetensors \
        --crop_size 512 \
        --batch_size 16 \
        --keep_last_n 3 \
        --out_dir /data/outputs/hdm_v2 \
        --wandb_project hdm-v2 \
        --wandb_run_name eqsdxl-mmdit4-te3-crop-120_199
"""

import argparse
import io
import json
import math
import mmap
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
from xut.modules.croco_lfq import CroCoLFQ, CroCoLFQConditioner, load_croco_lfq
from xut.modules.qwen_lfq import Qwen3LFQGenerator, load_qwen_lfq
from xut.optim import CautiousAdamW
from xut.xut import XUDiT


VAL_PROMPTS = [
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, solo, "
        "silver hair, blue eyes, white sundress, sunflower field, blue sky, clouds, wind, smile, looking at viewer"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, solo, "
        "witch hat, library, floating books, warm candlelight, cozy atmosphere, detailed background"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, solo, "
        "school uniform, standing on train station platform, sunset, golden hour, lens flare, anime scenery"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1boy, 1girl, "
        "sitting at a cafe table, coffee cups, rain outside window, warm indoor lighting, slice of life"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, solo, "
        "long black hair, red eyes, kimono, cherry blossoms, shrine, night sky, lanterns"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, solo, "
        "blonde hair, twintails, knight armor, holding sword, castle courtyard, dramatic lighting, clouds"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, solo, "
        "blue hair, headphones, cyberpunk street, neon lights, rain, reflections, night"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, solo, "
        "brown hair, sweater, reading book, autumn park, falling leaves, bench, warm afternoon sun"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, solo, "
        "pink hair, maid headdress, bakery, pastries, smile, morning sunlight, detailed interior"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, solo, "
        "green eyes, white hair, winter coat, scarf, snowy city street, breath vapor, streetlights"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, solo, "
        "ponytail, sportswear, running on beach, ocean waves, summer sky, bright sunlight, dynamic pose"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, solo, "
        "purple hair, starry cloak, standing on cliff, giant moon, milky way, fantasy landscape, wind"
    ),
]
VAL_NEG_PROMPT = "worst quality, low quality, bad anatomy, old, early, watermark, signature"
SHARD_ID_RE = re.compile(r"data-(\d+)")
COUNT_RE = re.compile(r"^([1-6]\+?(girl|boy|other)s?|multiple_(girls|boys|others)|no_humans)$")
KAOMOJI_CHARS = set("^><=;:")
ANIMA_RATING_MAP = {"g": "safe", "s": "sensitive", "q": "nsfw", "e": "explicit"}
Image.MAX_IMAGE_PIXELS = 200_000_000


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
    return (z.float() - mean.float()) / std.float()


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


def _clean_tag_anima(tag: str) -> str:
    t = tag.strip().lower()
    return t if any(ch in t for ch in KAOMOJI_CHARS) else t.replace("_", " ")


def format_danbooru_as_anima_prompt(
    char_s: str,
    copy_s: str,
    art_s: str,
    gen_s: str,
    rating: str,
    score: int,
    year: int | None,
    img_w: int = 0,
    img_h: int = 0,
    max_general_tags: int = 40,
) -> str:
    """
    Format real `nyanko-devs/danbooru2026` metadata in the EXACT same tag format & section order
    as `Shio-Koube/Anima-gen` (without `anima_generated`, and with real Danbooru quality tiers).
    """
    sections: list[str] = []
    if year:
        sections.append(f"year {year}")
        if year >= 2024:
            sections.append("newest")
        elif year >= 2021:
            sections.append("recent")
        elif year >= 2017:
            sections.append("mid")
        elif year >= 2013:
            sections.append("early")
        else:
            sections.append("old")

    if score >= 50:
        sections.extend(["masterpiece", "best quality"])
    elif score >= 15:
        sections.append("best quality")
    elif score >= 5:
        sections.append("good quality")
    elif score <= -5:
        sections.extend(["worst quality", "low quality"])

    if img_w and img_h and (max(img_w, img_h) >= 1600 or (img_w * img_h) >= 1_000_000):
        sections.append("highres")

    rat_tag = ANIMA_RATING_MAP.get((rating or "").lower())
    if rat_tag:
        sections.append(rat_tag)

    counts: list[str] = []
    gens: list[str] = []
    if gen_s:
        for t in gen_s.split():
            if not t:
                continue
            (counts if COUNT_RE.match(t) else gens).append(_clean_tag_anima(t))

    sections.extend(counts)
    if char_s:
        sections.extend(_clean_tag_anima(t) for t in char_s.split() if t)
    if copy_s:
        sections.extend(_clean_tag_anima(t) for t in copy_s.split() if t)
    if art_s:
        sections.extend(_clean_tag_anima(t) for t in art_s.split() if t)
    sections.extend(gens[:max_general_tags])
    return ", ".join(sections)


def normalize_anima_caption(
    raw: str,
    tag_shuffle: bool = True,
    tag_dropout: float = 0.1,
    required_tag: str | None = None,
) -> str:
    """
    Shared caption normalizer for BOTH `Shio-Koube/Anima-gen` and `nyanko-devs/danbooru2026`:
      - Strips leading `@` on artist tags (HDM convention).
      - Injects `required_tag` (e.g. `anima_generated` for Anima-gen images), never dropped by
        `tag_dropout` and shuffled into the tail so the model responds regardless of tag position.
    """
    tags = [t.strip() for t in raw.split(",") if t.strip()]
    clean = [t[1:] if t.startswith("@") else t for t in tags]
    if required_tag and required_tag not in clean:
        clean.append(required_tag)
    if tag_shuffle and len(clean) > 2:
        head, tail = clean[:2], clean[2:]
        random.shuffle(tail)
        clean = head + tail
    if tag_dropout > 0.0 and len(clean) > 3:
        kept = [t for t in clean if (t == required_tag) or (random.random() > tag_dropout)]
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


def list_danbooru_shards(
    danbooru_repo: str,
    start_shard: int = 0,
    num_shards: int = 0,
    hf_token: str | None = None,
) -> list[str]:
    """List `original/data-*.tar` shards in `nyanko-devs/danbooru2026`."""
    api = HfApi(token=hf_token)
    all_files = api.list_repo_files(repo_id=danbooru_repo, repo_type="dataset")
    orig_tars = [f for f in all_files if f.startswith("original/") and f.endswith(".tar")]
    if not orig_tars:
        orig_tars = [f for f in all_files if f.endswith(".tar") and ("data-" in f or "shard" in f)]
    chosen = filter_shard_range(orig_tars, start_shard, num_shards)
    if not chosen and num_shards <= 0:
        chosen = sorted(orig_tars)
    assert chosen, f"No .tar shards found in {danbooru_repo}!"
    return chosen


class CompactDanbooruIndex:
    """
    Memory-mapped flat binary index mapping Danbooru `post_id -> Anima-formatted caption`.
    Builds once from `metadata/posts-snapshot.parquet` (~45s), then opens in <0.01s via mmap
    with <100 MB active RSS and O(log N) thread-safe lookups across all decode workers.
    """

    INDEX_VERSION = 1

    def __init__(self, index_dir: Path):
        self.index_dir = Path(index_dir)
        self.ids = np.load(self.index_dir / "ids.npy", mmap_mode="r")
        self.offsets = np.load(self.index_dir / "offsets.npy", mmap_mode="r")
        self._blob_file = open(self.index_dir / "captions.bin", "rb")
        self._blob = mmap.mmap(self._blob_file.fileno(), 0, access=mmap.ACCESS_READ)
        self._n = int(self.ids.shape[0])

    def __len__(self) -> int:
        return self._n

    def get(self, post_id: int) -> str | None:
        if self._n == 0:
            return None
        idx = int(np.searchsorted(self.ids, post_id))
        if idx < self._n and int(self.ids[idx]) == post_id:
            s = int(self.offsets[idx])
            e = int(self.offsets[idx + 1])
            return self._blob[s:e].decode("utf-8")
        return None

    def close(self):
        for attr in ("ids", "offsets"):
            arr = getattr(self, attr, None)
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
        try:
            self._blob.close()
        except Exception:
            pass
        try:
            self._blob_file.close()
        except Exception:
            pass

    @classmethod
    def build_from_pairs(
        cls,
        index_dir: Path,
        pairs: list[tuple[int, str]],
        meta_dict: dict | None = None,
    ) -> "CompactDanbooruIndex":
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        pairs.sort(key=lambda kv: kv[0])
        n = len(pairs)
        ids_arr = np.empty(n, dtype=np.int64)
        off_arr = np.empty(n + 1, dtype=np.uint64)
        blob_tmp = index_dir / "captions.bin.tmp"
        cur = 0
        with open(blob_tmp, "wb") as bf:
            for i, (pid, cap) in enumerate(pairs):
                ids_arr[i] = pid
                off_arr[i] = cur
                b = cap.encode("utf-8")
                bf.write(b)
                cur += len(b)
            off_arr[n] = cur

        ids_tmp = index_dir / "ids.npy.tmp"
        off_tmp = index_dir / "offsets.npy.tmp"
        with open(ids_tmp, "wb") as f:
            np.save(f, ids_arr)
        with open(off_tmp, "wb") as f:
            np.save(f, off_arr)
        os.replace(blob_tmp, index_dir / "captions.bin")
        os.replace(ids_tmp, index_dir / "ids.npy")
        os.replace(off_tmp, index_dir / "offsets.npy")

        meta = dict(meta_dict or {})
        meta["version"] = cls.INDEX_VERSION
        meta["count"] = n
        meta_tmp = index_dir / "index_meta.json.tmp"
        meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(meta_tmp, index_dir / "index_meta.json")
        return cls(index_dir)

    @classmethod
    def load_or_build(
        cls,
        index_dir: Path,
        danbooru_repo: str = "nyanko-devs/danbooru2026",
        meta_parquet: str = "",
        rating_filter: str = "",
        min_score: int = -999999,
        min_year: int = 0,
        hf_token: str | None = None,
    ) -> "CompactDanbooruIndex":
        index_dir = Path(index_dir)
        expected_meta = {
            "version": cls.INDEX_VERSION,
            "repo": danbooru_repo,
            "rating_filter": rating_filter,
            "min_score": int(min_score),
            "min_year": int(min_year),
        }
        meta_path = index_dir / "index_meta.json"
        if (
            meta_path.exists()
            and (index_dir / "ids.npy").exists()
            and (index_dir / "offsets.npy").exists()
            and (index_dir / "captions.bin").exists()
        ):
            try:
                saved = json.loads(meta_path.read_text(encoding="utf-8"))
                if all(saved.get(k) == v for k, v in expected_meta.items()):
                    idx = cls(index_dir)
                    print(
                        f"[danbooru] Loaded cached mmap index ({len(idx):,} posts) from {index_dir}",
                        flush=True,
                    )
                    return idx
            except Exception:
                pass

        import pyarrow.parquet as pq

        if meta_parquet and Path(meta_parquet).is_file():
            pq_path = meta_parquet
        else:
            print(f"[danbooru] Downloading metadata/posts-snapshot.parquet from {danbooru_repo}...", flush=True)
            pq_path = hf_hub_download(
                repo_id=danbooru_repo,
                filename="metadata/posts-snapshot.parquet",
                repo_type="dataset",
                token=hf_token,
            )

        allowed_ratings = {r.strip().lower() for r in rating_filter.split(",") if r.strip()} if rating_filter else set()
        pf = pq.ParquetFile(pq_path)
        avail = set(pf.schema_arrow.names)
        cols = [
            c for c in (
                "id", "created_at", "rating", "score", "image_width", "image_height",
                "tag_string_artist", "tag_string_character", "tag_string_copyright", "tag_string_general",
            )
            if c in avail
        ]

        t0 = time.time()
        index_dir.mkdir(parents=True, exist_ok=True)
        # First pass: collect sorted-in-memory lightweight tuples? Avoid double RAM by sorting ids after streaming
        # Directly pack into temporary unsorted blob + arrays, then sort by id cleanly!
        raw_ids: list[np.ndarray] = []
        raw_lens: list[np.ndarray] = []
        unsorted_blob = index_dir / "captions_unsorted.bin.tmp"

        with open(unsorted_blob, "wb") as bf:
            for rg in tqdm(range(pf.num_row_groups), desc="Indexing Danbooru2026 (Anima format)"):
                tbl = pf.read_row_group(rg, columns=cols)
                ids = tbl["id"].to_pylist()
                n_rg = len(ids)
                ratings = tbl["rating"].to_pylist() if "rating" in avail else [""] * n_rg
                scores = tbl["score"].to_pylist() if "score" in avail else [0] * n_rg
                widths = tbl["image_width"].to_pylist() if "image_width" in avail else [0] * n_rg
                heights = tbl["image_height"].to_pylist() if "image_height" in avail else [0] * n_rg
                arts = tbl["tag_string_artist"].to_pylist() if "tag_string_artist" in avail else [""] * n_rg
                chars = tbl["tag_string_character"].to_pylist() if "tag_string_character" in avail else [""] * n_rg
                copys = tbl["tag_string_copyright"].to_pylist() if "tag_string_copyright" in avail else [""] * n_rg
                gens = tbl["tag_string_general"].to_pylist() if "tag_string_general" in avail else [""] * n_rg
                createds = tbl["created_at"].to_pylist() if "created_at" in avail else [None] * n_rg

                rg_ids: list[int] = []
                rg_lens: list[int] = []
                chunks_b = bytearray()

                for pid, rat, sc, iw, ih, art, ch, cp, gn, cr in zip(
                    ids, ratings, scores, widths, heights, arts, chars, copys, gens, createds
                ):
                    rat_l = (rat or "").lower()
                    if allowed_ratings and rat_l not in allowed_ratings:
                        continue
                    sc_i = int(sc or 0)
                    if min_score > -999999 and sc_i < min_score:
                        continue
                    yr = None
                    if cr is not None:
                        if hasattr(cr, "year"):
                            yr = int(cr.year)
                        else:
                            try:
                                yr = int(str(cr)[:4])
                            except ValueError:
                                yr = None
                    if min_year > 0 and yr is not None and yr < min_year:
                        continue
                    if not (gn or ch or cp):
                        continue
                    cap = format_danbooru_as_anima_prompt(
                        ch or "", cp or "", art or "", gn or "", rat_l, sc_i, yr,
                        img_w=int(iw or 0), img_h=int(ih or 0),
                    )
                    if not cap:
                        continue
                    enc = cap.encode("utf-8")
                    rg_ids.append(int(pid))
                    rg_lens.append(len(enc))
                    chunks_b.extend(enc)

                if rg_ids:
                    bf.write(chunks_b)
                    raw_ids.append(np.asarray(rg_ids, dtype=np.int64))
                    raw_lens.append(np.asarray(rg_lens, dtype=np.uint32))

        if not raw_ids:
            unsorted_blob.unlink(missing_ok=True)
            raise RuntimeError(f"Danbooru2026 index matched 0 posts with filters {expected_meta}!")

        ids_all = np.concatenate(raw_ids)
        lens_all = np.concatenate(raw_lens)
        del raw_ids, raw_lens

        # Build sorted order; Danbooru parquet is almost already sorted by id -> check fast path!
        if np.all(ids_all[:-1] <= ids_all[1:]):
            off_arr = np.empty(len(ids_all) + 1, dtype=np.uint64)
            off_arr[0] = 0
            np.cumsum(lens_all, dtype=np.uint64, out=off_arr[1:])
            blob_final = index_dir / "captions.bin"
            os.replace(unsorted_blob, blob_final)
        else:
            src_off = np.empty(len(ids_all) + 1, dtype=np.uint64)
            src_off[0] = 0
            np.cumsum(lens_all, dtype=np.uint64, out=src_off[1:])
            order = np.argsort(ids_all, kind="mergesort")
            ids_all = ids_all[order]
            sorted_lens = lens_all[order]
            off_arr = np.empty(len(ids_all) + 1, dtype=np.uint64)
            off_arr[0] = 0
            np.cumsum(sorted_lens, dtype=np.uint64, out=off_arr[1:])

            blob_tmp = index_dir / "captions.bin.tmp"
            with open(unsorted_blob, "rb") as sf, open(blob_tmp, "wb") as df:
                smm = mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ)
                try:
                    buf = bytearray()
                    for idx_i in order.tolist():
                        buf.extend(smm[int(src_off[idx_i]) : int(src_off[idx_i + 1])])
                        if len(buf) >= 16 * 1024 * 1024:
                            df.write(buf)
                            buf.clear()
                    if buf:
                        df.write(buf)
                finally:
                    smm.close()
            unsorted_blob.unlink(missing_ok=True)
            os.replace(blob_tmp, index_dir / "captions.bin")

        ids_tmp = index_dir / "ids.npy.tmp"
        off_tmp = index_dir / "offsets.npy.tmp"
        with open(ids_tmp, "wb") as f:
            np.save(f, ids_all)
        with open(off_tmp, "wb") as f:
            np.save(f, off_arr)
        os.replace(ids_tmp, index_dir / "ids.npy")
        os.replace(off_tmp, index_dir / "offsets.npy")

        expected_meta["count"] = int(len(ids_all))
        meta_tmp = index_dir / "index_meta.json.tmp"
        meta_tmp.write_text(json.dumps(expected_meta, indent=2), encoding="utf-8")
        os.replace(meta_tmp, meta_path)
        print(
            f"[danbooru] Built mmap index: {len(ids_all):,} posts in {time.time() - t0:.1f}s -> {index_dir}",
            flush=True,
        )
        return cls(index_dir)


class StreamingShiftedCropLoader:
    """
    Zero-disk Xet-accelerated WebDataset streamer (paired img + txt, e.g. `Shio-Koube/Anima-gen`) with:
      - Background pre-download of the next shard (`ThreadPoolExecutor(1)`) so shards never stall.
      - Parallel PIL decode + HDM Shifted Square Crop (`decode_workers` threads).
      - Optional `required_tag` (e.g. `anima_generated`) injected on every sample.
    """

    def __init__(
        self,
        is_local: bool,
        hf_repo: str,
        shard_paths: list[str],
        crop_size: int = 512,
        token_stride: int = 16,
        tag_dropout: float = 0.1,
        required_tag: str | None = "anima_generated",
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
        self.required_tag = required_tag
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
            cap = normalize_anima_caption(
                raw_cap,
                tag_shuffle=True,
                tag_dropout=self.tag_dropout,
                required_tag=self.required_tag,
            )
            return u8_crop, pos_map, log_ar, cap
        except Exception:
            return None

    def stream_samples(self, seed: int, stop_ev: threading.Event, infinite: bool = False):
        """Yield individual `(u8_crop, pos_map, log_ar, caption)` tuples."""
        cycle = 0
        dl_pool = ThreadPoolExecutor(max_workers=1)
        dec_pool = ThreadPoolExecutor(max_workers=self.decode_workers)
        try:
            while not stop_ev.is_set():
                if self.refresh_fn is not None and cycle == 0:
                    try:
                        latest_paths = self.refresh_fn()
                        if latest_paths and len(latest_paths) != len(self.shard_paths):
                            print(f"[anima] Refreshed shard list: {len(self.shard_paths)} -> {len(latest_paths)} shards.", flush=True)
                            self.shard_paths = latest_paths
                    except Exception as e:
                        print(f"[anima warn] Could not refresh shard list: {e}", flush=True)

                rng = random.Random(seed + cycle * 7919)
                order = list(self.shard_paths)
                rng.shuffle(order)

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
                            print(f"[anima warn] Failed downloading {sp}: {e}", flush=True)
                            if idx + 1 < len(order):
                                next_dl = dl_pool.submit(_download_tar_xet, self.hf_repo, order[idx + 1], self.hf_token)
                            continue
                        if idx + 1 < len(order):
                            next_dl = dl_pool.submit(_download_tar_xet, self.hf_repo, order[idx + 1], self.hf_token)

                    pending_raw: dict[str, dict[str, bytes]] = {}
                    raw_chunk: list[tuple[bytes, bytes]] = []
                    chunk_sz = 64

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
                                            if res is not None:
                                                yield res
                                        raw_chunk.clear()

                        if raw_chunk and not stop_ev.is_set():
                            for res in dec_pool.map(self._decode_one, raw_chunk):
                                if res is not None:
                                    yield res
                            raw_chunk.clear()
                    except Exception as e:
                        print(f"[anima warn] Error reading {sp}: {e}", flush=True)
                    finally:
                        if not self.is_local and not self.keep_tar_cache:
                            _cleanup_cached_tar(local_tar)

                cycle += 1
                if not infinite:
                    break
        finally:
            dl_pool.shutdown(wait=False, cancel_futures=True)
            dec_pool.shutdown(wait=False, cancel_futures=True)

    def iter_epoch_batches(self, batch_size: int, epoch_seed: int, max_prefetch: int = 12):
        q: queue.Queue = queue.Queue(maxsize=max_prefetch)
        stop_ev = threading.Event()
        sentinel = object()

        def _producer():
            buf_u8, buf_pos, buf_ar, buf_cap = [], [], [], []
            try:
                for u8, pm, lar, cp in self.stream_samples(epoch_seed, stop_ev, infinite=False):
                    buf_u8.append(u8)
                    buf_pos.append(pm)
                    buf_ar.append(lar)
                    buf_cap.append(cp)
                    if len(buf_u8) >= batch_size:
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
            except Exception as exc:
                q.put(exc)
            finally:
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


class DanbooruShiftedCropLoader:
    """
    Zero-disk Xet-accelerated streamer for `nyanko-devs/danbooru2026` (`original/data-*.tar`),
    joining raw image files by integer post ID with `CompactDanbooruIndex` (exact Anima tag format,
    NO `anima_generated` tag!) and applying HDM Shifted Square Crop.
    """

    def __init__(
        self,
        danbooru_repo: str,
        shard_paths: list[str],
        index: CompactDanbooruIndex,
        crop_size: int = 512,
        token_stride: int = 16,
        tag_dropout: float = 0.1,
        min_side: int = 256,
        max_ar: float = 3.0,
        hf_token: str | None = None,
        decode_workers: int = 4,
        keep_tar_cache: bool = False,
    ):
        self.danbooru_repo = danbooru_repo
        self.shard_paths = list(shard_paths)
        self.index = index
        self.crop_size = crop_size
        self.token_stride = token_stride
        self.tag_dropout = tag_dropout
        self.min_side = int(min_side)
        self.max_ar = float(max_ar)
        self.hf_token = hf_token
        self.decode_workers = max(1, int(decode_workers))
        self.keep_tar_cache = bool(keep_tar_cache)

    def _decode_one(self, pair: tuple[bytes, str]):
        img_bytes, raw_cap = pair
        try:
            im = Image.open(io.BytesIO(img_bytes))
            w, h = im.size
            if min(w, h) < self.min_side:
                return None
            ar = float(w) / float(max(1, h))
            if self.max_ar > 0 and (ar > self.max_ar or (1.0 / ar) > self.max_ar):
                return None
            u8_crop, pos_map, log_ar = shifted_square_crop_pil(
                im, crop_size=self.crop_size, token_stride=self.token_stride
            )
            cap = normalize_anima_caption(
                raw_cap,
                tag_shuffle=True,
                tag_dropout=self.tag_dropout,
                required_tag=None,
            )
            return u8_crop, pos_map, log_ar, cap
        except Exception:
            return None

    def stream_samples(self, seed: int, stop_ev: threading.Event, infinite: bool = True):
        cycle = 0
        dl_pool = ThreadPoolExecutor(max_workers=1)
        dec_pool = ThreadPoolExecutor(max_workers=self.decode_workers)
        try:
            while not stop_ev.is_set():
                rng = random.Random(seed + cycle * 104729)
                order = list(self.shard_paths)
                rng.shuffle(order)

                def _submit_if_remote(sp_str: str):
                    if Path(sp_str).is_file():
                        return None
                    return dl_pool.submit(_download_tar_xet, self.danbooru_repo, sp_str, self.hf_token)

                next_dl = _submit_if_remote(order[0]) if order else None
                for idx, sp in enumerate(order):
                    if stop_ev.is_set():
                        break
                    is_local = Path(sp).is_file()
                    if is_local:
                        local_tar = sp
                    else:
                        try:
                            local_tar = next_dl.result()
                        except Exception as e:
                            print(f"[danbooru warn] Failed downloading {sp}: {e}", flush=True)
                            if idx + 1 < len(order):
                                next_dl = _submit_if_remote(order[idx + 1])
                            continue
                    if idx + 1 < len(order):
                        next_dl = _submit_if_remote(order[idx + 1])

                    raw_chunk: list[tuple[bytes, str]] = []
                    chunk_sz = 64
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
                                if ext.lower() not in ("webp", "png", "jpg", "jpeg"):
                                    continue
                                try:
                                    pid = int(key)
                                except ValueError:
                                    continue
                                cap_raw = self.index.get(pid)
                                if cap_raw is None:
                                    continue
                                fobj = tf.extractfile(m)
                                if fobj is None:
                                    continue
                                raw_chunk.append((fobj.read(), cap_raw))
                                if len(raw_chunk) >= chunk_sz:
                                    for res in dec_pool.map(self._decode_one, raw_chunk):
                                        if res is not None:
                                            yield res
                                    raw_chunk.clear()

                        if raw_chunk and not stop_ev.is_set():
                            for res in dec_pool.map(self._decode_one, raw_chunk):
                                if res is not None:
                                    yield res
                            raw_chunk.clear()
                    except Exception as e:
                        print(f"[danbooru warn] Error reading {sp}: {e}", flush=True)
                    finally:
                        if not is_local and not self.keep_tar_cache:
                            _cleanup_cached_tar(local_tar)

                cycle += 1
                if not infinite:
                    break
        finally:
            dl_pool.shutdown(wait=False, cancel_futures=True)
            dec_pool.shutdown(wait=False, cancel_futures=True)

    def iter_epoch_batches(self, batch_size: int, epoch_seed: int, max_prefetch: int = 12):
        q: queue.Queue = queue.Queue(maxsize=max_prefetch)
        stop_ev = threading.Event()
        sentinel = object()

        def _producer():
            buf_u8, buf_pos, buf_ar, buf_cap = [], [], [], []
            try:
                for u8, pm, lar, cp in self.stream_samples(epoch_seed, stop_ev, infinite=False):
                    buf_u8.append(u8)
                    buf_pos.append(pm)
                    buf_ar.append(lar)
                    buf_cap.append(cp)
                    if len(buf_u8) >= batch_size:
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
            except Exception as exc:
                q.put(exc)
            finally:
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


class DualStreamingShiftedCropLoader:
    """
    Streams concurrently from BOTH `Shio-Koube/Anima-gen` (`anima_generated`) AND
    `nyanko-devs/danbooru2026` (real art, identical Anima tag format without `anima_generated`),
    mixing both sources per sample inside every batch at `danbooru_ratio` (default 50/50)!
    """

    def __init__(
        self,
        anima_loader: StreamingShiftedCropLoader,
        danbooru_loader: DanbooruShiftedCropLoader,
        danbooru_ratio: float = 0.5,
    ):
        self.anima_loader = anima_loader
        self.danbooru_loader = danbooru_loader
        self.danbooru_ratio = max(0.0, min(1.0, float(danbooru_ratio)))

    def iter_epoch_batches(self, batch_size: int, epoch_seed: int, max_prefetch: int = 12):
        stop_ev = threading.Event()
        anima_q: queue.Queue = queue.Queue(maxsize=max(64, batch_size * 4))
        dan_q: queue.Queue = queue.Queue(maxsize=max(64, batch_size * 4))
        out_q: queue.Queue = queue.Queue(maxsize=max_prefetch)
        sentinel = object()

        def _run_source(loader, q_dst: queue.Queue, seed: int, infinite: bool):
            try:
                for sample in loader.stream_samples(seed, stop_ev, infinite=infinite):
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
            finally:
                while True:
                    try:
                        q_dst.put(sentinel, timeout=0.2)
                        break
                    except queue.Full:
                        if stop_ev.is_set():
                            break

        def _mixer():
            rng = random.Random(epoch_seed + 31337)
            buf_u8, buf_pos, buf_ar, buf_cap = [], [], [], []
            try:
                while not stop_ev.is_set():
                    pick_dan = rng.random() < self.danbooru_ratio
                    src_q = dan_q if pick_dan else anima_q
                    item = src_q.get()
                    if item is sentinel:
                        if not pick_dan:
                            # One full epoch of Anima-gen shards completed
                            break
                        # Danbooru stream ended unexpectedly -> fallback to Anima
                        item = anima_q.get()
                        if item is sentinel:
                            break
                    if isinstance(item, Exception):
                        raise item
                    u8, pm, lar, cp = item
                    buf_u8.append(u8)
                    buf_pos.append(pm)
                    buf_ar.append(lar)
                    buf_cap.append(cp)
                    if len(buf_u8) >= batch_size:
                        batch = (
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
                                out_q.put(batch, timeout=0.2)
                                break
                            except queue.Full:
                                continue
            except Exception as exc:
                out_q.put(exc)
            finally:
                stop_ev.set()
                while True:
                    try:
                        out_q.put(sentinel, timeout=0.2)
                        break
                    except queue.Full:
                        break

        th_a = threading.Thread(
            target=_run_source,
            args=(self.anima_loader, anima_q, epoch_seed, False),
            daemon=True,
        )
        th_d = threading.Thread(
            target=_run_source,
            args=(self.danbooru_loader, dan_q, epoch_seed + 997, True),
            daemon=True,
        )
        th_m = threading.Thread(target=_mixer, daemon=True)
        th_a.start()
        th_d.start()
        th_m.start()

        try:
            while True:
                item = out_q.get()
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
            bucket_tensors: list[torch.Tensor] = []
            index_entries: list[tuple[int, int, str]] = []

            for lp, mp in chunk_pairs:
                sd = load_file(str(lp), device="cpu")
                meta = json.loads(mp.read_text(encoding="utf-8"))
                for bkey, bmeta in meta.items():
                    tkey = f"lat_{bkey}"
                    if tkey not in sd:
                        continue
                    t_idx = len(bucket_tensors)
                    bucket_tensors.append(sd[tkey])
                    for row_i, cap in enumerate(bmeta["captions"]):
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
# 3. 3-Layer Qwen3-0.6B Extractor & Native 4ch MMDiT4 XUDiT Loader
# ---------------------------------------------------------------------------
def clean_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("model."):
            k = k[len("model."):]
        if k.startswith("xudit."):
            k = k[len("xudit."):]
        k = k.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
        out[k] = v
    return out


def parse_te_layers(spec: str, num_hidden_layers: int) -> list[int]:
    layers = [int(x.strip()) for x in spec.split(",") if x.strip()]
    assert layers, "--te_layers must specify at least one 1-indexed layer (e.g. '10,19,28')"
    for l in layers:
        assert 1 <= l <= num_hidden_layers, f"Layer {l} out of bounds for Qwen3 ({num_hidden_layers} layers)"
    return layers


class MultiLayerTextEncoder(nn.Module):
    """Extracts & concatenates 1-indexed Qwen3 hidden states (RMSNorm on intermediate layers)."""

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


def load_hdm_eqsdxl_v2(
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
    Load native 4ch p=2 HDM-xut-340M with MMDiT4 + 3-layer Qwen3 TE.

    Weight priority:
      1. `resume_path` (continuing an existing v2 run)
      2. `init_ckpt_local` (e.g. `hdm_eqsdxl_step_274872.safetensors`, loads 1:1 `strict=True`!)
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

    state_dict = clean_state_dict(load_file(src_path, device="cpu"))
    ctx_msg = _adapt_ctx_proj_weight(state_dict, model, te_layers, te_num_hidden_layers, base_ctx_dim)

    # Drop unrelated optional keys cleanly if loading from another experiment
    state_dict = {
        k: v for k, v in state_dict.items()
        if not k.startswith(("tag_ple.", "d_emb.", "w_emb.", "lfq_cond."))
    }
    has_mmdit_in_ckpt = any(_is_mmdit_txt_key(k) for k in state_dict)
    if mmdit_layers == 0 and has_mmdit_in_ckpt:
        state_dict = {k: v for k, v in state_dict.items() if not _is_mmdit_txt_key(k)}

    if mmdit_layers > 0 and not has_mmdit_in_ckpt:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        bad_missing = [k for k in missing if not _is_mmdit_txt_key(k)]
        assert not bad_missing and not unexpected, (
            f"Checkpoint mismatch loading {src_label}: missing={bad_missing}, unexpected={unexpected}"
        )
        n_cloned = model.clone_mmdit_txt_from_img()
        print(f"Loaded EQ-SDXL HDM-340M from {src_label} (all patch & backbone weights preserved!).", flush=True)
        if ctx_msg:
            print(f"  Multi-layer TE: {ctx_msg}", flush=True)
        print(f"  Initialized {n_cloned} MMDiT block(s) (cloned 1:1 from img stream).", flush=True)
    else:
        model.load_state_dict(state_dict, strict=True)
        print(f"Loaded EQ-SDXL HDM-340M from {src_label} (strict=True, exact 1:1 match!).", flush=True)
        if ctx_msg:
            print(f"  Multi-layer TE: {ctx_msg}", flush=True)

    mm_mode = "separate-attn" if getattr(model, "mmdit_separate_attn", True) else "joint-attn"
    tot_p = sum(p.numel() for p in model.parameters())
    print(
        f"[arch] EQ-SDXL (4ch, p=2) | Total: {tot_p / 1e6:.2f}M | "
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
    extra_param_groups: list[dict] | None = None,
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
    if extra_param_groups:
        param_groups.extend(extra_param_groups)
    if cautious_wd:
        return CautiousAdamW(param_groups, lr=base_lr, betas=(0.9, 0.98), foreach=use_cuda)
    return torch.optim.AdamW(param_groups, lr=base_lr, betas=(0.9, 0.98), fused=use_cuda)


def compute_loop_deep_supervision_loss(
    preds: list[torch.Tensor],
    target: torch.Tensor,
    mode: str = "final_mean",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Looped-DiT Deep Supervision (arXiv:2609.40305v1 Sec. 2.1, Eq. 3 & Table 4/7):
      - `final_mean` (paper best): `L_N + mean(L_1 .. L_{N-1})` -> `(1/3, 1/3, 1/3, 1)` for N=4
      - `exp`: `sum_{r=1..N} 2^(r-N) * L_r` -> `(1/8, 1/4, 1/2, 1)` for N=4
      - `final_only`: `L_N`
    Returns `(total_loss, l_first.detach(), l_final.detach())`.
    """
    losses = [F.mse_loss(p.float(), target) for p in preds]
    n = len(losses)
    if n == 1 or mode == "final_only":
        return losses[-1], losses[0].detach(), losses[-1].detach()
    if mode == "exp":
        total = sum(losses[i] * (2.0 ** (i - (n - 1))) for i in range(n))
    else:
        # final_mean: weight 1.0 on final loop + 1/(N-1) on each intermediate loop
        inter_mean = sum(losses[:-1]) / float(n - 1)
        total = losses[-1] + inter_mean
    return total, losses[0].detach(), losses[-1].detach()


# ---------------------------------------------------------------------------
# 4. OG Unshifted Euler CFG Validation (Square Grid + Multi-AR + Loop Progression)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _euler_cfg_sample(
    model: XUDiT,
    z: torch.Tensor,
    pos_emb: torch.Tensor,
    neg_emb: torch.Tensor,
    pos_map: torch.Tensor,
    log_ar: torch.Tensor,
    num_steps: int,
    cfg_scale: float,
    tread_gamma2: float,
    amp_dtype: torch.dtype,
    num_loops: int | None = None,
) -> torch.Tensor:
    device = z.device
    b = z.shape[0]
    x = z.float().clone()
    dt = 1.0 / float(num_steps)
    t_val = 1.0
    for _ in range(num_steps):
        t = torch.full((b,), t_val, device=device, dtype=amp_dtype)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            cond = model(
                x.to(amp_dtype), t, ctx=pos_emb, pos_map=pos_map, addon_info=log_ar,
                tread_rate=0.0, num_loops=num_loops, return_loop_preds=False,
            ).float()
            uncond = model(
                x.to(amp_dtype), t, ctx=neg_emb, pos_map=pos_map, addon_info=log_ar,
                tread_rate=tread_gamma2, num_loops=num_loops, return_loop_preds=False,
            ).float()
        x = x - dt * (uncond + cfg_scale * (cond - uncond))
        t_val -= dt
    return x


@torch.no_grad()
def run_validation(
    model: XUDiT,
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
    num_steps: int = 24,
    cfg_scale: float = 3.5,
    tread_gamma2: float = 0.5,
    seed: int = 42,
    num_loops: int = 1,
    lfq_cond: CroCoLFQConditioner | None = None,
    croco_lfq: CroCoLFQ | None = None,
    qwen_lfq: Qwen3LFQGenerator | None = None,
    val_oracle_imgs: torch.Tensor | None = None,
    val_oracle_caps: list[str] | None = None,
    qwen_val_temp: float = 0.9,
    qwen_val_top_p: float = 0.95,
    qwen_val_cfg: float = 2.0,
) -> tuple[Path, Path, Path | None, Path | None]:
    """
    OG unshifted uniform Euler validation:
      1. `val_step_XXXXXX_grid.jpg`: `len(prompts)` samples @ `resolution x resolution` (at `num_loops`).
         When `--qwen_lfq_ckpt` is set alongside `--croco_lfq_ckpt`, runs FULL Stage-2+3 inference:
         `Text -> Qwen3LFQGenerator -> 32 x 2^12 LFQ tokens -> CroCoLFQConditioner -> XUDiT`!
      2. `val_step_XXXXXX_ar_grid.jpg`: 4 aspect ratios (`512x768`, `768x512`, `512x512`, `672x512`).
      3. When `num_loops > 1`, `val_step_XXXXXX_loops_grid.jpg`: 4 prompts x `[Loop x1 .. Loop xN]`.
      4. When `--croco_lfq_ckpt` is active and oracle images are available, `val_step_XXXXXX_lfq_oracle.jpg`:
         `[Real Image GT | DiT (Prompt + 32 LFQ codes) | DiT (Prompt only, null LFQ)]`!
    """
    model.eval()
    if lfq_cond is not None:
        lfq_cond.eval()
    neg_prompts = [VAL_NEG_PROMPT] * len(prompts)
    pos_tok = tokenizer(prompts, padding="longest", pad_to_multiple_of=8, truncation=True, max_length=128, return_tensors="pt")
    neg_tok = tokenizer(neg_prompts, padding="longest", pad_to_multiple_of=8, truncation=True, max_length=128, return_tensors="pt")

    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        pos_emb = text_encoder(input_ids=pos_tok.input_ids.to(device), attention_mask=pos_tok.attention_mask.to(device))
        neg_emb = text_encoder(input_ids=neg_tok.input_ids.to(device), attention_mask=neg_tok.attention_mask.to(device))
        if lfq_cond is not None:
            if qwen_lfq is not None:
                qwen_codes = qwen_lfq.generate_codes(
                    prompts,
                    tokenizer,
                    max_txt_len=128,
                    temperature=qwen_val_temp,
                    top_p=qwen_val_top_p,
                    cfg_scale=qwen_val_cfg,
                    seed=seed,
                )
                pos_lfq = lfq_cond(qwen_codes)
            else:
                pos_lfq = lfq_cond.null_tokens(len(prompts), device, pos_emb.dtype)
            neg_lfq = lfq_cond.null_tokens(len(prompts), device, neg_emb.dtype)
            pos_emb = torch.cat([pos_emb, pos_lfq.to(pos_emb.dtype)], dim=1)
            neg_emb = torch.cat([neg_emb, neg_lfq.to(neg_emb.dtype)], dim=1)

    lat_s = resolution // 8
    gen = torch.Generator(device=device).manual_seed(seed)
    z = torch.randn((len(prompts), 4, lat_s, lat_s), generator=gen, device=device, dtype=torch.float32)
    ar_sq = torch.zeros(len(prompts), device=device, dtype=amp_dtype)
    pos_sq = make_axial_pos_no_cache(lat_s // 2, lat_s // 2, device=device, dtype=amp_dtype)[None].expand(len(prompts), -1, -1)

    z_out = _euler_cfg_sample(
        model, z, pos_emb, neg_emb, pos_sq, ar_sq, num_steps, cfg_scale, tread_gamma2, amp_dtype,
        num_loops=num_loops,
    )

    vae_was_cpu = next(vae.parameters()).device.type == "cpu"
    if vae_was_cpu:
        vae.to(device)
    imgs = decode_eq_sdxl(vae, z_out, mean, std)

    cols = 4 if len(imgs) >= 4 else len(imgs)
    rows = math.ceil(len(imgs) / cols)
    grid = Image.new("RGB", (resolution * cols, resolution * rows))
    for idx, im in enumerate(imgs):
        grid.paste(im, ((idx % cols) * resolution, (idx // cols) * resolution))
    grid_jpg = out_dir / f"val_step_{step:06d}_grid.jpg"
    grid.save(grid_jpg, "JPEG", quality=88, optimize=True)

    # Multi-AR Shifted Square Crop check
    ar_specs = [(512, 768), (768, 512), (512, 512), (672, 512)]
    ar_imgs: list[tuple[str, Image.Image]] = []
    for idx, (aw, ah) in enumerate(ar_specs):
        p_idx = idx % len(prompts)
        g_ar = torch.Generator(device=device).manual_seed(seed + 100 + idx)
        z_ar = torch.randn((1, 4, ah // 8, aw // 8), generator=g_ar, device=device, dtype=torch.float32)
        pm_ar = make_axial_pos_no_cache(ah // 16, aw // 16, device=device, dtype=amp_dtype)[None]
        log_ar_t = torch.tensor([math.log(float(aw) / float(ah))], device=device, dtype=amp_dtype)
        z_gen = _euler_cfg_sample(
            model, z_ar, pos_emb[p_idx : p_idx + 1], neg_emb[p_idx : p_idx + 1],
            pm_ar, log_ar_t, num_steps, cfg_scale, tread_gamma2, amp_dtype,
            num_loops=num_loops,
        )
        ar_imgs.append((f"{aw}x{ah}", decode_eq_sdxl(vae, z_gen, mean, std)[0]))

    # Loop-progression comparison grid (Loop x1 .. Loop xN on 4 fixed prompts, same seed!)
    loops_jpg: Path | None = None
    if num_loops > 1:
        n_lp = min(4, len(prompts))
        loop_levels = list(range(1, num_loops + 1)) if num_loops <= 4 else [1, 2, max(3, num_loops // 2), num_loops]
        cols_lp: list[list[Image.Image]] = []
        for l_cnt in loop_levels:
            if l_cnt == num_loops:
                cols_lp.append(imgs[:n_lp])
            else:
                z_l = _euler_cfg_sample(
                    model, z[:n_lp], pos_emb[:n_lp], neg_emb[:n_lp], pos_sq[:n_lp], ar_sq[:n_lp],
                    num_steps, cfg_scale, tread_gamma2, amp_dtype, num_loops=l_cnt,
                )
                cols_lp.append(decode_eq_sdxl(vae, z_l, mean, std))
        hdr_h = 28
        lp_grid = Image.new("RGB", (resolution * len(loop_levels), hdr_h + resolution * n_lp), (18, 18, 22))
        draw_lp = ImageDraw.Draw(lp_grid)
        for c_i, l_cnt in enumerate(loop_levels):
            draw_lp.text((c_i * resolution + 12, 7), f"Loop x{l_cnt}", fill=(240, 240, 245))
            for r_i in range(n_lp):
                lp_grid.paste(cols_lp[c_i][r_i], (c_i * resolution, hdr_h + r_i * resolution))
        loops_jpg = out_dir / f"val_step_{step:06d}_loops_grid.jpg"
        lp_grid.save(loops_jpg, "JPEG", quality=88, optimize=True)

    # Oracle CroCo-LFQ Conditioning Grid: [Real GT | DiT(Prompt + 32 LFQ) | DiT(Prompt only)]
    lfq_oracle_jpg: Path | None = None
    if lfq_cond is not None and croco_lfq is not None and val_oracle_imgs is not None and val_oracle_caps:
        n_or = min(4, val_oracle_imgs.size(0), len(val_oracle_caps))
        or_u8 = val_oracle_imgs[:n_or].to(device)
        or_caps = list(val_oracle_caps[:n_or])
        or_neg = [VAL_NEG_PROMPT] * n_or
        or_ptok = tokenizer(or_caps, padding="longest", pad_to_multiple_of=8, truncation=True, max_length=128, return_tensors="pt")
        or_ntok = tokenizer(or_neg, padding="longest", pad_to_multiple_of=8, truncation=True, max_length=128, return_tensors="pt")
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            or_codes = croco_lfq.encode_indices(or_u8, is_normalized=False)
            or_pemb = text_encoder(input_ids=or_ptok.input_ids.to(device), attention_mask=or_ptok.attention_mask.to(device))
            or_nemb = text_encoder(input_ids=or_ntok.input_ids.to(device), attention_mask=or_ntok.attention_mask.to(device))
            or_lfq = lfq_cond(or_codes)
            or_null = lfq_cond.null_tokens(n_or, device, or_pemb.dtype)
            or_with_lfq = torch.cat([or_pemb, or_lfq.to(or_pemb.dtype)], dim=1)
            or_txt_only = torch.cat([or_pemb, or_null.to(or_pemb.dtype)], dim=1)
            or_uncond = torch.cat([or_nemb, or_null.to(or_nemb.dtype)], dim=1)

        g_or = torch.Generator(device=device).manual_seed(seed + 555)
        z_or = torch.randn((n_or, 4, lat_s, lat_s), generator=g_or, device=device, dtype=torch.float32)
        ar_or = torch.zeros(n_or, device=device, dtype=amp_dtype)
        pm_or = make_axial_pos_no_cache(lat_s // 2, lat_s // 2, device=device, dtype=amp_dtype)[None].expand(n_or, -1, -1)
        z_with = _euler_cfg_sample(
            model, z_or, or_with_lfq, or_uncond, pm_or, ar_or, num_steps, cfg_scale, tread_gamma2, amp_dtype, num_loops=num_loops
        )
        z_only = _euler_cfg_sample(
            model, z_or, or_txt_only, or_uncond, pm_or, ar_or, num_steps, cfg_scale, tread_gamma2, amp_dtype, num_loops=num_loops
        )
        imgs_with = decode_eq_sdxl(vae, z_with, mean, std)
        imgs_only = decode_eq_sdxl(vae, z_only, mean, std)
        hdr_h = 28
        or_grid = Image.new("RGB", (resolution * 3, hdr_h + resolution * n_or), (18, 18, 22))
        draw_or = ImageDraw.Draw(or_grid)
        for c_i, lbl in enumerate(["Real GT (Source -> 32 LFQ)", "DiT (Prompt + 32 LFQ)", "DiT (Prompt Only)"]):
            draw_or.text((c_i * resolution + 10, 7), lbl, fill=(240, 240, 245))
        for r_i in range(n_or):
            gt_pil = Image.fromarray(val_oracle_imgs[r_i].permute(1, 2, 0).cpu().numpy()).resize(
                (resolution, resolution), Image.Resampling.BICUBIC
            )
            or_grid.paste(gt_pil, (0, hdr_h + r_i * resolution))
            or_grid.paste(imgs_with[r_i], (resolution, hdr_h + r_i * resolution))
            or_grid.paste(imgs_only[r_i], (resolution * 2, hdr_h + r_i * resolution))
        lfq_oracle_jpg = out_dir / f"val_step_{step:06d}_lfq_oracle.jpg"
        or_grid.save(lfq_oracle_jpg, "JPEG", quality=88, optimize=True)

    if vae_was_cpu:
        vae.to("cpu")
    torch.cuda.empty_cache()

    header_h = 26
    cell_h = max(im.height for _, im in ar_imgs)
    total_w = sum(im.width for _, im in ar_imgs)
    ar_grid = Image.new("RGB", (total_w, header_h + cell_h), (18, 18, 22))
    draw = ImageDraw.Draw(ar_grid)
    x_off = 0
    for label, im in ar_imgs:
        draw.text((x_off + 10, 6), label, fill=(240, 240, 245))
        ar_grid.paste(im, (x_off, header_h + (cell_h - im.height) // 2))
        x_off += im.width
    ar_jpg = out_dir / f"val_step_{step:06d}_ar_grid.jpg"
    ar_grid.save(ar_jpg, "JPEG", quality=88, optimize=True)

    lp_msg = f" & Loops -> {loops_jpg.name}" if loops_jpg is not None else ""
    or_msg = f" & LFQ-Oracle -> {lfq_oracle_jpg.name}" if lfq_oracle_jpg is not None else ""
    print(f"[val] Saved {len(imgs)} square samples (Loop x{num_loops}) -> {grid_jpg.name} & Multi-AR -> {ar_jpg.name}{lp_msg}{or_msg}", flush=True)
    model.train()
    if lfq_cond is not None:
        lfq_cond.train()
    return grid_jpg, ar_jpg, loops_jpg, lfq_oracle_jpg


def load_val_prompts(prompts_file: str, num_prompts: int = 12) -> list[str]:
    if prompts_file and Path(prompts_file).exists():
        lines = [l.strip() for l in Path(prompts_file).read_text(encoding="utf-8").splitlines() if l.strip()]
        return [re.sub(r"^\[\d+\]\s*", "", l) for l in lines][:num_prompts]
    return list(VAL_PROMPTS[:num_prompts])


def prune_old_checkpoints(out_dir: Path, keep_last_n: int, prefix: str = "hdm_v2_") -> list[str]:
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
# 5. CLI & Main Training Loop (Pure OG Unshifted Logit-Normal(0, 1) FM)
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="HDM v2 Trainer: Pure Rectified Flow + Shifted Square Crop on EQ-SDXL 4ch + MMDiT4 + 3-layer Qwen3"
    )
    # Data & Dual-Stream Sources (`Shio-Koube/Anima-gen` + `nyanko-devs/danbooru2026`)
    p.add_argument("--hf_repo", type=str, default="Shio-Koube/Anima-gen", help="Anima-gen WDS dataset repo (set '' for Danbooru2026 only)")
    p.add_argument("--local_wds_dir", type=str, default="", help="Optional local directory of Anima data-*.tar shards")
    p.add_argument("--latents_repo", type=str, default="", help="Optional pre-encoded EQ-SDXL latent repo (skips VAE encode)")
    p.add_argument("--cache_dir", type=str, default="./cache/hdm_v2_latents", help="Local dir when using --latents_repo")
    p.add_argument("--start_shard", type=int, default=120, help="Inclusive start shard ID for Anima-gen (default 120)")
    p.add_argument("--num_shards", type=int, default=80, help="Number of Anima-gen shards starting at --start_shard (default 80 -> 120..199)")
    p.add_argument("--anima_tag", type=str, default="anima_generated", help="Tag added to all images from Anima-gen (set '' to disable)")
    p.add_argument("--danbooru_repo", type=str, default="nyanko-devs/danbooru2026", help="Real Danbooru2026 HF dataset repo (set '' to disable dual stream)")
    p.add_argument("--danbooru_local_dir", type=str, default="", help="Optional local dir of pre-cached Danbooru .tar shards (e.g. /data/danbooru_cache_80)")
    p.add_argument("--danbooru_ratio", type=float, default=0.5, help="Fraction of each batch sampled from Danbooru2026 (0.5 = 50/50 mix with Anima-gen)")
    p.add_argument("--danbooru_start_shard", type=int, default=0, help="Inclusive start shard ID for Danbooru2026")
    p.add_argument("--danbooru_num_shards", type=int, default=0, help="Number of Danbooru2026 shards (0 = all original/data-*.tar shards)")
    p.add_argument("--danbooru_meta_parquet", type=str, default="", help="Optional local path to danbooru2026 posts-snapshot.parquet")
    p.add_argument("--danbooru_index_dir", type=str, default="/tmp/danbooru2026_anima_index", help="Local dir for mmap Danbooru2026 caption index (keeps /data lean)")
    p.add_argument("--danbooru_ratings", type=str, default="", help="Comma-separated allowed ratings e.g. 'g,s' ('' = all g,s,q,e matching Anima-gen)")
    p.add_argument("--danbooru_min_score", type=int, default=-999999, help="Min Danbooru score (-999999 = no filter, matching Anima-gen)")
    p.add_argument("--danbooru_min_year", type=int, default=0, help="Min Danbooru year (0 = all years)")
    p.add_argument("--danbooru_min_side", type=int, default=256, help="Skip Danbooru images with min(W, H) < this")
    p.add_argument("--danbooru_max_ar", type=float, default=3.0, help="Skip Danbooru images with extreme aspect ratio > this")
    p.add_argument("--decode_workers", type=int, default=4, help="Parallel CPU PIL decode/crop threads per stream")
    p.add_argument("--keep_tar_cache", action="store_true", default=False, help="Keep downloaded .tar shards in HF cache (default: delete after reading)")
    p.add_argument("--max_ram_shards", type=int, default=20, help="Max pre-encoded latent shards kept in RAM (when --latents_repo is set)")

    # Shifted Square Crop ("Patch Training")
    p.add_argument("--crop_size", type=int, default=512, help="Square crop pixel size (512 -> 64x64 EQ-SDXL latent)")
    p.add_argument("--compile_vae", action="store_true", default=True)
    p.add_argument("--no_compile_vae", dest="compile_vae", action="store_false")

    # Backbone & Architecture (EQ-SDXL 4ch + MMDiT4 + 3-layer Qwen3)
    p.add_argument("--hdm_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime", help="Base HF repo for VAE/tokenizer/Qwen3/config")
    p.add_argument("--init_ckpt_repo", type=str, default="Shio-Koube/HDM-xut-340M-anima-poc", help="HF repo of pretrained checkpoint (set '' for base --hdm_repo)")
    p.add_argument("--init_ckpt_file", type=str, default="hdm_epoch_002.safetensors", help="Filename inside --init_ckpt_repo")
    p.add_argument("--init_ckpt_local", type=str, default="", help="Optional local .safetensors checkpoint (overrides --init_ckpt_repo)")
    p.add_argument("--te_layers", type=str, default="10,19,28", help="Comma-separated 1-indexed Qwen3 layers")
    p.add_argument("--mmdit_layers", type=int, default=4, help="First N layers converted to double-stream MMDiT")
    p.add_argument("--mmdit_separate_attn", action="store_true", default=True)
    p.add_argument("--mmdit_joint_attn", dest="mmdit_separate_attn", action="store_false")
    p.add_argument("--tread_rate", type=float, default=0.5)
    p.add_argument("--tread_grid_size", type=int, default=4)

    # Looped-DiT (arXiv:2609.40305v1, Option 1: Auto-adapted Middle Decoder + XSA + Deep Supervision)
    p.add_argument("--loop", type=int, default=1, help="Number of loops N for Looped-DiT middle decoder (1 = off, e.g. 3 or 4)")
    p.add_argument("--loop_xsa", action="store_true", default=True, help="Enable parameter-free Exclusive Self-Attention (XSA) in looped blocks")
    p.add_argument("--no_loop_xsa", dest="loop_xsa", action="store_false")
    p.add_argument("--loop_xsa_warmup", type=int, default=500, help="Steps to linearly ramp XSA alpha 0->1 when continuing from non-looped ckpt (0 on resume)")
    p.add_argument("--loop_loss_mode", type=str, default="final_mean", choices=["final_mean", "exp", "final_only"], help="Deep Supervision loop loss weighting (paper best: final_mean)")

    # Stage-3 CroCo-LFQ (32 x 2^12 visual token conditioning + optional Stage-2 Qwen3 validator)
    p.add_argument("--croco_lfq_ckpt", type=str, default="", help="Path to Stage-1 croco_lfq_latest.safetensors (enables 32 x 2^12 LFQ conditioning)")
    p.add_argument("--croco_lfq_config", type=str, default="", help="Optional path to croco_lfq_config.json (auto-detected beside ckpt)")
    p.add_argument("--qwen_lfq_ckpt", type=str, default="", help="Optional Stage-2 qwen_lfq_latest.safetensors for end-to-end Text->Qwen->LFQ->DiT validation")
    p.add_argument("--lfq_cond_layers", type=int, default=2, help="Transformer depth of CroCoLFQConditioner adapter")
    p.add_argument("--lfq_cond_dim", type=int, default=512, help="Hidden width of CroCoLFQConditioner adapter")
    p.add_argument("--lfq_cond_lr", type=float, default=1e-4, help="AdamW LR for CroCoLFQConditioner parameters")
    p.add_argument("--lfq_drop_prob", type=float, default=0.15, help="Independent dropout probability for LFQ tokens during training")
    p.add_argument("--joint_drop_prob", type=float, default=0.05, help="Joint dropout probability dropping BOTH text & LFQ tokens (uncond CFG)")
    p.add_argument("--qwen_val_temp", type=float, default=0.9, help="Sampling temperature when --qwen_lfq_ckpt generates val tokens")
    p.add_argument("--qwen_val_top_p", type=float, default=0.95, help="Top-p nucleus threshold for Stage-2 val token sampling")
    p.add_argument("--qwen_val_cfg", type=float, default=2.0, help="Logit CFG scale for Stage-2 val token sampling")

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
    p.add_argument("--cond_drop_prob", type=float, default=0.10, help="Caption dropout probability for CFG")
    p.add_argument("--tag_dropout", type=float, default=0.1)
    p.add_argument("--max_ctx_len", type=int, default=128)
    p.add_argument("--grad_ckpt", type=str, default="false", choices=["auto", "true", "half", "false"])
    p.add_argument("--activation_memory_budget", type=float, default=1.0)
    p.add_argument("--compile", action="store_true", default=True)
    p.add_argument("--no_compile", dest="compile", action="store_false")
    p.add_argument("--compile_te", action="store_true", default=True)
    p.add_argument("--no_compile_te", dest="compile_te", action="store_false")

    # Resume, Validation, Saving & Logging
    p.add_argument("--resume", type=str, default="", help="Path to hdm_v2_latest.safetensors to resume")
    p.add_argument("--val_prompts_file", type=str, default="")
    p.add_argument("--val_num_prompts", type=int, default=12)
    p.add_argument("--val_res", type=int, default=512)
    p.add_argument("--val_steps", type=int, default=24)
    p.add_argument("--val_cfg", type=float, default=3.5)
    p.add_argument("--val_tread_gamma2", type=float, default=0.5)
    p.add_argument("--val_every", type=int, default=0, help="Validate every N steps (0 = time/epoch based)")
    p.add_argument("--val_every_minutes", type=float, default=60.0)
    p.add_argument("--val_step0", action="store_true", default=False)
    p.add_argument("--save_every", type=int, default=1, help="Save checkpoint every N epochs")
    p.add_argument("--save_every_minutes", type=float, default=60.0)
    p.add_argument("--keep_last_n", type=int, default=3, help="Keep only the N newest tagged checkpoints (0 = keep all; latest always kept)")
    p.add_argument("--save_dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"], help="Dtype for tagged archival checkpoints (latest stays FP32)")
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--out_dir", type=str, default="./outputs/hdm_v2")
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
        if args.loop > 1:
            grad_ckpt = False if vram_gb >= 44.0 else "half"
        else:
            grad_ckpt = False if vram_gb >= 22.0 else "half"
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
        f"Shards={args.start_shard:04d}..{end_shard_incl:04d} ({args.num_shards}) | OG Rectified Flow FM",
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

    # 1. Load native EQ-SDXL-VAE (GPU in streaming mode, CPU in pre-encoded mode)
    use_preencoded = bool(args.latents_repo and args.latents_repo.strip())
    print(f"Loading native EQ-SDXL-VAE from {args.hdm_repo}/vae...", flush=True)
    vae = AutoencoderKL.from_pretrained(args.hdm_repo, subfolder="vae", torch_dtype=amp_dtype).eval().requires_grad_(False)
    vae_mean, vae_std = get_eq_sdxl_stats(vae, device, amp_dtype)
    if not use_preencoded:
        vae.to(device)
        if args.compile_vae and device.type == "cuda":
            print(f"Compiling EQ-SDXL-VAE encoder for static {args.crop_size}x{args.crop_size} square crops...", flush=True)
            vae.encoder = torch.compile(vae.encoder, mode="default")

    # 2. Prepare Data Source (Dual-Stream: Shio-Koube/Anima-gen + nyanko-devs/danbooru2026)
    danbooru_index: CompactDanbooruIndex | None = None
    anima_tag = args.anima_tag.strip() or None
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
        use_danbooru = bool(args.danbooru_repo and args.danbooru_repo.strip() and args.danbooru_ratio > 0.0)
        has_anima_src = bool((args.hf_repo and args.hf_repo.strip()) or (args.local_wds_dir and Path(args.local_wds_dir).is_dir()))
        use_anima = has_anima_src and not (use_danbooru and args.danbooru_ratio >= 1.0)
        assert use_anima or use_danbooru, "At least one of --hf_repo / --local_wds_dir or --danbooru_repo must be enabled!"

        anima_loader = None
        if use_anima:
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
                f"[anima] Streaming Shifted Square Crop from {'local' if is_local else args.hf_repo}: "
                f"{len(shard_paths)} shards ({first_sid:04d}..{last_sid:04d}) | tag={anima_tag!r}",
                flush=True,
            )
            anima_loader = StreamingShiftedCropLoader(
                is_local=is_local,
                hf_repo=args.hf_repo,
                shard_paths=shard_paths,
                crop_size=args.crop_size,
                token_stride=16,
                tag_dropout=args.tag_dropout,
                required_tag=anima_tag,
                hf_token=hf_token,
                decode_workers=args.decode_workers,
                keep_tar_cache=args.keep_tar_cache,
                refresh_fn=(
                    None
                    if is_local
                    else (lambda: list_wds_shard_range(args.hf_repo, "", args.start_shard, args.num_shards, hf_token)[1])
                ),
            )

        danbooru_loader = None
        if use_danbooru:
            danbooru_index = CompactDanbooruIndex.load_or_build(
                index_dir=Path(args.danbooru_index_dir),
                danbooru_repo=args.danbooru_repo,
                meta_parquet=args.danbooru_meta_parquet,
                rating_filter=args.danbooru_ratings,
                min_score=args.danbooru_min_score,
                min_year=args.danbooru_min_year,
                hf_token=hf_token,
            )
            if args.danbooru_local_dir and Path(args.danbooru_local_dir).is_dir():
                dan_root = Path(args.danbooru_local_dir)
                all_local_dan = sorted(
                    str(p) for p in dan_root.rglob("*.tar")
                    if p.is_file() and not any(part.startswith(".") for part in p.relative_to(dan_root).parts)
                )
                dan_shards = filter_shard_range(all_local_dan, args.danbooru_start_shard, args.danbooru_num_shards)
                if not dan_shards:
                    dan_shards = (
                        all_local_dan[args.danbooru_start_shard : args.danbooru_start_shard + args.danbooru_num_shards]
                        if args.danbooru_num_shards > 0
                        else all_local_dan
                    )
                assert dan_shards, f"No .tar shards found in --danbooru_local_dir {args.danbooru_local_dir}!"
                dan_src_label = args.danbooru_local_dir
            else:
                dan_shards = list_danbooru_shards(
                    danbooru_repo=args.danbooru_repo,
                    start_shard=args.danbooru_start_shard,
                    num_shards=args.danbooru_num_shards,
                    hf_token=hf_token,
                )
                dan_src_label = args.danbooru_repo
            print(
                f"[danbooru] Streaming Shifted Square Crop from {dan_src_label}: "
                f"{len(dan_shards)} shards | {len(danbooru_index):,} indexed posts (Anima tag format, no anima_generated)",
                flush=True,
            )
            danbooru_loader = DanbooruShiftedCropLoader(
                danbooru_repo=args.danbooru_repo,
                shard_paths=dan_shards,
                index=danbooru_index,
                crop_size=args.crop_size,
                token_stride=16,
                tag_dropout=args.tag_dropout,
                min_side=args.danbooru_min_side,
                max_ar=args.danbooru_max_ar,
                hf_token=hf_token,
                decode_workers=args.decode_workers,
                keep_tar_cache=args.keep_tar_cache,
            )

        if anima_loader is not None and danbooru_loader is not None:
            data_store = DualStreamingShiftedCropLoader(
                anima_loader=anima_loader,
                danbooru_loader=danbooru_loader,
                danbooru_ratio=args.danbooru_ratio,
            )
            print(
                f"[data] Dual-stream active: {(1.0 - args.danbooru_ratio) * 100:.0f}% {args.hf_repo} (+{anima_tag}) "
                f"+ {args.danbooru_ratio * 100:.0f}% {args.danbooru_repo} (mixed per sample in every batch!)",
                flush=True,
            )
        elif anima_loader is not None:
            data_store = anima_loader
        else:
            data_store = danbooru_loader

    # 3. Load 3-Layer Qwen3-0.6B Text Encoder + Native 4ch HDM-340M + MMDiT4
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

    model = load_hdm_eqsdxl_v2(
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

    # Auto-adapt XUTBackBone to Looped-DiT Option 1 BEFORE torch.compile!
    loop_n = max(1, int(args.loop))
    loop_info = model.enable_looping(num_loops=loop_n, use_xsa=args.loop_xsa)
    xsa_warmup_steps = 0 if (args.resume or loop_n <= 1 or not args.loop_xsa) else max(0, int(args.loop_xsa_warmup))
    if loop_n > 1:
        if xsa_warmup_steps > 0:
            model.set_xsa_alpha(0.0)
        else:
            model.set_xsa_alpha(1.0)
        print(
            f"[loop] Looped-DiT Option 1 auto-adapted (depth={loop_info['depth']}): "
            f"Pre A={loop_info['pre_blocks']} | Looped B=dec[{loop_info['loop_stages'][0]}:{loop_info['loop_stages'][1]}] "
            f"({loop_info['loop_blocks']} blk, XSA={loop_info['xsa']}, warmup={xsa_warmup_steps}st) x {loop_n} | "
            f"Post C={loop_info['post_blocks']} | Effective depth={loop_info['effective_depth']} | "
            f"DeepSup={args.loop_loss_mode} (0 extra params!)",
            flush=True,
        )

    # Stage-3 CroCo-LFQ (32 x 2^12) Conditioner + optional Stage-2 Qwen3 Validator
    croco_lfq: CroCoLFQ | None = None
    lfq_cond: CroCoLFQConditioner | None = None
    qwen_lfq: Qwen3LFQGenerator | None = None
    extra_opt_groups: list[dict] = []
    if args.croco_lfq_ckpt and args.croco_lfq_ckpt.strip():
        assert not use_preencoded, "--croco_lfq_ckpt requires pixel streaming mode (cannot combine with --latents_repo)!"
        print(f"[lfq] Loading frozen Stage-1 CroCo-LFQ tokenizer from {args.croco_lfq_ckpt}...", flush=True)
        croco_lfq = load_croco_lfq(
            args.croco_lfq_ckpt,
            device=device,
            dtype=amp_dtype,
            config_path=args.croco_lfq_config or None,
            eval_frozen=True,
        )
        lfq_cond = CroCoLFQConditioner(
            ctx_dim=model.ctx_dim,
            num_tokens=croco_lfq.num_tokens,
            num_bits=croco_lfq.num_bits,
            hidden_dim=args.lfq_cond_dim,
            depth=args.lfq_cond_layers,
        ).to(device)
        # Initialize neutral baseline token from Qwen3 <pad> hidden state
        with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            pad_in = torch.tensor([[pad_id]], device=device, dtype=torch.long)
            pad_m = torch.ones_like(pad_in)
            pad_vec = text_encoder(input_ids=pad_in, attention_mask=pad_m)[0, 0]
            lfq_cond.init_neutral_from_qwen(pad_vec)
        # Load saved lfq_cond.* weights if resuming (or continuing from an LFQ-conditioned checkpoint)
        cond_src = args.resume or args.init_ckpt_local
        if cond_src and Path(cond_src).is_file():
            raw_c = clean_state_dict(load_file(cond_src, device="cpu"))
            lfq_sd = {k[len("lfq_cond.") :]: v for k, v in raw_c.items() if k.startswith("lfq_cond.")}
            if lfq_sd:
                lfq_cond.load_state_dict(lfq_sd, strict=True)
                print(f"[lfq] Loaded trained CroCoLFQConditioner weights ({len(lfq_sd)} tensors) from {cond_src}", flush=True)
        cond_decay, cond_no_decay = [], []
        for n_p, p_t in lfq_cond.named_parameters():
            if not p_t.requires_grad:
                continue
            if p_t.ndim < 2 or n_p.endswith(".bias") or "norm" in n_p or "emb" in n_p or "tok" in n_p:
                cond_no_decay.append(p_t)
            else:
                cond_decay.append(p_t)
        if cond_decay:
            extra_opt_groups.append({"params": cond_decay, "lr": args.lfq_cond_lr, "weight_decay": args.weight_decay})
        if cond_no_decay:
            extra_opt_groups.append({"params": cond_no_decay, "lr": args.lfq_cond_lr, "weight_decay": 0.0})
        lfq_p = sum(p.numel() for p in lfq_cond.parameters())
        print(
            f"[lfq] Stage-3 CroCoLFQConditioner active ({lfq_p / 1e6:.2f}M params, lr={args.lfq_cond_lr}, "
            f"tokens={croco_lfq.num_tokens}x2^{croco_lfq.num_bits}, lfq_drop={args.lfq_drop_prob}, joint_drop={args.joint_drop_prob})",
            flush=True,
        )
        if args.qwen_lfq_ckpt and args.qwen_lfq_ckpt.strip():
            print(f"[lfq] Loading Stage-2 Qwen3LFQGenerator for end-to-end validation from {args.qwen_lfq_ckpt}...", flush=True)
            qwen_lfq = load_qwen_lfq(
                args.qwen_lfq_ckpt,
                qwen_repo=args.hdm_repo,
                qwen_subfolder="text_encoder",
                device=device,
                dtype=amp_dtype,
                eval_frozen=True,
            )

    if args.compile and device.type == "cuda":
        act_budget = max(0.0, min(1.0, float(args.activation_memory_budget)))
        print(f"Compiling XUDiT blocks (dynamic=True, functorch.activation_memory_budget={act_budget})...", flush=True)
        model.compile_blocks(mode="default", dynamic=True, activation_memory_budget=act_budget)

    optimizer = build_mup_optimizer(
        model,
        base_lr=args.lr,
        weight_decay=args.weight_decay,
        use_cuda=(device.type == "cuda"),
        cautious_wd=args.cautious_wd,
        extra_param_groups=extra_opt_groups or None,
    )
    all_trainable_params = list(model.parameters()) + (list(lfq_cond.parameters()) if lfq_cond is not None else [])
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    print(
        f"[optim] {'CautiousAdamW' if args.cautious_wd else 'AdamW'} | muP base_lr={args.lr} | "
        f"groups={len(optimizer.param_groups)} | schedule=OG unshifted Logit-Normal(0,1) + linear Euler",
        flush=True,
    )

    val_prompts = load_val_prompts(args.val_prompts_file, num_prompts=args.val_num_prompts)
    (out_dir / "val_prompts.txt").write_text("\n".join(f"[{i + 1}] {p}" for i, p in enumerate(val_prompts)), encoding="utf-8")

    tok_lock = threading.Lock()
    pin_h2d = device.type == "cuda"
    save_dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}
    tagged_save_dtype = save_dtype_map[args.save_dtype]
    last_val_t = time.time()
    last_save_t = time.time()
    val_oracle_imgs: torch.Tensor | None = None
    val_oracle_caps: list[str] | None = None

    def _do_val(step_idx: int, caption: str, extra_log: dict | None = None):
        nonlocal last_val_t
        with tok_lock:
            g_path, ar_path, lp_path, or_path = run_validation(
                model,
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
                num_steps=args.val_steps,
                cfg_scale=args.val_cfg,
                tread_gamma2=args.val_tread_gamma2,
                seed=args.seed,
                num_loops=loop_n,
                lfq_cond=lfq_cond,
                croco_lfq=croco_lfq,
                qwen_lfq=qwen_lfq,
                val_oracle_imgs=val_oracle_imgs,
                val_oracle_caps=val_oracle_caps,
                qwen_val_temp=args.qwen_val_temp,
                qwen_val_top_p=args.qwen_val_top_p,
                qwen_val_cfg=args.qwen_val_cfg,
            )
        if wb is not None:
            import wandb
            payload = {
                "val/grid": wandb.Image(str(g_path), caption=caption),
                "val/ar_grid": wandb.Image(str(ar_path), caption=f"{caption} (Multi-AR)"),
            }
            if lp_path is not None:
                payload["val/loops_grid"] = wandb.Image(str(lp_path), caption=f"{caption} (Loop x1..x{loop_n})")
            if or_path is not None:
                payload["val/lfq_oracle_grid"] = wandb.Image(str(or_path), caption=f"{caption} (CroCo-LFQ Oracle)")
            if extra_log:
                payload.update(extra_log)
            wb.log(payload, step=step_idx)
        last_val_t = time.time()

    def _save_ckpt(tag: str, epoch_idx: int, step_idx: int):
        nonlocal last_save_t
        clean_sd = clean_state_dict(model.state_dict())
        if lfq_cond is not None:
            for k_c, v_c in lfq_cond.state_dict().items():
                clean_sd[f"lfq_cond.{k_c}"] = v_c.detach().cpu().contiguous()

        def _atomic_save(sd: dict[str, torch.Tensor], fname: str):
            dst = out_dir / fname
            tmp = out_dir / f"{fname}.tmp"
            save_file(sd, str(tmp))
            os.replace(tmp, dst)

        _atomic_save(clean_sd, "hdm_v2_latest.safetensors")
        _atomic_save(cast_state_dict_floating(clean_sd, tagged_save_dtype), f"hdm_v2_{tag}.safetensors")
        pruned = prune_old_checkpoints(out_dir, keep_last_n=args.keep_last_n, prefix="hdm_v2_")

        state_tmp = out_dir / "train_state.json.tmp"
        state_tmp.write_text(
            json.dumps(
                {
                    "epoch": epoch_idx,
                    "step": step_idx,
                    "tag": tag,
                    "latest": "hdm_v2_latest.safetensors",
                    "vae": "eq-sdxl-4ch",
                    "schedule": "og_unshifted_logit_normal",
                    "crop_size": args.crop_size,
                    "start_shard": args.start_shard,
                    "num_shards": args.num_shards,
                    "mmdit_layers": args.mmdit_layers,
                    "mmdit_separate_attn": args.mmdit_separate_attn,
                    "te_layers": te_layers,
                    "loop": loop_n,
                    "loop_xsa": bool(args.loop_xsa and loop_n > 1),
                    "loop_loss_mode": args.loop_loss_mode,
                    "croco_lfq_ckpt": args.croco_lfq_ckpt,
                    "qwen_lfq_ckpt": args.qwen_lfq_ckpt,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(state_tmp, out_dir / "train_state.json")
        last_save_t = time.time()
        prune_msg = f" | pruned {len(pruned)} old: {pruned}" if pruned else ""
        print(
            f"[ckpt] Saved hdm_v2_{tag}.safetensors ({args.save_dtype}) & hdm_v2_latest.safetensors (fp32) "
            f"(epoch={epoch_idx}, step={step_idx}, keep_last_n={args.keep_last_n}){prune_msg}",
            flush=True,
        )

    def _async_tokenize_prefetch(batch_iter, max_prefetch: int = 6):
        """Tokenize & pin batches in background thread so GPU never stalls on CPU work."""
        q: queue.Queue = queue.Queue(maxsize=max_prefetch)
        stop_ev = threading.Event()
        sentinel = object()
        use_lfq = lfq_cond is not None

        def _producer():
            try:
                for batch_data, pos_b, ar_b, caps_b in batch_iter:
                    if stop_ev.is_set():
                        break
                    caps_drop: list[str] = []
                    lfq_keep_list: list[bool] = []
                    for c in caps_b:
                        if use_lfq and random.random() < args.joint_drop_prob:
                            caps_drop.append("")
                            lfq_keep_list.append(False)
                        else:
                            caps_drop.append("" if random.random() < args.cond_drop_prob else c)
                            lfq_keep_list.append(True if not use_lfq else (random.random() >= args.lfq_drop_prob))
                    lfq_keep = torch.tensor(lfq_keep_list, dtype=torch.bool)
                    with tok_lock:
                        toks = tokenizer(
                            caps_drop,
                            padding="longest",
                            pad_to_multiple_of=8,
                            truncation=True,
                            max_length=args.max_ctx_len,
                            return_tensors="pt",
                        )
                    inp_ids = toks.input_ids
                    attn_m = toks.attention_mask
                    if pin_h2d:
                        batch_data = batch_data.pin_memory()
                        pos_b = pos_b.pin_memory()
                        ar_b = ar_b.pin_memory()
                        inp_ids = inp_ids.pin_memory()
                        attn_m = attn_m.pin_memory()
                        lfq_keep = lfq_keep.pin_memory()
                    item = (batch_data, pos_b, ar_b, inp_ids, attn_m, lfq_keep, list(caps_b))
                    while not stop_ev.is_set():
                        try:
                            q.put(item, timeout=0.2)
                            break
                        except queue.Full:
                            continue
            except Exception as exc:
                q.put(exc)
            finally:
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

    if args.val_step0:
        _do_val(args.start_step, f"Step {args.start_step} (init)")

    # 4. Main Training Loop
    global_step = int(args.start_step)
    ema_loss = None
    micro_idx = 0
    zero_gpu = torch.zeros((), device=device, dtype=torch.float32)
    acc_loss = zero_gpu.clone()
    acc_l1 = zero_gpu.clone()
    acc_ln = zero_gpu.clone()
    use_deep_sup = (loop_n > 1 and args.loop_loss_mode != "final_only")
    t_window = time.time()
    imgs_window = 0
    wait_ms_ema = 0.0
    stop_all = False
    last_epoch = int(args.start_epoch)

    model.train()
    if lfq_cond is not None:
        lfq_cond.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(args.start_epoch, args.epochs + 1):
        if stop_all:
            break
        last_epoch = epoch
        raw_iter = data_store.iter_epoch_batches(args.batch_size, epoch_seed=args.seed + epoch * 1009)
        prefetched = _async_tokenize_prefetch(raw_iter, max_prefetch=6)
        pbar_desc = f"HDM v2 Loop×{loop_n} Ep {epoch}/{args.epochs}" if loop_n > 1 else f"HDM v2 Crop Ep {epoch}/{args.epochs}"
        pbar = tqdm(desc=pbar_desc, dynamic_ncols=True)

        it = iter(prefetched)
        while True:
            t_wait0 = time.perf_counter()
            try:
                batch_data, pos_b, ar_b, inp_ids, attn_m, lfq_keep, raw_caps_b = next(it)
            except StopIteration:
                break
            wait_ms = (time.perf_counter() - t_wait0) * 1000.0
            wait_ms_ema = 0.9 * wait_ms_ema + 0.1 * wait_ms

            if xsa_warmup_steps > 0 and global_step <= xsa_warmup_steps:
                model.set_xsa_alpha(min(1.0, float(global_step) / float(xsa_warmup_steps)))

            b = batch_data.shape[0]
            if lfq_cond is not None and val_oracle_imgs is None and not use_preencoded:
                n_cap = min(4, b)
                val_oracle_imgs = batch_data[:n_cap].clone()
                val_oracle_caps = list(raw_caps_b[:n_cap])

            if use_preencoded:
                latents = batch_data.to(device=device, dtype=torch.float32, non_blocking=True)
            else:
                u8_gpu = batch_data.to(device=device, non_blocking=True)
                latents = encode_eq_sdxl_u8(vae, u8_gpu, vae_mean, vae_std, amp_dtype)

            with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                ctx = text_encoder(
                    input_ids=inp_ids.to(device, non_blocking=True),
                    attention_mask=attn_m.to(device, non_blocking=True),
                )
                lfq_codes = (
                    croco_lfq.encode_indices(u8_gpu, is_normalized=False)
                    if croco_lfq is not None
                    else None
                )

            pos_gpu = pos_b.to(device=device, dtype=amp_dtype, non_blocking=True)
            ar_gpu = ar_b.to(device=device, dtype=amp_dtype, non_blocking=True)

            # OG unshifted Logit-Normal(0, 1) Rectified Flow (+ Deep Supervision when --loop > 1)
            noise = torch.randn_like(latents, dtype=torch.float32)
            t = torch.sigmoid(torch.randn(b, 1, 1, 1, device=device))
            noisy = t * noise + (1.0 - t) * latents
            target = noise - latents

            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                if lfq_cond is not None and lfq_codes is not None:
                    lfq_ctx = lfq_cond(lfq_codes, keep_mask=lfq_keep.to(device, non_blocking=True))
                    ctx_in = torch.cat([ctx, lfq_ctx.to(ctx.dtype)], dim=1)
                else:
                    ctx_in = ctx
                pred = model(
                    noisy.to(amp_dtype),
                    t.view(b).to(amp_dtype),
                    ctx=ctx_in,
                    pos_map=pos_gpu,
                    addon_info=ar_gpu,
                    num_loops=loop_n,
                    return_loop_preds=use_deep_sup,
                )

            if use_deep_sup:
                fm_loss, l1_det, ln_det = compute_loop_deep_supervision_loss(pred, target, mode=args.loop_loss_mode)
            else:
                fm_loss = F.mse_loss(pred.float(), target)
                l1_det = fm_loss.detach()
                ln_det = fm_loss.detach()

            scale_loss = 1.0 / float(args.grad_accum)
            scaler.scale(fm_loss * scale_loss).backward()
            acc_loss = acc_loss + fm_loss.detach() * scale_loss
            acc_l1 = acc_l1 + l1_det * scale_loss
            acc_ln = acc_ln + ln_det * scale_loss
            imgs_window += b
            micro_idx += 1

            if micro_idx % args.grad_accum != 0:
                continue

            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(all_trainable_params, args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            pbar.update(1)

            if global_step % args.log_every == 0 or global_step == 1:
                l_val = float(acc_loss.item())
                l1_val = float(acc_l1.item())
                ln_val = float(acc_ln.item())
                # Track EMA on final-loop FM MSE (`ln_val`) so loss scale stays 1:1 comparable with --loop 1!
                ema_loss = ln_val if ema_loss is None else 0.98 * ema_loss + 0.02 * ln_val
                dt = max(time.time() - t_window, 1e-6)
                ips = imgs_window / dt
                t_window = time.time()
                imgs_window = 0

                if loop_n > 1:
                    pbar.set_postfix(
                        step=global_step,
                        l1=f"{l1_val:.4f}",
                        lN=f"{ln_val:.4f}",
                        ema=f"{ema_loss:.4f}",
                        ips=f"{ips:.1f}",
                        wait=f"{wait_ms_ema:.0f}ms",
                    )
                else:
                    pbar.set_postfix(
                        step=global_step,
                        fm=f"{l_val:.4f}",
                        ema=f"{ema_loss:.4f}",
                        ips=f"{ips:.1f}",
                        wait=f"{wait_ms_ema:.0f}ms",
                    )
                if wb is not None:
                    log_dict = {
                        "train/loss": l_val,
                        "train/fm_final": ln_val,
                        "train/ema_loss": ema_loss,
                        "train/img_per_sec": ips,
                        "train/data_wait_ms": wait_ms_ema,
                        "train/epoch": epoch,
                    }
                    if loop_n > 1:
                        log_dict["train/fm_loop1"] = l1_val
                        log_dict["train/loop_gain"] = l1_val - ln_val
                        if xsa_warmup_steps > 0:
                            log_dict["train/xsa_alpha"] = min(1.0, float(global_step) / float(xsa_warmup_steps))
                    if lfq_cond is not None:
                        log_dict["train/lfq_out_scale"] = float(lfq_cond.out_scale.detach().abs().mean().item())
                    wb.log(log_dict, step=global_step)

            acc_loss.zero_()
            acc_l1.zero_()
            acc_ln.zero_()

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

        pbar.close()
        if args.save_every > 0 and (epoch % args.save_every == 0):
            _save_ckpt(f"epoch_{epoch:03d}", epoch, global_step)
        if not stop_all and args.val_every == 0 and args.val_every_minutes <= 0:
            _do_val(global_step, f"Epoch {epoch} (Step {global_step})")

    _save_ckpt(f"final_step_{global_step:06d}", last_epoch, global_step)
    if danbooru_index is not None:
        danbooru_index.close()
    if wb is not None:
        wb.finish()
    print(f"Training complete! Final step={global_step}, outputs in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
