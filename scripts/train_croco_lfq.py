"""
Stage 1 Trainer: CroCo-LFQ (32 tokens x 2^12 = 4,096 LFQ codes) on real anime images
(`nyanko-devs/danbooru2026`, zero-disk Xet streaming).

Training objective (faithful to `naver/croco` + MagViT-v2 LFQ):
  - For each real anime image, constructs an overlapping multi-crop cross-view pair:
      * `img2` (Reference view): large/full crop (`scale 0.75..1.0`, shared flip) ->
        encoded by shared CroCo v2 ViT encoder -> compressed by 32-query causal
        bottleneck -> quantized via exact 12-bit LFQ (`2^12 = 4,096` codes/token).
      * `img1` (Target view): distinct overlapping shifted/zoomed crop (`scale 0.50..0.95`,
        co-visibility >= 60%, shared flip) -> 90% random patch masking -> CroCo v2
        cross-attention decoder attends ONLY to the 32 quantized LFQ tokens from `img2`.
  - Loss = `MaskedMSE(pred, mask, target)` (`norm_pix_loss=False` by default so anime
    colors/lighting are preserved for downstream DiT; pass `--norm_pix_loss` for exact
    per-patch normalized CroCo paper default) + exact 4,096-way MagViT-v2 LFQ entropy
    & commitment losses.

Usage (RunPod):
    python3 -u scripts/train_croco_lfq.py \
        --danbooru_repo nyanko-devs/danbooru2026 \
        --croco_preset vit_base \
        --img_size 224 \
        --batch_size 64 \
        --lr 2e-4 \
        --max_steps 100000 \
        --out_dir /data/outputs/croco_lfq \
        --wandb_project croco-lfq \
        --wandb_run_name croco-v2-vitb-lfq32x12-danbooru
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
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import get_token
from PIL import Image, ImageDraw, ImageEnhance
from safetensors.torch import load_file, save_file
from tqdm import tqdm

from xut.modules.croco_lfq import (
    CROCO_V2_PRESETS,
    CroCoLFQ,
    MaskedMSE,
    download_croco_pretrained,
)

Image.MAX_IMAGE_PIXELS = 200_000_000


# ---------------------------------------------------------------------------
# 1. Image Preprocessing & Overlapping Multi-Crop Cross-View Pair Sampling
# ---------------------------------------------------------------------------
def composite_rgb(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return img.convert("RGB")


def _sample_random_crop_box(
    w: int, h: int, scale_range: tuple[float, float], ratio_range: tuple[float, float]
) -> tuple[int, int, int, int]:
    """Return `(x0, y0, x1, y1)` pixel box using RandomResizedCrop geometry."""
    area = float(w * h)
    log_r0, log_r1 = math.log(ratio_range[0]), math.log(ratio_range[1])
    for _ in range(10):
        target_area = area * random.uniform(scale_range[0], scale_range[1])
        aspect = math.exp(random.uniform(log_r0, log_r1))
        cw = int(round(math.sqrt(target_area * aspect)))
        ch = int(round(math.sqrt(target_area / aspect)))
        if 0 < cw <= w and 0 < ch <= h:
            x0 = random.randint(0, w - cw)
            y0 = random.randint(0, h - ch)
            return x0, y0, x0 + cw, y0 + ch
    # Center fallback respecting aspect
    side = min(w, h)
    x0 = (w - side) // 2
    y0 = (h - side) // 2
    return x0, y0, x0 + side, y0 + side


def _box_intersection_frac(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> tuple[float, float]:
    """Return `(covis_a, iou)` where `covis_a = inter_area / area(box_a)`."""
    ix0 = max(box_a[0], box_b[0])
    iy0 = max(box_a[1], box_b[1])
    ix1 = min(box_a[2], box_b[2])
    iy1 = min(box_a[3], box_b[3])
    iw = max(0, ix1 - ix0)
    ih = max(0, iy1 - iy0)
    inter = float(iw * ih)
    area_a = float(max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])))
    area_b = float(max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])))
    covis_a = inter / area_a
    iou = inter / max(1.0, area_a + area_b - inter)
    return covis_a, iou


def _apply_mild_jitter(img: Image.Image, strength: float) -> Image.Image:
    if strength <= 0.0:
        return img
    img = ImageEnhance.Brightness(img).enhance(1.0 + random.uniform(-strength, strength))
    img = ImageEnhance.Contrast(img).enhance(1.0 + random.uniform(-strength, strength))
    img = ImageEnhance.Color(img).enhance(1.0 + random.uniform(-strength, strength))
    return img


def _fast_crop_resize_rgb(
    img: Image.Image, box: tuple[int, int, int, int], img_size: int, do_flip: bool
) -> Image.Image:
    """
    Fast anti-aliased crop+resize for high-res (up to 4MP) Danbooru2026 WebPs:
      - Uses Pillow's C `reducing_gap=3.0` (3-5x faster than full-res BICUBIC).
      - Applies horizontal flip & RGBA->RGB compositing AFTER shrinking to `img_size`
        (~80x fewer pixels processed than flipping/compositing at 2000x2000!).
    """
    crop = img.resize((img_size, img_size), Image.Resampling.BILINEAR, box=box, reducing_gap=3.0)
    if crop.mode != "RGB":
        crop = composite_rgb(crop)
    if do_flip:
        crop = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return crop


def sample_croco_anime_pair(
    img: Image.Image,
    img_size: int = 224,
    ref_scale: tuple[float, float] = (0.75, 1.0),
    tgt_scale: tuple[float, float] = (0.50, 0.95),
    min_covis: float = 0.60,
    max_iou: float = 0.92,
    hflip_prob: float = 0.5,
    color_jitter: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Construct an overlapping multi-crop CroCo `(img1, img2)` pair from a single anime image:
      - Shared horizontal flip so left/right layout matches consistently.
      - `img2` (Reference -> 32 LFQ tokens): full/large crop (`ref_scale`).
      - `img1` (Target -> 90% masked): distinct overlapping shifted/zoomed crop (`tgt_scale`)
        with >= `min_covis` of `img1` visible inside `img2` and `iou <= max_iou`.
    Returns compact `uint8` tensors `(u8_img1 [3, S, S], u8_img2 [3, S, S])`.
    """
    w, h = img.size
    do_flip = hflip_prob > 0.0 and random.random() < hflip_prob

    box2 = _sample_random_crop_box(w, h, ref_scale, (0.90, 1.11))
    box1 = None
    best_box1 = None
    best_covis = -1.0
    for _ in range(14):
        cand = _sample_random_crop_box(w, h, tgt_scale, (0.85, 1.18))
        covis, iou = _box_intersection_frac(cand, box2)
        if covis >= min_covis and iou <= max_iou:
            box1 = cand
            break
        if covis > best_covis:
            best_covis = covis
            best_box1 = cand

    if box1 is None:
        # Clean deterministic fallback: random zoomed sub-crop inside box2
        bx0, by0, bx1, by1 = box2
        bw, bh = max(16, bx1 - bx0), max(16, by1 - by0)
        sub_s = random.uniform(0.68, 0.90)
        sw = max(8, int(round(bw * sub_s)))
        sh = max(8, int(round(bh * sub_s)))
        dx = random.randint(0, max(0, bw - sw))
        dy = random.randint(0, max(0, bh - sh))
        box1 = (bx0 + dx, by0 + dy, bx0 + dx + sw, by0 + dy + sh) if best_covis < min_covis else best_box1

    im1 = _fast_crop_resize_rgb(img, box1, img_size, do_flip=do_flip)
    im2 = _fast_crop_resize_rgb(img, box2, img_size, do_flip=do_flip)
    if color_jitter > 0.0:
        im2 = _apply_mild_jitter(im2, color_jitter)

    u8_1 = torch.from_numpy(np.asarray(im1, dtype=np.uint8).transpose(2, 0, 1).copy())
    u8_2 = torch.from_numpy(np.asarray(im2, dtype=np.uint8).transpose(2, 0, 1).copy())
    return u8_1, u8_2


# ---------------------------------------------------------------------------
# 2. Zero-Disk Xet Streaming Loader for `nyanko-devs/danbooru2026` (Images Only)
# ---------------------------------------------------------------------------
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
    import re
    shard_re = re.compile(r"data-(\d+)")
    api = HfApi(token=hf_token)
    all_files = api.list_repo_files(repo_id=danbooru_repo, repo_type="dataset")
    tars = [f for f in all_files if f.startswith("original/") and f.endswith(".tar")]
    if not tars:
        tars = [f for f in all_files if f.endswith(".tar") and ("data-" in f or "shard" in f)]
    end_excl = start_shard + num_shards if num_shards > 0 else 10**9
    selected: list[tuple[int, str]] = []
    for f in tars:
        m = shard_re.search(Path(f).name)
        sid = int(m.group(1)) if m else None
        if sid is not None and start_shard <= sid < end_excl:
            selected.append((sid, f))
    selected.sort(key=lambda kv: kv[0])
    chosen = [p for _, p in selected] if selected else sorted(tars)
    assert chosen, f"No .tar shards found in {danbooru_repo}!"
    return chosen


class DanbooruCroCoPairLoader:
    """
    Zero-disk Xet streaming loader for real anime images (`nyanko-devs/danbooru2026` or
    local image/tar dir), emitting CroCo cross-view `(u8_img1, u8_img2)` pairs.
    No parquet metadata needed for Stage 1 -> instant startup!
    """

    def __init__(
        self,
        danbooru_repo: str,
        shard_paths: list[str],
        local_img_dir: str = "",
        img_size: int = 224,
        ref_scale: tuple[float, float] = (0.75, 1.0),
        tgt_scale: tuple[float, float] = (0.50, 0.95),
        min_covis: float = 0.60,
        min_side: int = 224,
        max_ar: float = 3.0,
        color_jitter: float = 0.0,
        hf_token: str | None = None,
        decode_workers: int = 0,
        pairs_per_image: int = 2,
        shuffle_buffer: int = 512,
        keep_tar_cache: bool = False,
    ):
        self.danbooru_repo = danbooru_repo
        self.shard_paths = list(shard_paths)
        self.local_img_dir = local_img_dir
        self.img_size = int(img_size)
        self.ref_scale = ref_scale
        self.tgt_scale = tgt_scale
        self.min_covis = float(min_covis)
        self.min_side = int(min_side)
        self.max_ar = float(max_ar)
        self.color_jitter = float(color_jitter)
        self.hf_token = hf_token
        auto_w = min(24, max(8, os.cpu_count() or 8))
        self.decode_workers = auto_w if int(decode_workers) <= 0 else max(1, int(decode_workers))
        self.pairs_per_image = max(1, int(pairs_per_image))
        self.shuffle_buffer = max(0, int(shuffle_buffer))
        self.keep_tar_cache = bool(keep_tar_cache)

    def _decode_one(self, img_bytes: bytes) -> list[tuple[torch.Tensor, torch.Tensor]]:
        try:
            im = Image.open(io.BytesIO(img_bytes))
            w, h = im.size
            if min(w, h) < self.min_side:
                return []
            if max(w, h) / max(1.0, float(min(w, h))) > self.max_ar:
                return []
            # JPEG DCT pre-downscale when applicable (no-op for WebP/PNG)
            if getattr(im, "format", None) == "JPEG":
                im.draft("RGB", (self.img_size * 2, self.img_size * 2))
            im.load()
            pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
            for _ in range(self.pairs_per_image):
                pairs.append(
                    sample_croco_anime_pair(
                        im,
                        img_size=self.img_size,
                        ref_scale=self.ref_scale,
                        tgt_scale=self.tgt_scale,
                        min_covis=self.min_covis,
                        color_jitter=self.color_jitter,
                    )
                )
            return pairs
        except Exception:
            return []

    def _stream_local_dir(self, seed: int, stop_ev: threading.Event):
        root = Path(self.local_img_dir)
        files = [
            p for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
        ]
        assert files, f"No image files found in --local_img_dir {root}!"
        rng = random.Random(seed)
        rng.shuffle(files)
        for p in files:
            if stop_ev.is_set():
                break
            for res in self._decode_one(p.read_bytes()):
                yield res

    def stream_samples(self, seed: int, stop_ev: threading.Event):
        if self.local_img_dir and Path(self.local_img_dir).is_dir():
            yield from self._stream_local_dir(seed, stop_ev)
            return

        from collections import deque

        rng = random.Random(seed)
        order = list(self.shard_paths)
        rng.shuffle(order)

        dl_pool = ThreadPoolExecutor(max_workers=1)
        dec_pool = ThreadPoolExecutor(max_workers=self.decode_workers)
        max_in_flight = self.decode_workers * 4
        try:
            next_dl = dl_pool.submit(_download_tar_xet, self.danbooru_repo, order[0], self.hf_token) if order else None
            for idx, sp in enumerate(order):
                if stop_ev.is_set():
                    break
                try:
                    local_tar = next_dl.result()
                except Exception as e:
                    print(f"[croco-data warn] Failed downloading {sp}: {e}", flush=True)
                    if idx + 1 < len(order):
                        next_dl = dl_pool.submit(_download_tar_xet, self.danbooru_repo, order[idx + 1], self.hf_token)
                    continue
                if idx + 1 < len(order):
                    next_dl = dl_pool.submit(_download_tar_xet, self.danbooru_repo, order[idx + 1], self.hf_token)

                in_flight: deque = deque()
                try:
                    with tarfile.open(local_tar, "r") as tf:
                        # Danbooru2026 shards are modulo-bucketed (ID % 1000) and ordered chronologically
                        # (2005 tiny images -> 2026 4MP WebPs). Shuffling members inside each shard eliminates
                        # both chronological batch drift AND the per-shard throughput sawtooth!
                        members = [
                            m for m in tf.getmembers()
                            if m.isfile()
                            and "." in m.name.rsplit("/", 1)[-1]
                            and m.name.rsplit(".", 1)[1].lower() in ("webp", "png", "jpg", "jpeg")
                        ]
                        rng.shuffle(members)

                        for m in members:
                            if stop_ev.is_set():
                                break
                            fobj = tf.extractfile(m)
                            if fobj is None:
                                continue
                            in_flight.append(dec_pool.submit(self._decode_one, fobj.read()))
                            if len(in_flight) >= max_in_flight:
                                for pair in in_flight.popleft().result():
                                    yield pair

                        while in_flight and not stop_ev.is_set():
                            for pair in in_flight.popleft().result():
                                yield pair
                except Exception as e:
                    print(f"[croco-data warn] Error reading {sp}: {e}", flush=True)
                finally:
                    if not self.keep_tar_cache:
                        _cleanup_cached_tar(local_tar)
        finally:
            dl_pool.shutdown(wait=False, cancel_futures=True)
            dec_pool.shutdown(wait=False, cancel_futures=True)

    def iter_epoch_batches(self, batch_size: int, epoch_seed: int, pin_memory: bool = True, max_prefetch: int = 12):
        q: queue.Queue = queue.Queue(maxsize=max_prefetch)
        stop_ev = threading.Event()
        sentinel = object()
        buf_cap = max(batch_size * 2, self.shuffle_buffer) if self.shuffle_buffer > 0 else 0

        def _producer():
            rng_buf = random.Random(epoch_seed + 1337)
            shuf_buf: list[tuple[torch.Tensor, torch.Tensor]] = []
            b1, b2 = [], []

            def _emit(u8_1: torch.Tensor, u8_2: torch.Tensor):
                b1.append(u8_1)
                b2.append(u8_2)
                if len(b1) >= batch_size:
                    t1 = torch.stack(b1[:batch_size])
                    t2 = torch.stack(b2[:batch_size])
                    if pin_memory:
                        t1 = t1.pin_memory()
                        t2 = t2.pin_memory()
                    del b1[:batch_size], b2[:batch_size]
                    while not stop_ev.is_set():
                        try:
                            q.put((t1, t2), timeout=0.2)
                            break
                        except queue.Full:
                            continue

            try:
                for pair in self.stream_samples(epoch_seed, stop_ev):
                    if buf_cap > 0:
                        if len(shuf_buf) < buf_cap:
                            shuf_buf.append(pair)
                            continue
                        j = rng_buf.randrange(buf_cap)
                        out_pair = shuf_buf[j]
                        shuf_buf[j] = pair
                        _emit(out_pair[0], out_pair[1])
                    else:
                        _emit(pair[0], pair[1])
                if shuf_buf and not stop_ev.is_set():
                    rng_buf.shuffle(shuf_buf)
                    for u1, u2 in shuf_buf:
                        _emit(u1, u2)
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


# ---------------------------------------------------------------------------
# 3. Validation Reconstruction Grid & Checkpoint Helpers
# ---------------------------------------------------------------------------
def _tensor_to_pil(img_chw: torch.Tensor) -> Image.Image:
    arr = (img_chw.detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


@torch.no_grad()
def run_croco_validation(
    model: CroCoLFQ,
    criterion: MaskedMSE,
    val_u8_1: torch.Tensor,
    val_u8_2: torch.Tensor,
    val_mask: torch.Tensor,
    out_dir: Path,
    step: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> tuple[Path, dict[str, float]]:
    """
    Render `[View2 Ref | View1 Masked (90%) | CroCo-LFQ Recon | View1 GT]` on 8 fixed real anime pairs.
    """
    was_training = model.training
    model.eval()
    img1 = model.preprocess_u8(val_u8_1.to(device))
    img2 = model.preprocess_u8(val_u8_2.to(device))
    mask = val_mask.to(device)

    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        out = model(img1, img2, fixed_mask=mask)
    recon_loss = float(criterion(out["pred"], out["mask"], out["target"]).item())
    perplexity = float(out["perplexity"].item())
    unique_codes = int(torch.unique(out["indices"]).numel())
    bit_mean = float(out["bit_mean"].item())

    pred_patches = out["pred"].float()
    tgt_patches = out["target"].float()
    if criterion.norm_pix_loss:
        # De-normalize predicted patches using target patch mean/std for clean RGB visualization
        p_mean = tgt_patches.mean(dim=-1, keepdim=True)
        p_std = (tgt_patches.var(dim=-1, keepdim=True) + 1e-6).sqrt()
        pred_patches = pred_patches * p_std + p_mean

    m_exp = mask.unsqueeze(-1).float()
    # Composite: keep 10% visible GT patches + fill 90% masked patches with decoder prediction
    comp_patches = tgt_patches * (1.0 - m_exp) + pred_patches * m_exp
    vis_only_patches = tgt_patches * (1.0 - m_exp)

    ref_rgb = model.denormalize_rgb(img2.float())
    gt_rgb = model.denormalize_rgb(img1.float())
    comp_rgb = model.denormalize_rgb(model.unpatchify(comp_patches))
    # For masked input preview, gray out masked patches cleanly in RGB space
    masked_rgb = model.denormalize_rgb(model.unpatchify(vis_only_patches))
    patch_mask_img = model.unpatchify(m_exp.expand_as(tgt_patches))
    masked_rgb = masked_rgb * (1.0 - patch_mask_img) + 0.18 * patch_mask_img

    s = model.img_size
    n = img1.size(0)
    hdr_h = 26
    labels = ["View2 Ref (-> 32 LFQ)", f"View1 Masked ({int(model.mask_ratio * 100)}%)", "CroCo-LFQ Recon", "View1 GT"]
    grid = Image.new("RGB", (s * 4, hdr_h + s * n), (18, 18, 22))
    draw = ImageDraw.Draw(grid)
    for c_i, lbl in enumerate(labels):
        draw.text((c_i * s + 8, 6), lbl, fill=(240, 240, 245))
    for r_i in range(n):
        row_imgs = [ref_rgb[r_i], masked_rgb[r_i], comp_rgb[r_i], gt_rgb[r_i]]
        for c_i, im_t in enumerate(row_imgs):
            grid.paste(_tensor_to_pil(im_t), (c_i * s, hdr_h + r_i * s))

    jpg_path = out_dir / f"val_step_{step:06d}_croco_grid.jpg"
    grid.save(jpg_path, "JPEG", quality=90, optimize=True)
    if was_training:
        model.train()
    metrics = {
        "val/recon_mse": recon_loss,
        "val/perplexity": perplexity,
        "val/unique_codes": float(unique_codes),
        "val/bit_mean": bit_mean,
    }
    return jpg_path, metrics


def build_croco_optimizer(
    model: CroCoLFQ,
    lr: float,
    backbone_lr_mult: float = 0.5,
    weight_decay: float = 0.05,
    use_cuda: bool = True,
) -> torch.optim.Optimizer:
    """CroCo AdamW(betas=(0.9, 0.95), wd=0.05) with zero WD on biases/norms & optional backbone LR multiplier."""
    new_prefixes = ("bottleneck_", "lfq.", "tok_pos_emb", "post_q_blocks.", "dec_abs_pos_scale")
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_new = name.startswith(new_prefixes)
        p_lr = lr if is_new else (lr * backbone_lr_mult)
        no_wd = (p.ndim < 2) or name.endswith(".bias") or ("norm" in name) or ("pos_emb" in name) or ("mask_token" in name) or ("queries" in name)
        p_wd = 0.0 if no_wd else weight_decay
        groups.setdefault((p_lr, p_wd), []).append(p)
    param_groups = [
        {"params": ps, "lr": g_lr, "base_lr": g_lr, "weight_decay": g_wd}
        for (g_lr, g_wd), ps in groups.items()
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.95), fused=use_cuda)


def set_cosine_lr(optimizer: torch.optim.Optimizer, step: int, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.05) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        mult = float(step + 1) / float(warmup_steps)
    elif total_steps > warmup_steps:
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        mult = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
    else:
        mult = 1.0
    max_lr = 0.0
    for pg in optimizer.param_groups:
        pg["lr"] = pg["base_lr"] * mult
        max_lr = max(max_lr, pg["lr"])
    return max_lr


def prune_old_checkpoints(out_dir: Path, keep_last_n: int, prefix: str = "croco_lfq_") -> list[str]:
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
    p = argparse.ArgumentParser(
        description="Stage 1: CroCo v2 + 32 x 2^12 LFQ Tokenizer on Real Anime Images (nyanko-devs/danbooru2026)"
    )
    # Data
    p.add_argument("--danbooru_repo", type=str, default="nyanko-devs/danbooru2026")
    p.add_argument("--danbooru_start_shard", type=int, default=0)
    p.add_argument("--danbooru_num_shards", type=int, default=0, help="0 = all original/data-*.tar shards")
    p.add_argument("--local_img_dir", type=str, default="", help="Optional local folder of anime images (skips HF)")
    p.add_argument("--min_side", type=int, default=224)
    p.add_argument("--max_ar", type=float, default=3.0)
    p.add_argument("--ref_scale_min", type=float, default=0.75)
    p.add_argument("--tgt_scale_min", type=float, default=0.50)
    p.add_argument("--min_covis", type=float, default=0.60, help="Min fraction of img1 overlapping img2")
    p.add_argument("--color_jitter", type=float, default=0.0, help="Optional mild jitter on img2 (0.0 = exact colors)")
    p.add_argument("--decode_workers", type=int, default=0, help="CPU WebP decode threads (0 = auto min(24, max(8, cpu_count)))")
    p.add_argument("--pairs_per_image", type=int, default=2, help="Distinct random cross-view pairs sampled per decoded 4MP WebP (shuffled across batches)")
    p.add_argument("--shuffle_buffer", type=int, default=512, help="Pair shuffle ring-buffer size so pairs from the same image spread across batches")
    p.add_argument("--keep_tar_cache", action="store_true", default=False)

    # CroCo Architecture & LFQ (32 x 2^12 = 4,096)
    p.add_argument("--croco_preset", type=str, default="vit_base", choices=list(CROCO_V2_PRESETS.keys()))
    p.add_argument("--init_croco_ckpt", type=str, default="", help="Optional local CroCo v2 .pth/.safetensors path")
    p.add_argument("--croco_cache_dir", type=str, default="/data/hf_cache/croco")
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--patch_size", type=int, default=16)
    p.add_argument("--mask_ratio", type=float, default=0.90)
    p.add_argument("--num_tokens", type=int, default=32)
    p.add_argument("--num_bits", type=int, default=12)
    p.add_argument("--bottleneck_layers", type=int, default=2)
    p.add_argument("--bottleneck_causal", action="store_true", default=True)
    p.add_argument("--no_bottleneck_causal", dest="bottleneck_causal", action="store_false")
    p.add_argument("--post_q_layers", type=int, default=1)
    p.add_argument("--norm_pix_loss", action="store_true", default=False, help="Per-patch normalized MSE (CroCo paper default; off by default to preserve anime color/palette)")
    p.add_argument("--entropy_loss_weight", type=float, default=0.10)
    p.add_argument("--commitment_loss_weight", type=float, default=0.25)
    p.add_argument("--diversity_gamma", type=float, default=1.0)
    p.add_argument("--inv_temperature", type=float, default=1.0, help="1.0 for standard LFQ, ~10.0 if --spherical")
    p.add_argument("--spherical", action="store_true", default=False, help="Use BSQ unit-sphere LFQ variant")
    p.add_argument("--soft_clamp", type=float, default=0.0)

    # Optimization & Runtime
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--start_epoch", type=int, default=1)
    p.add_argument("--start_step", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=100000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--backbone_lr_mult", type=float, default=0.5, help="LR multiplier for pretrained CroCo encoder/decoder")
    p.add_argument("--warmup_steps", type=int, default=1500)
    p.add_argument("--min_lr_ratio", type=float, default=0.05)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--grad_ckpt", action="store_true", default=False)
    p.add_argument("--compile", action="store_true", default=True)
    p.add_argument("--no_compile", dest="compile", action="store_false")

    # Resume, Logging & Checkpointing
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--val_num_images", type=int, default=8)
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--val_every_minutes", type=float, default=30.0)
    p.add_argument("--save_every_steps", type=int, default=5000)
    p.add_argument("--save_every_minutes", type=float, default=30.0)
    p.add_argument("--keep_last_n", type=int, default=3)
    p.add_argument("--save_dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--out_dir", type=str, default="./outputs/croco_lfq")
    p.add_argument("--wandb_project", type=str, default="")
    p.add_argument("--wandb_run_name", type=str, default="")
    p.add_argument("--wandb_run_id", type=str, default="")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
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

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or get_token()

    preset = CROCO_V2_PRESETS[args.croco_preset]
    model = CroCoLFQ(
        img_size=args.img_size,
        patch_size=args.patch_size,
        mask_ratio=args.mask_ratio,
        enc_embed_dim=preset["enc_embed_dim"],
        enc_depth=preset["enc_depth"],
        enc_num_heads=preset["enc_num_heads"],
        dec_embed_dim=preset["dec_embed_dim"],
        dec_depth=preset["dec_depth"],
        dec_num_heads=preset["dec_num_heads"],
        pos_embed=preset["pos_embed"],
        num_tokens=args.num_tokens,
        num_bits=args.num_bits,
        bottleneck_layers=args.bottleneck_layers,
        bottleneck_causal=args.bottleneck_causal,
        post_q_layers=args.post_q_layers,
        entropy_loss_weight=args.entropy_loss_weight,
        commitment_loss_weight=args.commitment_loss_weight,
        diversity_gamma=args.diversity_gamma,
        inv_temperature=args.inv_temperature,
        spherical=args.spherical,
        soft_clamp=args.soft_clamp,
        grad_ckpt=args.grad_ckpt,
    )

    if args.resume:
        raw_sd = load_file(args.resume, device="cpu")
        clean_sd = {k.replace("._orig_mod.", "."): v for k, v in raw_sd.items()}
        model.load_state_dict(clean_sd, strict=True)
        print(f"[croco-lfq] Resumed weights strictly from {args.resume}", flush=True)
    elif args.init_croco_ckpt:
        missing, unexpected = model.load_pretrained_croco(args.init_croco_ckpt)
        print(
            f"[croco-lfq] Initialized CroCo backbone from {args.init_croco_ckpt} "
            f"(new LFQ/bottleneck keys={len(missing)}, ignored={len(unexpected)})",
            flush=True,
        )
    elif preset["url"]:
        ckpt_file = download_croco_pretrained(args.croco_preset, args.croco_cache_dir)
        missing, unexpected = model.load_pretrained_croco(ckpt_file)
        print(
            f"[croco-lfq] Initialized CroCo v2 ({args.croco_preset}) from {ckpt_file.name} "
            f"(new LFQ/bottleneck keys={len(missing)}, ignored={len(unexpected)})",
            flush=True,
        )
    else:
        print(f"[croco-lfq] Training CroCo-LFQ ({args.croco_preset}) from scratch.", flush=True)

    model = model.to(device)
    tot_params = sum(p.numel() for p in model.parameters())
    print(
        f"Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'} ({vram_gb:.1f} GB) | "
        f"AMP={amp_dtype} | Params={tot_params / 1e6:.2f}M | Tokens={args.num_tokens} x 2^{args.num_bits} "
        f"({1 << args.num_bits:,} codes) | mask_ratio={args.mask_ratio} | norm_pix_loss={args.norm_pix_loss}",
        flush=True,
    )

    # Save architecture config immediately so Stage 2 & 3 can always locate it
    (out_dir / "croco_lfq_config.json").write_text(json.dumps(model.get_config(), indent=2), encoding="utf-8")

    train_model: nn.Module = model
    if args.compile and device.type == "cuda":
        print("[croco-lfq] Compiling CroCoLFQ with torch.compile(mode='default')...", flush=True)
        train_model = torch.compile(model, mode="default")

    bb_mult = 1.0 if args.croco_preset == "scratch" else args.backbone_lr_mult
    optimizer = build_croco_optimizer(
        model,
        lr=args.lr,
        backbone_lr_mult=bb_mult,
        weight_decay=args.weight_decay,
        use_cuda=(device.type == "cuda"),
    )
    criterion = MaskedMSE(norm_pix_loss=args.norm_pix_loss, masked=True)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    # Data Loader
    shard_paths: list[str] = []
    if not (args.local_img_dir and Path(args.local_img_dir).is_dir()):
        shard_paths = list_danbooru_shards(
            args.danbooru_repo,
            start_shard=args.danbooru_start_shard,
            num_shards=args.danbooru_num_shards,
            hf_token=hf_token,
        )
        print(f"[croco-data] Streaming {len(shard_paths)} shards from {args.danbooru_repo}", flush=True)
    else:
        print(f"[croco-data] Streaming local anime images from {args.local_img_dir}", flush=True)

    loader = DanbooruCroCoPairLoader(
        danbooru_repo=args.danbooru_repo,
        shard_paths=shard_paths,
        local_img_dir=args.local_img_dir,
        img_size=args.img_size,
        ref_scale=(args.ref_scale_min, 1.0),
        tgt_scale=(args.tgt_scale_min, 0.95),
        min_covis=args.min_covis,
        min_side=args.min_side,
        max_ar=args.max_ar,
        color_jitter=args.color_jitter,
        hf_token=hf_token,
        decode_workers=args.decode_workers,
        pairs_per_image=args.pairs_per_image,
        shuffle_buffer=args.shuffle_buffer,
        keep_tar_cache=args.keep_tar_cache,
    )
    print(
        f"[croco-data] decode_workers={loader.decode_workers} | pairs_per_image={loader.pairs_per_image} | "
        f"shuffle_buffer={loader.shuffle_buffer} | in-shard member shuffling=ON",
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

    save_dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}
    tagged_save_dtype = save_dtype_map[args.save_dtype]
    last_val_t = time.time()
    last_save_t = time.time()

    # Fixed validation pairs & fixed 90% mask (populated from the very first batch!)
    val_u8_1: torch.Tensor | None = None
    val_u8_2: torch.Tensor | None = None
    val_mask: torch.Tensor | None = None

    def _save_ckpt(tag: str, epoch_idx: int, step_idx: int):
        nonlocal last_save_t
        clean_sd = {k.replace("._orig_mod.", "."): v.detach().cpu().contiguous() for k, v in model.state_dict().items()}

        def _atomic(sd_dict: dict[str, torch.Tensor], fname: str):
            dst = out_dir / fname
            tmp = out_dir / f"{fname}.tmp"
            save_file(sd_dict, str(tmp))
            os.replace(tmp, dst)

        _atomic(clean_sd, "croco_lfq_latest.safetensors")
        tagged_sd = (
            {k: (v.to(dtype=tagged_save_dtype) if v.is_floating_point() else v) for k, v in clean_sd.items()}
            if tagged_save_dtype is not None
            else clean_sd
        )
        _atomic(tagged_sd, f"croco_lfq_{tag}.safetensors")
        pruned = prune_old_checkpoints(out_dir, keep_last_n=args.keep_last_n, prefix="croco_lfq_")

        cfg_tmp = out_dir / "croco_lfq_config.json.tmp"
        cfg_tmp.write_text(json.dumps(model.get_config(), indent=2), encoding="utf-8")
        os.replace(cfg_tmp, out_dir / "croco_lfq_config.json")

        st_tmp = out_dir / "train_state.json.tmp"
        st_tmp.write_text(
            json.dumps(
                {
                    "epoch": epoch_idx,
                    "step": step_idx,
                    "tag": tag,
                    "latest": "croco_lfq_latest.safetensors",
                    "preset": args.croco_preset,
                    "num_tokens": args.num_tokens,
                    "num_bits": args.num_bits,
                    "norm_pix_loss": args.norm_pix_loss,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(st_tmp, out_dir / "train_state.json")
        last_save_t = time.time()
        p_msg = f" | pruned {pruned}" if pruned else ""
        print(f"[ckpt] Saved croco_lfq_{tag}.safetensors & croco_lfq_latest.safetensors (step={step_idx}){p_msg}", flush=True)

    # Track sliding-window codebook utilization across all 2^12 = 4,096 codes
    codebook_size = 1 << args.num_bits
    code_hits_ema = torch.zeros(codebook_size, device=device, dtype=torch.float32)

    global_step = int(args.start_step)
    micro_idx = 0
    zero_g = torch.zeros((), device=device, dtype=torch.float32)
    acc_total = zero_g.clone()
    acc_recon = zero_g.clone()
    acc_aux = zero_g.clone()
    acc_ent = zero_g.clone()
    acc_commit = zero_g.clone()
    acc_s_ent = zero_g.clone()
    acc_b_ent = zero_g.clone()
    acc_ppl = zero_g.clone()
    acc_bmean = zero_g.clone()
    acc_bstd = zero_g.clone()
    last_indices: torch.Tensor | None = None
    ema_recon = None
    t_window = time.time()
    imgs_window = 0
    wait_ms_ema = 0.0
    stop_all = False
    last_epoch = int(args.start_epoch)

    train_model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(args.start_epoch, args.epochs + 1):
        if stop_all:
            break
        last_epoch = epoch
        batch_iter = loader.iter_epoch_batches(
            args.batch_size, epoch_seed=args.seed + epoch * 1009, pin_memory=(device.type == "cuda")
        )
        pbar = tqdm(desc=f"CroCo-LFQ Ep {epoch}/{args.epochs}", dynamic_ncols=True)
        it = iter(batch_iter)
        while True:
            t_w0 = time.perf_counter()
            try:
                u8_1, u8_2 = next(it)
            except StopIteration:
                break
            wait_ms = (time.perf_counter() - t_w0) * 1000.0
            wait_ms_ema = 0.9 * wait_ms_ema + 0.1 * wait_ms

            if val_u8_1 is None:
                n_val = min(args.val_num_images, u8_1.size(0))
                val_u8_1 = u8_1[:n_val].clone()
                val_u8_2 = u8_2[:n_val].clone()
                gen_m = torch.Generator(device="cpu").manual_seed(args.seed + 777)
                n_patches = model.patch_embed.num_patches
                n_mask = max(0, min(n_patches - 1, int(round(args.mask_ratio * n_patches))))
                val_mask = torch.argsort(torch.rand(n_val, n_patches, generator=gen_m), dim=1) < n_mask

            img1 = model.preprocess_u8(u8_1.to(device, non_blocking=True))
            img2 = model.preprocess_u8(u8_2.to(device, non_blocking=True))

            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = train_model(img1, img2)
                recon_loss = criterion(out["pred"], out["mask"], out["target"])
                aux_loss = out["aux_loss"]
                total_loss = recon_loss + aux_loss

            scale_l = 1.0 / float(args.grad_accum)
            scaler.scale(total_loss * scale_l).backward()

            acc_total = acc_total + total_loss.detach().float() * scale_l
            acc_recon = acc_recon + recon_loss.detach().float() * scale_l
            acc_aux = acc_aux + aux_loss.detach().float() * scale_l
            acc_ent = acc_ent + out["entropy_loss"].float() * scale_l
            acc_commit = acc_commit + out["commit_loss"].float() * scale_l
            acc_s_ent = acc_s_ent + out["per_sample_entropy"].float() * scale_l
            acc_b_ent = acc_b_ent + out["codebook_entropy"].float() * scale_l
            acc_ppl = acc_ppl + out["perplexity"].float() * scale_l
            acc_bmean = acc_bmean + out["bit_mean"].float() * scale_l
            acc_bstd = acc_bstd + out["bit_std"].float() * scale_l
            last_indices = out["indices"].detach()
            imgs_window += img1.size(0)
            micro_idx += 1

            # Update EMA codebook hit tracker on GPU (no sync!)
            with torch.no_grad():
                counts = torch.bincount(last_indices.reshape(-1), minlength=codebook_size).float()
                code_hits_ema.mul_(0.99).add_(counts, alpha=0.01)

            if micro_idx % args.grad_accum != 0:
                continue

            cur_lr = set_cosine_lr(
                optimizer, global_step, args.warmup_steps, args.max_steps, min_lr_ratio=args.min_lr_ratio
            )
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            pbar.update(1)

            if global_step % args.log_every == 0 or global_step == 1:
                tot_v = float(acc_total.item())
                rec_v = float(acc_recon.item())
                aux_v = float(acc_aux.item())
                ent_v = float(acc_ent.item())
                com_v = float(acc_commit.item())
                sent_v = float(acc_s_ent.item())
                bent_v = float(acc_b_ent.item())
                ppl_v = float(acc_ppl.item())
                bm_v = float(acc_bmean.item())
                bs_v = float(acc_bstd.item())
                ema_recon = rec_v if ema_recon is None else (0.98 * ema_recon + 0.02 * rec_v)
                dt = max(time.time() - t_window, 1e-6)
                ips = imgs_window / dt
                t_window = time.time()
                imgs_window = 0
                batch_unique = int(torch.unique(last_indices).numel()) if last_indices is not None else 0
                ema_usage = float((code_hits_ema > 1e-4).float().mean().item())

                pbar.set_postfix(
                    step=global_step,
                    mse=f"{rec_v:.4f}",
                    ema=f"{ema_recon:.4f}",
                    ppl=f"{ppl_v:.0f}",
                    use=f"{ema_usage * 100:.1f}%",
                    bmean=f"{bm_v:.2f}",
                    ips=f"{ips:.1f}",
                )
                if wb is not None:
                    wb.log(
                        {
                            "train/loss": tot_v,
                            "train/recon_mse": rec_v,
                            "train/ema_recon_mse": ema_recon,
                            "train/lfq_aux": aux_v,
                            "train/lfq_entropy": ent_v,
                            "train/lfq_commit": com_v,
                            "train/per_sample_entropy": sent_v,
                            "train/codebook_entropy": bent_v,
                            "train/codebook_perplexity": ppl_v,
                            "train/batch_unique_codes": batch_unique,
                            "train/ema_codebook_usage": ema_usage,
                            "train/bit_mean": bm_v,
                            "train/bit_std": bs_v,
                            "train/lr": cur_lr,
                            "train/img_per_sec": ips,
                            "train/data_wait_ms": wait_ms_ema,
                            "train/epoch": epoch,
                        },
                        step=global_step,
                    )

            acc_total.zero_()
            acc_recon.zero_()
            acc_aux.zero_()
            acc_ent.zero_()
            acc_commit.zero_()
            acc_s_ent.zero_()
            acc_b_ent.zero_()
            acc_ppl.zero_()
            acc_bmean.zero_()
            acc_bstd.zero_()

            now = time.time()
            due_val = (args.val_every > 0 and global_step % args.val_every == 0) or (
                args.val_every_minutes > 0 and (now - last_val_t) >= args.val_every_minutes * 60.0
            )
            if due_val and val_u8_1 is not None and val_u8_2 is not None and val_mask is not None:
                jpg_p, v_metrics = run_croco_validation(
                    model, criterion, val_u8_1, val_u8_2, val_mask, out_dir, global_step, device, amp_dtype
                )
                print(
                    f"[val] Step {global_step} | recon_mse={v_metrics['val/recon_mse']:.4f} | "
                    f"ppl={v_metrics['val/perplexity']:.0f} | uniq={int(v_metrics['val/unique_codes'])} -> {jpg_p.name}",
                    flush=True,
                )
                if wb is not None:
                    import wandb
                    v_metrics["val/croco_grid"] = wandb.Image(str(jpg_p), caption=f"Step {global_step}")
                    wb.log(v_metrics, step=global_step)
                last_val_t = time.time()

            due_save = (args.save_every_steps > 0 and global_step % args.save_every_steps == 0) or (
                args.save_every_minutes > 0 and (now - last_save_t) >= args.save_every_minutes * 60.0
            )
            if due_save:
                _save_ckpt(f"step_{global_step:06d}", epoch, global_step)

            if args.max_steps > 0 and global_step >= args.max_steps:
                stop_all = True
                break

        pbar.close()

    _save_ckpt(f"final_step_{global_step:06d}", last_epoch, global_step)
    if wb is not None:
        wb.finish()
    print(f"Stage 1 CroCo-LFQ training complete! Final step={global_step}, outputs in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
