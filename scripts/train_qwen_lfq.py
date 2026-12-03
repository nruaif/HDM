"""
Stage 2 Trainer: Train Qwen3-0.6B (`Qwen3LFQGenerator`) to autoregressively output the
32 discrete 2^12 (4,096-vocab) CroCo-LFQ visual tokens conditioned on Anima-formatted
Danbooru2026 captions.

Pipeline:
  1. Zero-disk Xet streams `(real anime image, Anima-formatted Danbooru caption)` from
     `nyanko-devs/danbooru2026` using `CompactDanbooruIndex` (exact same tag format as
     Stage 3 HDM `train_hdm_v2.py`!).
  2. Frozen Stage-1 `CroCoLFQ.encode_indices(u8_gpu)` extracts `[B, 32]` ground-truth
     LFQ token IDs (`0..4095`) on GPU on the fly (~2 ms/batch).
  3. Trains `Qwen3LFQGenerator` (full SFT by default or optional `--lora_rank > 0`) via
     left-padded text + causal visual token modeling (4,096-way cross-entropy + auxiliary
     12-bit binary BCE + 10% prompt dropout for CFG autoregressive sampling).
  4. Validates visually by decoding Qwen3's text-predicted 32 LFQ tokens through the
     frozen Stage-1 CroCo decoder alongside the oracle GT codes!

Usage (RunPod):
    python3 -u scripts/train_qwen_lfq.py \
        --croco_lfq_ckpt /data/outputs/croco_lfq/croco_lfq_latest.safetensors \
        --danbooru_repo nyanko-devs/danbooru2026 \
        --danbooru_index_dir /tmp/danbooru2026_anima_index \
        --batch_size 32 \
        --lr 1e-4 \
        --max_steps 50000 \
        --out_dir /data/outputs/qwen_lfq \
        --wandb_project qwen-lfq \
        --wandb_run_name qwen3-0.6b-croco-lfq32x12
"""

from __future__ import annotations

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
from huggingface_hub.utils import get_token
from PIL import Image, ImageDraw
from safetensors.torch import load_file
from tqdm import tqdm
from transformers import AutoTokenizer, Qwen3Model

from train_hdm_v2 import (
    CompactDanbooruIndex,
    _cleanup_cached_tar,
    _download_tar_xet,
    composite_rgb,
    list_danbooru_shards,
    normalize_anima_caption,
)
from xut.modules.croco_lfq import CroCoLFQ, load_croco_lfq
from xut.modules.qwen_lfq import Qwen3LFQGenerator, save_qwen_lfq

Image.MAX_IMAGE_PIXELS = 200_000_000
POST_ID_RE = re.compile(r"(\d+)$")


# ---------------------------------------------------------------------------
# 1. Paired Danbooru2026 (Image + Anima Caption) Zero-Disk Streaming Loader
# ---------------------------------------------------------------------------
def _crop_reference_square(img: Image.Image, img_size: int = 224, jitter_scale: float = 0.90) -> torch.Tensor:
    """
    Extract a full/near-full square crop matching Stage-1 `img2` distribution
    (no horizontal flip so directional Danbooru tags like 'looking left' remain accurate!).
    Uses `reducing_gap=3.0` + post-resize RGB compositing for 4x faster 4MP WebP decoding.
    """
    w, h = img.size
    side = min(w, h)
    if jitter_scale < 1.0:
        crop_s = max(16, int(round(side * random.uniform(jitter_scale, 1.0))))
    else:
        crop_s = side
    x0 = random.randint(0, max(0, w - crop_s)) if w > crop_s else 0
    y0 = random.randint(0, max(0, h - crop_s)) if h > crop_s else 0
    im_sq = img.resize(
        (img_size, img_size), Image.Resampling.BILINEAR, box=(x0, y0, x0 + crop_s, y0 + crop_s), reducing_gap=3.0
    )
    if im_sq.mode != "RGB":
        im_sq = composite_rgb(im_sq)
    return torch.from_numpy(np.asarray(im_sq, dtype=np.uint8).transpose(2, 0, 1).copy())


class _WdsDanbooruCaptionDecoder:
    """Top-level pickle-safe WebDataset stage for Stage 2 (opens mmap CompactDanbooruIndex lazily per worker)."""

    IMAGE_KEYS = ("webp", "jpg", "jpeg", "png")

    def __init__(
        self,
        index_dir: str,
        img_size: int = 224,
        tag_dropout: float = 0.10,
        min_side: int = 224,
        max_ar: float = 3.0,
    ):
        self.index_dir = str(index_dir)
        self.img_size = int(img_size)
        self.tag_dropout = float(tag_dropout)
        self.min_side = int(min_side)
        self.max_ar = float(max_ar)

    def __call__(self, src):
        idx = CompactDanbooruIndex(Path(self.index_dir))
        try:
            for sample in src:
                key = str(sample.get("__key__", ""))
                stem = key.rsplit("/", 1)[-1]
                pm = POST_ID_RE.search(stem)
                if pm is None:
                    continue
                raw_cap = idx.get(int(pm.group(1)))
                if not raw_cap:
                    continue
                img_bytes = None
                for k in self.IMAGE_KEYS:
                    if k in sample:
                        img_bytes = sample[k]
                        break
                if img_bytes is None:
                    continue
                try:
                    im = Image.open(io.BytesIO(img_bytes))
                    w, h = im.size
                    if min(w, h) < self.min_side:
                        continue
                    if max(w, h) / max(1.0, float(min(w, h))) > self.max_ar:
                        continue
                    if getattr(im, "format", None) == "JPEG":
                        im.draft("RGB", (self.img_size * 2, self.img_size * 2))
                    u8 = _crop_reference_square(im, img_size=self.img_size, jitter_scale=0.90)
                    cap = normalize_anima_caption(raw_cap, tag_shuffle=True, tag_dropout=self.tag_dropout, required_tag=None)
                    yield u8, cap
                except Exception:
                    continue
        finally:
            idx.close()


def _collate_u8_caps(batch: list[tuple[torch.Tensor, str]]) -> tuple[torch.Tensor, list[str]]:
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


class DanbooruImageCaptionLoader:
    """Zero-disk Xet streaming loader emitting `(u8_img [3, S, S], anima_caption)` from Danbooru2026."""

    def __init__(
        self,
        danbooru_repo: str,
        shard_paths: list[str],
        index: CompactDanbooruIndex,
        img_size: int = 224,
        tag_dropout: float = 0.10,
        min_side: int = 224,
        max_ar: float = 3.0,
        hf_token: str | None = None,
        decode_workers: int = 0,
        keep_tar_cache: bool = False,
    ):
        self.danbooru_repo = danbooru_repo
        self.shard_paths = list(shard_paths)
        self.index = index
        self.img_size = int(img_size)
        self.tag_dropout = float(tag_dropout)
        self.min_side = int(min_side)
        self.max_ar = float(max_ar)
        self.hf_token = hf_token
        auto_w = min(24, max(8, os.cpu_count() or 8))
        self.decode_workers = auto_w if int(decode_workers) <= 0 else max(1, int(decode_workers))
        self.keep_tar_cache = bool(keep_tar_cache)

    def _decode_one(self, item: tuple[bytes, str]):
        img_bytes, raw_cap = item
        try:
            im = Image.open(io.BytesIO(img_bytes))
            w, h = im.size
            if min(w, h) < self.min_side:
                return None
            if max(w, h) / max(1.0, float(min(w, h))) > self.max_ar:
                return None
            if getattr(im, "format", None) == "JPEG":
                im.draft("RGB", (self.img_size * 2, self.img_size * 2))
            u8 = _crop_reference_square(im, img_size=self.img_size, jitter_scale=0.90)
            cap = normalize_anima_caption(raw_cap, tag_shuffle=True, tag_dropout=self.tag_dropout, required_tag=None)
            return u8, cap
        except Exception:
            return None

    def stream_samples(self, seed: int, stop_ev: threading.Event):
        from collections import deque

        rng = random.Random(seed)
        order = list(self.shard_paths)
        rng.shuffle(order)

        dl_pool = ThreadPoolExecutor(max_workers=1)
        dec_pool = ThreadPoolExecutor(max_workers=self.decode_workers)
        max_in_flight = self.decode_workers * 4

        def _submit_if_remote(sp_str: str):
            if Path(sp_str).is_file():
                return None
            return dl_pool.submit(_download_tar_xet, self.danbooru_repo, sp_str, self.hf_token)

        try:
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
                        print(f"[qwen-data warn] Failed downloading {sp}: {e}", flush=True)
                        if idx + 1 < len(order):
                            next_dl = _submit_if_remote(order[idx + 1])
                        continue
                if idx + 1 < len(order):
                    next_dl = _submit_if_remote(order[idx + 1])

                in_flight: deque = deque()
                try:
                    with tarfile.open(local_tar, "r|", bufsize=1024 * 1024) as tf:
                        for m in tf:
                            if stop_ev.is_set():
                                break
                            if not m.isfile():
                                continue
                            name = m.name.rsplit("/", 1)[-1]
                            if "." not in name:
                                continue
                            stem, ext = name.rsplit(".", 1)
                            if ext.lower() not in ("webp", "png", "jpg", "jpeg"):
                                continue
                            pm = POST_ID_RE.search(stem)
                            if pm is None:
                                continue
                            raw_cap = self.index.get(int(pm.group(1)))
                            if not raw_cap:
                                continue
                            fobj = tf.extractfile(m)
                            if fobj is None:
                                continue
                            in_flight.append(dec_pool.submit(self._decode_one, (fobj.read(), raw_cap)))
                            if len(in_flight) >= max_in_flight:
                                res = in_flight.popleft().result()
                                if res is not None:
                                    yield res
                        while in_flight and not stop_ev.is_set():
                            res = in_flight.popleft().result()
                            if res is not None:
                                yield res
                except Exception as e:
                    print(f"[qwen-data warn] Error reading {sp}: {e}", flush=True)
                finally:
                    if not is_local and not self.keep_tar_cache:
                        _cleanup_cached_tar(local_tar)
        finally:
            dl_pool.shutdown(wait=False, cancel_futures=True)
            dec_pool.shutdown(wait=False, cancel_futures=True)

    def iter_epoch_batches(self, batch_size: int, epoch_seed: int, max_prefetch: int = 8):
        if self.shard_paths and all(Path(sp).is_file() for sp in self.shard_paths):
            try:
                import webdataset as wds
            except ImportError:
                wds = None
            if wds is not None:
                urls = list(self.shard_paths)
                random.Random(epoch_seed).shuffle(urls)
                n_workers = min(16, self.decode_workers, len(urls))
                pipeline = wds.DataPipeline(
                    wds.SimpleShardList(urls),
                    wds.split_by_worker,
                    wds.tarfile_to_samples(handler=wds.ignore_and_continue),
                    _WdsDanbooruCaptionDecoder(
                        index_dir=str(self.index.index_dir),
                        img_size=self.img_size,
                        tag_dropout=self.tag_dropout,
                        min_side=self.min_side,
                        max_ar=self.max_ar,
                    ),
                    wds.shuffle(512, initial=128),
                    wds.batched(batch_size, partial=False, collation_fn=_collate_u8_caps),
                )
                kwargs = dict(batch_size=None, num_workers=n_workers)
                if n_workers > 0:
                    kwargs["prefetch_factor"] = 4
                yield from wds.WebLoader(pipeline, **kwargs)
                return

        q: queue.Queue = queue.Queue(maxsize=max_prefetch)
        stop_ev = threading.Event()
        sentinel = object()

        def _producer():
            b_u8, b_cap = [], []
            try:
                for u8, cap in self.stream_samples(epoch_seed, stop_ev):
                    b_u8.append(u8)
                    b_cap.append(cap)
                    if len(b_u8) >= batch_size:
                        item = (torch.stack(b_u8[:batch_size]), b_cap[:batch_size])
                        b_u8, b_cap = b_u8[batch_size:], b_cap[batch_size:]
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


# ---------------------------------------------------------------------------
# 2. Validation (Metrics + Stage-1 CroCo Decoder Reconstruction Comparison)
# ---------------------------------------------------------------------------
def _tensor_to_pil(img_chw: torch.Tensor) -> Image.Image:
    arr = (img_chw.detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


@torch.no_grad()
def run_qwen_lfq_validation(
    qwen_gen: Qwen3LFQGenerator,
    croco_lfq: CroCoLFQ,
    tokenizer,
    val_u8: torch.Tensor,
    val_caps: list[str],
    val_mask: torch.Tensor,
    out_dir: Path,
    step: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_txt_len: int = 128,
    temperature: float = 0.85,
    top_p: float = 0.95,
    cfg_scale: float = 2.0,
    norm_pix_loss: bool = False,
    seed: int = 42,
) -> tuple[Path, dict[str, float]]:
    was_training = qwen_gen.training
    qwen_gen.eval()

    img_norm = croco_lfq.preprocess_u8(val_u8.to(device))
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        gt_codes = croco_lfq.encode_indices(img_norm, is_normalized=True)

    # 1. Teacher-forced validation accuracy & CE loss
    prev_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    try:
        toks = tokenizer(val_caps, padding="longest", truncation=True, max_length=max_txt_len, return_tensors="pt")
    finally:
        tokenizer.padding_side = prev_side
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        tf_out = qwen_gen(toks.input_ids.to(device), toks.attention_mask.to(device), gt_codes)

    # 2. True autoregressive generation from text prompts ONLY (with CFG!)
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        pred_codes = qwen_gen.generate_codes(
            val_caps,
            tokenizer,
            max_txt_len=max_txt_len,
            temperature=temperature,
            top_p=top_p,
            cfg_scale=cfg_scale,
            seed=seed,
        )

    gt_bits = qwen_gen.indices_to_bits01(gt_codes)
    pred_bits = qwen_gen.indices_to_bits01(pred_codes)
    gen_bit_match = float((gt_bits == pred_bits).float().mean().item())
    gen_exact_match = float((gt_codes == pred_codes).float().mean().item())
    gen_unique = int(torch.unique(pred_codes).numel())

    # 3. Decode BOTH GT codes and Qwen3-generated codes through frozen Stage-1 CroCo decoder
    mask_gpu = val_mask.to(device)
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        pred_gt, _, tgt_p = croco_lfq.decode_with_indices(img_norm, gt_codes, fixed_mask=mask_gpu, is_normalized=True)
        pred_qw, _, _ = croco_lfq.decode_with_indices(img_norm, pred_codes, fixed_mask=mask_gpu, is_normalized=True)

    def _recon_rgb(pred_p: torch.Tensor) -> torch.Tensor:
        pf = pred_p.float()
        tf = tgt_p.float()
        if norm_pix_loss:
            pm = tf.mean(dim=-1, keepdim=True)
            ps = (tf.var(dim=-1, keepdim=True) + 1e-6).sqrt()
            pf = pf * ps + pm
        m_exp = mask_gpu.unsqueeze(-1).float()
        comp = tf * (1.0 - m_exp) + pf * m_exp
        return croco_lfq.denormalize_rgb(croco_lfq.unpatchify(comp))

    gt_rgb = croco_lfq.denormalize_rgb(img_norm.float())
    m_exp = mask_gpu.unsqueeze(-1).float()
    vis_only = croco_lfq.denormalize_rgb(croco_lfq.unpatchify(tgt_p.float() * (1.0 - m_exp)))
    mask_img = croco_lfq.unpatchify(m_exp.expand_as(tgt_p.float()))
    masked_rgb = vis_only * (1.0 - mask_img) + 0.18 * mask_img
    oracle_rgb = _recon_rgb(pred_gt)
    qwen_rgb = _recon_rgb(pred_qw)

    s = croco_lfq.img_size
    n = img_norm.size(0)
    hdr_h = 26
    labels = ["GT Image", "90% Masked Probe", "Recon (GT 32 codes)", f"Recon (Qwen3 CFG={cfg_scale:.1f})"]
    grid = Image.new("RGB", (s * 4, hdr_h + s * n), (18, 18, 22))
    draw = ImageDraw.Draw(grid)
    for c_i, lbl in enumerate(labels):
        draw.text((c_i * s + 6, 6), lbl, fill=(240, 240, 245))
    for r_i in range(n):
        for c_i, im_t in enumerate([gt_rgb[r_i], masked_rgb[r_i], oracle_rgb[r_i], qwen_rgb[r_i]]):
            grid.paste(_tensor_to_pil(im_t), (c_i * s, hdr_h + r_i * s))

    jpg_path = out_dir / f"val_step_{step:06d}_qwen_lfq_grid.jpg"
    grid.save(jpg_path, "JPEG", quality=90, optimize=True)
    if was_training:
        qwen_gen.train()

    metrics = {
        "val/ce_loss": float(tf_out["ce_loss"].item()),
        "val/bit_loss": float(tf_out["bit_loss"].item()),
        "val/top1_acc": float(tf_out["top1_acc"].item()),
        "val/top5_acc": float(tf_out["top5_acc"].item()),
        "val/code_bit_acc": float(tf_out["code_bit_acc"].item()),
        "val/gen_bit_match": gen_bit_match,
        "val/gen_exact_match": gen_exact_match,
        "val/gen_unique_codes": float(gen_unique),
    }
    return jpg_path, metrics


def build_qwen_optimizer(
    model: Qwen3LFQGenerator,
    lr: float,
    vis_lr_mult: float = 3.0,
    weight_decay: float = 0.01,
    use_cuda: bool = True,
) -> torch.optim.Optimizer:
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_vis = not name.startswith("qwen.")
        p_lr = (lr * vis_lr_mult) if is_vis else lr
        no_wd = (p.ndim < 2) or name.endswith(".bias") or ("norm" in name) or ("embed" in name) or ("vis_bos" in name) or ("vis_slot_pos" in name)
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


def prune_old_checkpoints(out_dir: Path, keep_last_n: int, prefix: str = "qwen_lfq_") -> list[str]:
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
# 3. CLI & Main Training Loop
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Stage 2: Train Qwen3-0.6B to autoregressively output 32 x 2^12 CroCo-LFQ tokens"
    )
    # Stage-1 Tokenizer & Qwen3 Backbone
    p.add_argument("--croco_lfq_ckpt", type=str, required=True, help="Path to Stage-1 croco_lfq_latest.safetensors")
    p.add_argument("--croco_lfq_config", type=str, default="", help="Optional path to croco_lfq_config.json (auto-detected beside ckpt)")
    p.add_argument("--croco_norm_pix_loss", action="store_true", default=False, help="Match Stage-1 --norm_pix_loss for val visualization")
    p.add_argument("--qwen_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime")
    p.add_argument("--qwen_subfolder", type=str, default="text_encoder", help="Set '' if loading standalone Qwen/Qwen3-0.6B")
    p.add_argument("--tokenizer_subfolder", type=str, default="tokenizer", help="Set '' if loading standalone Qwen/Qwen3-0.6B")
    p.add_argument("--lora_rank", type=int, default=0, help="0 = full SFT of Qwen3-0.6B (recommended); >0 = LoRA rank (e.g. 32)")
    p.add_argument("--lora_alpha", type=float, default=64.0)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--bit_aux_weight", type=float, default=0.25, help="Auxiliary 12-bit BCE loss weight alongside 4,096-way CE")
    p.add_argument("--label_smoothing", type=float, default=0.0)

    # Data (`nyanko-devs/danbooru2026`, Anima tag format)
    p.add_argument("--danbooru_repo", type=str, default="nyanko-devs/danbooru2026")
    p.add_argument("--local_cache_dir", type=str, default="", help="Optional dir of pre-cached local .tar shards (e.g. /data/danbooru_cache_80 built by Stage 1)")
    p.add_argument("--danbooru_start_shard", type=int, default=0)
    p.add_argument("--danbooru_num_shards", type=int, default=0)
    p.add_argument("--danbooru_meta_parquet", type=str, default="")
    p.add_argument("--danbooru_index_dir", type=str, default="/tmp/danbooru2026_anima_index")
    p.add_argument("--danbooru_ratings", type=str, default="")
    p.add_argument("--danbooru_min_score", type=int, default=-999999)
    p.add_argument("--danbooru_min_year", type=int, default=0)
    p.add_argument("--min_side", type=int, default=224)
    p.add_argument("--max_ar", type=float, default=3.0)
    p.add_argument("--tag_dropout", type=float, default=0.10)
    p.add_argument("--cond_drop_prob", type=float, default=0.10, help="Prompt dropout probability for CFG token sampling")
    p.add_argument("--max_txt_len", type=int, default=128)
    p.add_argument("--decode_workers", type=int, default=0, help="CPU WebP decode threads (0 = auto min(24, max(8, cpu_count)))")
    p.add_argument("--keep_tar_cache", action="store_true", default=False)

    # Optimization & Runtime
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--start_epoch", type=int, default=1)
    p.add_argument("--start_step", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=50000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--vis_lr_mult", type=float, default=3.0, help="Higher LR multiplier for newly added visual embed/head")
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--min_lr_ratio", type=float, default=0.05)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--grad_ckpt", action="store_true", default=True)
    p.add_argument("--no_grad_ckpt", dest="grad_ckpt", action="store_false")

    # Resume, Validation, Saving & Logging
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--val_num_images", type=int, default=8)
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--val_every_minutes", type=float, default=30.0)
    p.add_argument("--val_temp", type=float, default=0.85)
    p.add_argument("--val_top_p", type=float, default=0.95)
    p.add_argument("--val_cfg", type=float, default=2.0)
    p.add_argument("--save_every_steps", type=int, default=5000)
    p.add_argument("--save_every_minutes", type=float, default=30.0)
    p.add_argument("--keep_last_n", type=int, default=3)
    p.add_argument("--save_dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--out_dir", type=str, default="./outputs/qwen_lfq")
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

    # 1. Load frozen Stage-1 CroCo-LFQ tokenizer
    print(f"[stage2] Loading frozen Stage-1 CroCo-LFQ from {args.croco_lfq_ckpt}...", flush=True)
    croco_lfq = load_croco_lfq(
        args.croco_lfq_ckpt,
        device=device,
        dtype=amp_dtype,
        config_path=args.croco_lfq_config or None,
        eval_frozen=True,
    )
    print(
        f"[stage2] CroCo-LFQ ready: img_size={croco_lfq.img_size} | "
        f"{croco_lfq.num_tokens} tokens x 2^{croco_lfq.num_bits} ({croco_lfq.codebook_size:,} codes)",
        flush=True,
    )

    # 2. Load Tokenizer & Qwen3-0.6B wrapped as Qwen3LFQGenerator
    tok_kwargs = {"subfolder": args.tokenizer_subfolder} if args.tokenizer_subfolder else {}
    tokenizer = AutoTokenizer.from_pretrained(args.qwen_repo, **tok_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    q_kwargs = {"torch_dtype": torch.float32}
    if args.qwen_subfolder:
        q_kwargs["subfolder"] = args.qwen_subfolder
    raw_qwen = Qwen3Model.from_pretrained(args.qwen_repo, **q_kwargs)
    if args.grad_ckpt and hasattr(raw_qwen, "gradient_checkpointing_enable"):
        raw_qwen.gradient_checkpointing_enable()

    model = Qwen3LFQGenerator(
        qwen=raw_qwen,
        num_tokens=croco_lfq.num_tokens,
        num_bits=croco_lfq.num_bits,
        bit_aux_weight=args.bit_aux_weight,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    if args.resume:
        raw_sd = load_file(args.resume, device="cpu")
        clean_sd = {k.replace("._orig_mod.", "."): v for k, v in raw_sd.items()}
        strict = args.lora_rank == 0
        missing, unexpected = model.load_state_dict(clean_sd, strict=strict)
        if not strict:
            bad = [k for k in missing if (not k.startswith("qwen.")) or ("lora_" in k)]
            assert not bad and not unexpected, f"Resume mismatch: missing={bad}, unexpected={unexpected}"
        print(f"[stage2] Resumed Qwen3LFQGenerator from {args.resume}", flush=True)

    model = model.to(device)
    tot_p = sum(p.numel() for p in model.parameters())
    trn_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'} ({vram_gb:.1f} GB) | "
        f"AMP={amp_dtype} | Qwen3LFQ total={tot_p / 1e6:.2f}M trainable={trn_p / 1e6:.2f}M "
        f"(lora_rank={args.lora_rank})",
        flush=True,
    )

    optimizer = build_qwen_optimizer(
        model,
        lr=args.lr,
        vis_lr_mult=args.vis_lr_mult,
        weight_decay=args.weight_decay,
        use_cuda=(device.type == "cuda"),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    # 3. Load Danbooru2026 mmap index & streaming loader
    danbooru_index = CompactDanbooruIndex.load_or_build(
        index_dir=Path(args.danbooru_index_dir),
        danbooru_repo=args.danbooru_repo,
        meta_parquet=args.danbooru_meta_parquet,
        rating_filter=args.danbooru_ratings,
        min_score=args.danbooru_min_score,
        min_year=args.danbooru_min_year,
        hf_token=hf_token,
    )
    if args.local_cache_dir and Path(args.local_cache_dir).is_dir():
        from train_croco_lfq import list_local_tar_shards
        shards = list_local_tar_shards(
            args.local_cache_dir, start_shard=args.danbooru_start_shard, num_shards=args.danbooru_num_shards
        )
        assert shards, f"No .tar shards found in --local_cache_dir {args.local_cache_dir}!"
        print(f"[qwen-data] Using {len(shards)} pre-cached local shards from {args.local_cache_dir}", flush=True)
    else:
        shards = list_danbooru_shards(
            args.danbooru_repo,
            start_shard=args.danbooru_start_shard,
            num_shards=args.danbooru_num_shards,
            hf_token=hf_token,
        )
    loader = DanbooruImageCaptionLoader(
        danbooru_repo=args.danbooru_repo,
        shard_paths=shards,
        index=danbooru_index,
        img_size=croco_lfq.img_size,
        tag_dropout=args.tag_dropout,
        min_side=args.min_side,
        max_ar=args.max_ar,
        hf_token=hf_token,
        decode_workers=args.decode_workers,
        keep_tar_cache=args.keep_tar_cache,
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
    meta_extra = {
        "qwen_repo": args.qwen_repo,
        "qwen_subfolder": args.qwen_subfolder,
        "tokenizer_subfolder": args.tokenizer_subfolder,
        "croco_lfq_ckpt": str(args.croco_lfq_ckpt),
    }

    def _save_ckpt(tag: str, epoch_idx: int, step_idx: int):
        nonlocal last_save_t
        save_qwen_lfq(model, out_dir / "qwen_lfq_latest.safetensors", meta_extra=meta_extra, save_dtype=None)
        save_qwen_lfq(model, out_dir / f"qwen_lfq_{tag}.safetensors", meta_extra=meta_extra, save_dtype=tagged_save_dtype)
        pruned = prune_old_checkpoints(out_dir, keep_last_n=args.keep_last_n, prefix="qwen_lfq_")
        st_tmp = out_dir / "train_state.json.tmp"
        st_tmp.write_text(
            json.dumps(
                {
                    "epoch": epoch_idx,
                    "step": step_idx,
                    "tag": tag,
                    "latest": "qwen_lfq_latest.safetensors",
                    "lora_rank": args.lora_rank,
                    "croco_lfq_ckpt": str(args.croco_lfq_ckpt),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(st_tmp, out_dir / "train_state.json")
        last_save_t = time.time()
        p_msg = f" | pruned {pruned}" if pruned else ""
        print(f"[ckpt] Saved qwen_lfq_{tag}.safetensors & qwen_lfq_latest.safetensors (step={step_idx}){p_msg}", flush=True)

    last_val_t = time.time()
    last_save_t = time.time()
    val_u8: torch.Tensor | None = None
    val_caps: list[str] | None = None
    val_mask: torch.Tensor | None = None

    global_step = int(args.start_step)
    micro_idx = 0
    zero_g = torch.zeros((), device=device, dtype=torch.float32)
    acc_loss = zero_g.clone()
    acc_ce = zero_g.clone()
    acc_bit = zero_g.clone()
    acc_top1 = zero_g.clone()
    acc_top5 = zero_g.clone()
    acc_cbit = zero_g.clone()
    acc_hbit = zero_g.clone()
    ema_ce = None
    t_window = time.time()
    imgs_window = 0
    wait_ms_ema = 0.0
    stop_all = False
    last_epoch = int(args.start_epoch)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(args.start_epoch, args.epochs + 1):
        if stop_all:
            break
        last_epoch = epoch
        batch_iter = loader.iter_epoch_batches(args.batch_size, epoch_seed=args.seed + epoch * 1009)
        pbar = tqdm(desc=f"Qwen3-LFQ Ep {epoch}/{args.epochs}", dynamic_ncols=True)
        it = iter(batch_iter)
        while True:
            t_w0 = time.perf_counter()
            try:
                u8_b, caps_b = next(it)
            except StopIteration:
                break
            wait_ms = (time.perf_counter() - t_w0) * 1000.0
            wait_ms_ema = 0.9 * wait_ms_ema + 0.1 * wait_ms

            if val_u8 is None:
                n_val = min(args.val_num_images, u8_b.size(0))
                val_u8 = u8_b[:n_val].clone()
                val_caps = list(caps_b[:n_val])
                gen_m = torch.Generator(device="cpu").manual_seed(args.seed + 777)
                n_patches = croco_lfq.patch_embed.num_patches
                n_mask = max(0, min(n_patches - 1, int(round(croco_lfq.mask_ratio * n_patches))))
                val_mask = torch.argsort(torch.rand(n_val, n_patches, generator=gen_m), dim=1) < n_mask

            # Encode ground-truth 32 x 2^12 LFQ codes with frozen Stage-1 CroCo-LFQ
            u8_gpu = u8_b.to(device, non_blocking=True)
            with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                target_codes = croco_lfq.encode_indices(u8_gpu, is_normalized=False)  # [B, 32]

            caps_drop = ["" if random.random() < args.cond_drop_prob else c for c in caps_b]
            tokenizer.padding_side = "left"
            toks = tokenizer(
                caps_drop,
                padding="longest",
                pad_to_multiple_of=8,
                truncation=True,
                max_length=args.max_txt_len,
                return_tensors="pt",
            )
            inp_ids = toks.input_ids.to(device, non_blocking=True)
            attn_mask = toks.attention_mask.to(device, non_blocking=True)

            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(inp_ids, attn_mask, target_codes, label_smoothing=args.label_smoothing)
                loss = out["loss"]

            scale_l = 1.0 / float(args.grad_accum)
            scaler.scale(loss * scale_l).backward()

            acc_loss = acc_loss + loss.detach().float() * scale_l
            acc_ce = acc_ce + out["ce_loss"].float() * scale_l
            acc_bit = acc_bit + out["bit_loss"].float() * scale_l
            acc_top1 = acc_top1 + out["top1_acc"].float() * scale_l
            acc_top5 = acc_top5 + out["top5_acc"].float() * scale_l
            acc_cbit = acc_cbit + out["code_bit_acc"].float() * scale_l
            acc_hbit = acc_hbit + out["head_bit_acc"].float() * scale_l
            imgs_window += u8_b.size(0)
            micro_idx += 1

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
                l_v = float(acc_loss.item())
                ce_v = float(acc_ce.item())
                bit_v = float(acc_bit.item())
                t1_v = float(acc_top1.item())
                t5_v = float(acc_top5.item())
                cb_v = float(acc_cbit.item())
                hb_v = float(acc_hbit.item())
                ema_ce = ce_v if ema_ce is None else (0.98 * ema_ce + 0.02 * ce_v)
                dt = max(time.time() - t_window, 1e-6)
                ips = imgs_window / dt
                t_window = time.time()
                imgs_window = 0

                pbar.set_postfix(
                    step=global_step,
                    ce=f"{ce_v:.3f}",
                    ema=f"{ema_ce:.3f}",
                    top1=f"{t1_v * 100:.1f}%",
                    bit=f"{cb_v * 100:.1f}%",
                    ips=f"{ips:.1f}",
                )
                if wb is not None:
                    wb.log(
                        {
                            "train/loss": l_v,
                            "train/ce_loss": ce_v,
                            "train/ema_ce_loss": ema_ce,
                            "train/bit_loss": bit_v,
                            "train/top1_acc": t1_v,
                            "train/top5_acc": t5_v,
                            "train/code_bit_acc": cb_v,
                            "train/head_bit_acc": hb_v,
                            "train/lr": cur_lr,
                            "train/img_per_sec": ips,
                            "train/data_wait_ms": wait_ms_ema,
                            "train/epoch": epoch,
                        },
                        step=global_step,
                    )

            acc_loss.zero_()
            acc_ce.zero_()
            acc_bit.zero_()
            acc_top1.zero_()
            acc_top5.zero_()
            acc_cbit.zero_()
            acc_hbit.zero_()

            now = time.time()
            due_val = (args.val_every > 0 and global_step % args.val_every == 0) or (
                args.val_every_minutes > 0 and (now - last_val_t) >= args.val_every_minutes * 60.0
            )
            if due_val and val_u8 is not None and val_caps is not None and val_mask is not None:
                jpg_p, v_metrics = run_qwen_lfq_validation(
                    model,
                    croco_lfq,
                    tokenizer,
                    val_u8,
                    val_caps,
                    val_mask,
                    out_dir,
                    global_step,
                    device,
                    amp_dtype,
                    max_txt_len=args.max_txt_len,
                    temperature=args.val_temp,
                    top_p=args.val_top_p,
                    cfg_scale=args.val_cfg,
                    norm_pix_loss=args.croco_norm_pix_loss,
                    seed=args.seed,
                )
                print(
                    f"[val] Step {global_step} | ce={v_metrics['val/ce_loss']:.3f} | "
                    f"top1={v_metrics['val/top1_acc'] * 100:.1f}% | gen_bit={v_metrics['val/gen_bit_match'] * 100:.1f}% "
                    f"-> {jpg_p.name}",
                    flush=True,
                )
                if wb is not None:
                    import wandb
                    v_metrics["val/qwen_lfq_grid"] = wandb.Image(str(jpg_p), caption=f"Step {global_step}")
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
    danbooru_index.close()
    if wb is not None:
        wb.finish()
    print(f"Stage 2 Qwen3-LFQ training complete! Final step={global_step}, outputs in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
