"""
HDM-REG Trainer: Representation Entanglement for Generation (REG, arXiv:2507.01467)
adapted to Native EQ-SDXL 4ch HDM-xut-340M (base + MMDiT4 + 3-layer Qwen3-0.6B)
with CroCo v2 ViT-Base CLS entanglement and `x`-prediction CLS denoising!

Supports TWO data modes seamlessly:
  1. **Zero-Disk Streaming Mode (default, no `--wds_dir`):**
     Streams all `nyanko-devs/danbooru2026` shards via HF Xet (async shard prefetch + immediate
     cleanup + sequential tar streaming + parallel PIL decode/crop) and encodes EQ-SDXL latents
     (HDM Shifted Square Crop) + CroCo v2 ViT-Base mean-pooled CLS on GPU on-the-fly!
     Automatically calibrates & saves `<out_dir>/cls_stats.json` on the first 1,024 images (~3s)
     so `--cls_norm stats` stays 100% stationary across training & auto-resumes.
  2. **Pre-cached WebDataset Mode (`--wds_dir /data/danbooru_reg_wds`):**
     Reads pre-cached `.tar` shards produced by `scripts/precache_danbooru_croco_wds.py`
     via multi-worker `webdataset` (with automatic sequential `tarfile` fallback).

Architecture & Objectives:
  - Synchronized linear interpolant (Logit-Normal `t = sigmoid(randn)`):
      * Image latent: `z_t = (1 - t) * z* + t * eps_z` -> velocity prediction `v_z = eps_z - z*`
      * CroCo CLS:    `cls_t = (1 - t) * cls* + t * eps_cls` -> CLEAN `x`-prediction `cls_0_hat ≈ cls*`
      * Total loss:   `fm_loss + cls_loss_weight * F.mse_loss(pred_cls, cls*)`
  - Joint Euler CFG inference (`t: 1 -> 0` from pure Gaussian `(z_1, cls_1) ~ N(0, I)`):
      * `z_{t-dt}   = z_t - dt * v_z`
      * `cls_{t-dt} = (1 - dt/t) * cls_t + (dt/t) * cls_0_hat` (exact ODE Euler step for `x`-pred)

Usage (Zero-Disk Streaming — recommended for full Danbooru2026):
    python3 -u scripts/train_hdm_reg.py \
        --danbooru_repo nyanko-devs/danbooru2026 \
        --danbooru_index_dir /tmp/danbooru2026_anima_index \
        --mmdit_layers 4 \
        --mmdit_separate_attn \
        --te_layers 10,19,28 \
        --batch_size 16 \
        --cls_loss_weight 0.05 \
        --out_dir /data/outputs/hdm_reg \
        --wandb_project hdm-reg \
        --wandb_run_name eqsdxl-base-mmdit4-te3-croco-reg-xpred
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
import torch.nn.functional as F
from diffusers import AutoencoderKL
from huggingface_hub.utils import get_token
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from tqdm import tqdm
from transformers import AutoTokenizer, Qwen3Model

import xut.env
xut.env.TORCH_COMPILE = False
from xut.modules.axial_rope import make_axial_pos_no_cache
from xut.train_helpers import (
    CROCO_V2_BASE_URLS,
    POST_ID_RE,
    VAL_NEG_PROMPT,
    CompactDanbooruIndex,
    CroCoV2Encoder,
    MultiLayerTextEncoder,
    atomic_save_safetensors,
    build_mup_optimizer,
    cast_state_dict_floating,
    clean_state_dict,
    cleanup_cached_tar,
    composite_rgb,
    decode_eq_sdxl,
    download_croco_v2_base,
    download_tar_xet,
    encode_eq_sdxl_u8,
    get_eq_sdxl_stats,
    list_anima_shards,
    list_danbooru_shards,
    list_local_tar_shards,
    load_hdm_eqsdxl,
    load_val_prompts,
    normalize_anima_caption,
    parse_te_layers,
    prune_old_checkpoints,
    shifted_square_crop_latent,
    shifted_square_crop_pil,
)

Image.MAX_IMAGE_PIXELS = 200_000_000

try:
    import webdataset as wds
except ImportError:
    wds = None

try:
    import wandb
except ImportError:
    wandb = None


# ---------------------------------------------------------------------------
# 1A. Zero-Disk Streaming Loaders (Danbooru2026 + Anima-gen + Dual-Stream Mixer)
# ---------------------------------------------------------------------------
def _decode_stream_sample(
    raw_bytes: bytes,
    caption: str,
    crop_size: int,
    min_side: int,
    tag_shuffle: bool,
    tag_dropout: float,
    required_tag: str | None = None,
):
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            if min(im.size) < min_side:
                return None
            rgb = composite_rgb(im)
        u8_crop, pos_map, log_ar = shifted_square_crop_pil(rgb, crop_size=crop_size, token_stride=16)
        cap = normalize_anima_caption(
            caption,
            tag_shuffle=tag_shuffle,
            tag_dropout=tag_dropout,
            required_tag=required_tag,
        )
        return u8_crop, pos_map, float(log_ar), cap
    except Exception:
        return None


def _collate_stream_batch(items: list, pin_memory: bool = False):
    crops, poss, ars, caps = zip(*items)
    u8_crop = torch.stack(crops, dim=0)
    pos = torch.stack(poss, dim=0)
    ar = torch.tensor(ars, dtype=torch.float32).unsqueeze(1)
    if pin_memory:
        u8_crop = u8_crop.pin_memory()
        pos = pos.pin_memory()
        ar = ar.pin_memory()
    return u8_crop, pos, ar, list(caps)


def _put_safe(q: queue.Queue, item, stop_evt: threading.Event) -> bool:
    while not stop_evt.is_set():
        try:
            q.put(item, timeout=0.25)
            return True
        except queue.Full:
            continue
    return False


def _put_sentinel(q: queue.Queue, sentinel, stop_evt: threading.Event):
    while True:
        try:
            q.put(sentinel, timeout=0.25)
            return
        except queue.Full:
            if stop_evt.is_set():
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass


def _drain_queue(q: queue.Queue):
    try:
        while True:
            q.get_nowait()
    except queue.Empty:
        pass


def _iter_reservoir_batches(
    sample_iter_fn,
    batch_size: int,
    shuffle_buf: int,
    pin_memory: bool,
    seed: int,
):
    """Wrap a `stream_samples(seed, stop_evt, infinite=False)` generator in a threaded reservoir batcher."""
    stop_evt = threading.Event()
    batch_q: queue.Queue = queue.Queue(maxsize=4)
    sentinel = object()
    eff_buf = max(batch_size * 2, int(shuffle_buf))

    def _producer():
        rng = random.Random(seed + 1337)
        reservoir: list = []
        cur_batch: list = []
        try:
            for sample in sample_iter_fn(seed, stop_evt, False):
                if stop_evt.is_set():
                    break
                if len(reservoir) < eff_buf:
                    reservoir.append(sample)
                    continue
                idx_r = rng.randrange(len(reservoir))
                out_sample = reservoir[idx_r]
                reservoir[idx_r] = sample
                cur_batch.append(out_sample)
                if len(cur_batch) >= batch_size:
                    coll = _collate_stream_batch(cur_batch, pin_memory=pin_memory)
                    cur_batch = []
                    if not _put_safe(batch_q, coll, stop_evt):
                        break
            if not stop_evt.is_set():
                rng.shuffle(reservoir)
                for s_rem in reservoir:
                    if stop_evt.is_set():
                        break
                    cur_batch.append(s_rem)
                    if len(cur_batch) >= batch_size:
                        coll = _collate_stream_batch(cur_batch, pin_memory=pin_memory)
                        cur_batch = []
                        if not _put_safe(batch_q, coll, stop_evt):
                            break
        except BaseException as exc:
            _put_safe(batch_q, exc, stop_evt)
        finally:
            _put_sentinel(batch_q, sentinel, stop_evt)

    th = threading.Thread(target=_producer, daemon=True)
    th.start()
    try:
        while True:
            batch = batch_q.get()
            if batch is sentinel:
                break
            if isinstance(batch, BaseException):
                raise batch
            yield batch
    finally:
        stop_evt.set()
        _drain_queue(batch_q)
        th.join(timeout=5.0)


class DanbooruRegStreamLoader:
    """
    Zero-disk sequential tar streaming loader for `nyanko-devs/danbooru2026` (or local tars):
      - Async background shard pre-download (`queue(1)`) + immediate cleanup after consumption.
      - Sequential `tarfile.open(..., "r|", bufsize=1MB)` + `ThreadPoolExecutor` PIL decode/crop.
      - Joins image post IDs with `CompactDanbooruIndex` (no `anima_generated` tag).
    """

    def __init__(
        self,
        source_shards: list[str],
        use_local: bool,
        danbooru_repo: str,
        hf_token: str | None,
        index: CompactDanbooruIndex,
        batch_size: int = 16,
        crop_size: int = 512,
        min_side: int = 256,
        decode_workers: int = 8,
        shuffle_buf: int = 256,
        tag_shuffle: bool = True,
        tag_dropout: float = 0.1,
        pin_memory: bool = True,
        keep_source_cache: bool = False,
        seed: int = 42,
    ):
        self.shards = list(source_shards)
        self.use_local = bool(use_local)
        self.danbooru_repo = danbooru_repo
        self.hf_token = hf_token
        self.index = index
        self.batch_size = int(batch_size)
        self.crop_size = int(crop_size)
        self.min_side = int(min_side)
        self.decode_workers = max(1, int(decode_workers))
        self.shuffle_buf = max(self.batch_size * 2, int(shuffle_buf))
        self.tag_shuffle = bool(tag_shuffle)
        self.tag_dropout = float(tag_dropout)
        self.pin_memory = bool(pin_memory)
        self.keep_source_cache = bool(keep_source_cache)
        self.seed = int(seed)

    def stream_samples(self, seed: int, stop_evt: threading.Event, infinite: bool = False):
        dl_stop = threading.Event()
        dl_q: queue.Queue = queue.Queue(maxsize=1)
        sentinel = object()

        def _is_stopped() -> bool:
            return stop_evt.is_set() or dl_stop.is_set()

        def _put_dl(item) -> bool:
            while not _is_stopped():
                try:
                    dl_q.put(item, timeout=0.25)
                    return True
                except queue.Full:
                    continue
            return False

        def _downloader():
            cycle = 0
            try:
                while not _is_stopped():
                    order = list(self.shards)
                    random.Random(seed + cycle * 104729).shuffle(order)
                    for shard_ref in order:
                        if _is_stopped():
                            break
                        if self.use_local:
                            if not _put_dl((shard_ref, False)):
                                break
                        else:
                            try:
                                local_p = download_tar_xet(self.danbooru_repo, shard_ref, self.hf_token)
                            except Exception as e:
                                print(f"[danbooru warn] Failed downloading {shard_ref}: {e}", flush=True)
                                continue
                            if not _put_dl((local_p, not self.keep_source_cache)):
                                if not self.keep_source_cache:
                                    cleanup_cached_tar(local_p)
                                break
                    cycle += 1
                    if not infinite:
                        break
            except BaseException as exc:
                _put_dl(exc)
            finally:
                while True:
                    try:
                        dl_q.put(sentinel, timeout=0.25)
                        break
                    except queue.Full:
                        if _is_stopped():
                            _drain_queue(dl_q)

        t_dl = threading.Thread(target=_downloader, daemon=True)
        t_dl.start()
        try:
            with ThreadPoolExecutor(max_workers=self.decode_workers) as pool:
                max_in_flight = max(self.batch_size * 4, self.decode_workers * 8)
                while not _is_stopped():
                    try:
                        item = dl_q.get(timeout=0.25)
                    except queue.Empty:
                        continue
                    if item is sentinel:
                        break
                    if isinstance(item, BaseException):
                        raise item
                    local_tar, should_cleanup = item
                    in_flight = []
                    try:
                        with tarfile.open(local_tar, "r|", bufsize=1024 * 1024) as tf:
                            for m in tf:
                                if _is_stopped():
                                    break
                                if not m.isfile():
                                    continue
                                if not m.name.lower().endswith((".webp", ".jpg", ".jpeg", ".png")):
                                    continue
                                pm = POST_ID_RE.search(Path(m.name).stem)
                                if not pm:
                                    continue
                                cap = self.index.get(int(pm.group(1)))
                                if not cap:
                                    continue
                                fobj = tf.extractfile(m)
                                if fobj is None:
                                    continue
                                raw = fobj.read()
                                in_flight.append(
                                    pool.submit(
                                        _decode_stream_sample,
                                        raw,
                                        cap,
                                        self.crop_size,
                                        self.min_side,
                                        self.tag_shuffle,
                                        self.tag_dropout,
                                        None,
                                    )
                                )
                                if len(in_flight) >= max_in_flight:
                                    for fut in in_flight:
                                        if _is_stopped():
                                            break
                                        res = fut.result()
                                        if res is not None:
                                            yield res
                                    in_flight.clear()
                        for fut in in_flight:
                            if _is_stopped():
                                break
                            res = fut.result()
                            if res is not None:
                                yield res
                        in_flight.clear()
                    except Exception as e:
                        print(f"[danbooru warn] Error streaming shard {local_tar}: {e}", flush=True)
                    finally:
                        if should_cleanup:
                            cleanup_cached_tar(local_tar)
        finally:
            dl_stop.set()
            _drain_queue(dl_q)
            t_dl.join(timeout=5.0)

    def __iter__(self):
        return _iter_reservoir_batches(
            self.stream_samples,
            batch_size=self.batch_size,
            shuffle_buf=self.shuffle_buf,
            pin_memory=self.pin_memory,
            seed=self.seed,
        )


class AnimaRegStreamLoader:
    """
    Zero-disk sequential tar streaming loader for paired img+txt shards (e.g. `Shio-Koube/Anima-gen`),
    injecting `required_tag` (default `anima_generated`) into every caption.
    """

    def __init__(
        self,
        source_shards: list[str],
        use_local: bool,
        hf_repo: str,
        hf_token: str | None,
        batch_size: int = 16,
        crop_size: int = 512,
        min_side: int = 256,
        decode_workers: int = 4,
        shuffle_buf: int = 256,
        tag_shuffle: bool = True,
        tag_dropout: float = 0.1,
        required_tag: str | None = "anima_generated",
        pin_memory: bool = True,
        keep_source_cache: bool = False,
        seed: int = 42,
    ):
        self.shards = list(source_shards)
        self.use_local = bool(use_local)
        self.hf_repo = hf_repo
        self.hf_token = hf_token
        self.batch_size = int(batch_size)
        self.crop_size = int(crop_size)
        self.min_side = int(min_side)
        self.decode_workers = max(1, int(decode_workers))
        self.shuffle_buf = max(self.batch_size * 2, int(shuffle_buf))
        self.tag_shuffle = bool(tag_shuffle)
        self.tag_dropout = float(tag_dropout)
        self.required_tag = required_tag.strip() if required_tag else None
        self.pin_memory = bool(pin_memory)
        self.keep_source_cache = bool(keep_source_cache)
        self.seed = int(seed)

    def stream_samples(self, seed: int, stop_evt: threading.Event, infinite: bool = False):
        dl_stop = threading.Event()
        dl_q: queue.Queue = queue.Queue(maxsize=1)
        sentinel = object()

        def _is_stopped() -> bool:
            return stop_evt.is_set() or dl_stop.is_set()

        def _put_dl(item) -> bool:
            while not _is_stopped():
                try:
                    dl_q.put(item, timeout=0.25)
                    return True
                except queue.Full:
                    continue
            return False

        def _downloader():
            cycle = 0
            try:
                while not _is_stopped():
                    order = list(self.shards)
                    random.Random(seed + cycle * 7919).shuffle(order)
                    for shard_ref in order:
                        if _is_stopped():
                            break
                        if self.use_local:
                            if not _put_dl((shard_ref, False)):
                                break
                        else:
                            try:
                                local_p = download_tar_xet(self.hf_repo, shard_ref, self.hf_token)
                            except Exception as e:
                                print(f"[anima warn] Failed downloading {shard_ref}: {e}", flush=True)
                                continue
                            if not _put_dl((local_p, not self.keep_source_cache)):
                                if not self.keep_source_cache:
                                    cleanup_cached_tar(local_p)
                                break
                    cycle += 1
                    if not infinite:
                        break
            except BaseException as exc:
                _put_dl(exc)
            finally:
                while True:
                    try:
                        dl_q.put(sentinel, timeout=0.25)
                        break
                    except queue.Full:
                        if _is_stopped():
                            _drain_queue(dl_q)

        t_dl = threading.Thread(target=_downloader, daemon=True)
        t_dl.start()
        try:
            with ThreadPoolExecutor(max_workers=self.decode_workers) as pool:
                max_in_flight = max(self.batch_size * 4, self.decode_workers * 8)
                while not _is_stopped():
                    try:
                        item = dl_q.get(timeout=0.25)
                    except queue.Empty:
                        continue
                    if item is sentinel:
                        break
                    if isinstance(item, BaseException):
                        raise item
                    local_tar, should_cleanup = item
                    pending: dict[str, dict[str, bytes]] = {}
                    in_flight = []
                    try:
                        with tarfile.open(local_tar, "r|", bufsize=1024 * 1024) as tf:
                            for m in tf:
                                if _is_stopped():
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
                                fobj = tf.extractfile(m)
                                if fobj is None:
                                    continue
                                entry = pending.setdefault(key, {})
                                entry[ext_l] = fobj.read()
                                img_ext = next((e for e in ("webp", "png", "jpg", "jpeg") if e in entry), None)
                                if img_ext and "txt" in entry:
                                    raw_img = entry[img_ext]
                                    raw_cap = entry["txt"].decode("utf-8", errors="replace").strip()
                                    pending.pop(key, None)
                                    in_flight.append(
                                        pool.submit(
                                            _decode_stream_sample,
                                            raw_img,
                                            raw_cap,
                                            self.crop_size,
                                            self.min_side,
                                            self.tag_shuffle,
                                            self.tag_dropout,
                                            self.required_tag,
                                        )
                                    )
                                    if len(in_flight) >= max_in_flight:
                                        for fut in in_flight:
                                            if _is_stopped():
                                                break
                                            res = fut.result()
                                            if res is not None:
                                                yield res
                                        in_flight.clear()
                        for fut in in_flight:
                            if _is_stopped():
                                break
                            res = fut.result()
                            if res is not None:
                                yield res
                        in_flight.clear()
                    except Exception as e:
                        print(f"[anima warn] Error streaming shard {local_tar}: {e}", flush=True)
                    finally:
                        if should_cleanup:
                            cleanup_cached_tar(local_tar)
        finally:
            dl_stop.set()
            _drain_queue(dl_q)
            t_dl.join(timeout=5.0)

    def __iter__(self):
        return _iter_reservoir_batches(
            self.stream_samples,
            batch_size=self.batch_size,
            shuffle_buf=self.shuffle_buf,
            pin_memory=self.pin_memory,
            seed=self.seed,
        )


class DualRegStreamLoader:
    """
    Concurrent dual-stream mixer combining `AnimaRegStreamLoader` (`+anima_generated`) and
    `DanbooruRegStreamLoader` (real Danbooru2026) per-sample inside every batch at `danbooru_ratio`.
    """

    def __init__(
        self,
        anima_loader: AnimaRegStreamLoader,
        danbooru_loader: DanbooruRegStreamLoader,
        danbooru_ratio: float = 0.9,
        batch_size: int = 16,
        pin_memory: bool = True,
        seed: int = 42,
    ):
        self.anima_loader = anima_loader
        self.danbooru_loader = danbooru_loader
        self.danbooru_ratio = max(0.0, min(1.0, float(danbooru_ratio)))
        self.batch_size = int(batch_size)
        self.pin_memory = bool(pin_memory)
        self.seed = int(seed)

    def __iter__(self):
        stop_evt = threading.Event()
        anima_q: queue.Queue = queue.Queue(maxsize=max(64, self.batch_size * 4))
        dan_q: queue.Queue = queue.Queue(maxsize=max(64, self.batch_size * 4))
        out_q: queue.Queue = queue.Queue(maxsize=4)
        sentinel = object()

        def _run_src(loader, q_dst: queue.Queue, seed: int, infinite: bool):
            try:
                for sample in loader.stream_samples(seed, stop_evt, infinite=infinite):
                    if not _put_safe(q_dst, sample, stop_evt):
                        break
            except BaseException as exc:
                _put_safe(q_dst, exc, stop_evt)
            finally:
                _put_sentinel(q_dst, sentinel, stop_evt)

        def _get_safe(q: queue.Queue):
            while not stop_evt.is_set():
                try:
                    return q.get(timeout=0.25)
                except queue.Empty:
                    continue
            return sentinel

        def _mixer():
            rng = random.Random(self.seed + 31337)
            cur_batch: list = []
            try:
                while not stop_evt.is_set():
                    pick_dan = rng.random() < self.danbooru_ratio
                    src_q = dan_q if pick_dan else anima_q
                    item = _get_safe(src_q)
                    if item is sentinel:
                        if not pick_dan or stop_evt.is_set():
                            break
                        item = _get_safe(anima_q)
                        if item is sentinel:
                            break
                    if isinstance(item, BaseException):
                        raise item
                    cur_batch.append(item)
                    if len(cur_batch) >= self.batch_size:
                        coll = _collate_stream_batch(cur_batch, pin_memory=self.pin_memory)
                        cur_batch = []
                        if not _put_safe(out_q, coll, stop_evt):
                            break
            except BaseException as exc:
                _put_safe(out_q, exc, stop_evt)
            finally:
                stop_evt.set()
                _put_sentinel(out_q, sentinel, stop_evt)

        t_a = threading.Thread(target=_run_src, args=(self.anima_loader, anima_q, self.seed, False), daemon=True)
        t_d = threading.Thread(target=_run_src, args=(self.danbooru_loader, dan_q, self.seed + 997, True), daemon=True)
        t_m = threading.Thread(target=_mixer, daemon=True)
        t_a.start()
        t_d.start()
        t_m.start()
        try:
            while True:
                batch = out_q.get()
                if batch is sentinel:
                    break
                if isinstance(batch, BaseException):
                    raise batch
                yield batch
        finally:
            stop_evt.set()
            for q_d in (out_q, anima_q, dan_q):
                _drain_queue(q_d)
            t_m.join(timeout=5.0)
            t_a.join(timeout=5.0)
            t_d.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 1B. Pre-cached WebDataset Pipeline (with Seamless Sequential Tar Fallback)
# ---------------------------------------------------------------------------
class _WdsRegDecoder:
    """Pickle-safe decoder: WebDataset sample dict -> (z_crop, pos_map, log_ar, croco_cls, caption)."""

    def __init__(
        self,
        crop_lat_size: int = 64,
        patch_size: int = 2,
        tag_shuffle: bool = True,
        tag_dropout: float = 0.1,
    ):
        self.crop_lat_size = int(crop_lat_size)
        self.patch_size = int(patch_size)
        self.tag_shuffle = bool(tag_shuffle)
        self.tag_dropout = float(tag_dropout)

    def __call__(self, sample: dict):
        try:
            raw_z = sample.get("latent.npy")
            raw_cls = sample.get("croco_cls.npy")
            raw_txt = sample.get("txt")
            if raw_z is None or raw_cls is None or raw_txt is None:
                return None

            z_np = np.load(io.BytesIO(raw_z), allow_pickle=False)
            cls_np = np.load(io.BytesIO(raw_cls), allow_pickle=False)
            z = torch.from_numpy(np.array(z_np, copy=True))
            cls_vec = torch.from_numpy(np.array(cls_np, dtype=np.float32, copy=True))
            if z.ndim != 3 or cls_vec.ndim != 1:
                return None

            cap_raw = raw_txt.decode("utf-8", errors="ignore") if isinstance(raw_txt, (bytes, bytearray)) else str(raw_txt)
            cap = normalize_anima_caption(
                cap_raw,
                tag_shuffle=self.tag_shuffle,
                tag_dropout=self.tag_dropout,
            )
            z_crop, pos_map, log_ar = shifted_square_crop_latent(
                z, crop_lat_size=self.crop_lat_size, patch_size=self.patch_size
            )
            return z_crop.to(dtype=torch.float16), pos_map, float(log_ar), cls_vec, cap
        except Exception:
            return None


def _is_not_none(x) -> bool:
    return x is not None


def _collate_reg_batch(batch: list):
    zs, poss, ars, clss, caps = zip(*batch)
    return (
        torch.stack(zs, dim=0),
        torch.stack(poss, dim=0),
        torch.tensor(ars, dtype=torch.float32).unsqueeze(1),
        torch.stack(clss, dim=0),
        list(caps),
    )


class _SequentialTarRegDataset(IterableDataset):
    """Pure-Python sequential tarfile fallback used when `webdataset` is not installed."""

    def __init__(self, shard_paths: list[str], decoder: _WdsRegDecoder, shuffle_buf: int = 512, seed: int = 42):
        super().__init__()
        self.shard_paths = list(shard_paths)
        self.decoder = decoder
        self.shuffle_buf = max(1, int(shuffle_buf))
        self.seed = int(seed)

    def _iter_tar_samples(self, tar_path: str):
        cur_key: str | None = None
        cur_sample: dict[str, bytes] = {}
        with tarfile.open(tar_path, "r|", bufsize=1024 * 1024) as tf:
            for m in tf:
                if not m.isfile():
                    continue
                name = m.name.lstrip("./")
                dot = name.find(".")
                if dot <= 0:
                    continue
                key, ext = name[:dot], name[dot + 1 :]
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                data = fobj.read()
                if cur_key is not None and key != cur_key:
                    yield cur_sample
                    cur_sample = {}
                cur_key = key
                cur_sample[ext] = data
            if cur_sample:
                yield cur_sample

    def __iter__(self):
        wi = get_worker_info()
        if wi is None:
            my_shards = list(self.shard_paths)
            rng = random.Random(self.seed)
        else:
            my_shards = self.shard_paths[wi.id :: wi.num_workers]
            rng = random.Random(self.seed + wi.id * 10007)

        buf: list = []
        for sp in my_shards:
            try:
                for raw_sample in self._iter_tar_samples(sp):
                    dec = self.decoder(raw_sample)
                    if dec is None:
                        continue
                    if self.shuffle_buf <= 1:
                        yield dec
                    elif len(buf) < self.shuffle_buf:
                        buf.append(dec)
                    else:
                        idx = rng.randrange(len(buf))
                        yield buf[idx]
                        buf[idx] = dec
            except Exception as e:
                print(f"[warn] Error reading shard {sp}: {e}", flush=True)
        rng.shuffle(buf)
        yield from buf


def build_reg_dataloader(
    shard_paths: list[str],
    batch_size: int,
    crop_size: int = 512,
    num_workers: int = 4,
    shuffle_buf: int = 1024,
    tag_shuffle: bool = True,
    tag_dropout: float = 0.1,
    pin_memory: bool = True,
    seed: int = 42,
    force_tar_fallback: bool = False,
):
    epoch_shards = list(shard_paths)
    random.Random(seed).shuffle(epoch_shards)
    eff_workers = max(0, min(int(num_workers), len(epoch_shards)))
    decoder = _WdsRegDecoder(
        crop_lat_size=crop_size // 8,
        patch_size=2,
        tag_shuffle=tag_shuffle,
        tag_dropout=tag_dropout,
    )

    if wds is not None and not force_tar_fallback:
        pipeline = wds.DataPipeline(
            wds.SimpleShardList(epoch_shards),
            wds.split_by_worker,
            wds.tarfile_to_samples(handler=wds.warn_and_continue),
            wds.shuffle(shuffle_buf),
            wds.map(decoder),
            wds.select(_is_not_none),
            wds.batched(batch_size, collation_fn=_collate_reg_batch, partial=False),
        )
        return wds.WebLoader(
            pipeline,
            batch_size=None,
            num_workers=eff_workers,
            pin_memory=pin_memory,
            prefetch_factor=4 if eff_workers > 0 else None,
        )

    ds = _SequentialTarRegDataset(epoch_shards, decoder=decoder, shuffle_buf=shuffle_buf, seed=seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=eff_workers,
        drop_last=True,
        pin_memory=pin_memory,
        collate_fn=_collate_reg_batch,
        prefetch_factor=4 if eff_workers > 0 else None,
    )


# ---------------------------------------------------------------------------
# 2. CLS Target Normalization, Streaming Calibration & Joint x-pred Sampler
# ---------------------------------------------------------------------------
def load_cls_stats(
    stats_json: Path,
    cls_norm: str,
    expected_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None, dict]:
    if cls_norm != "stats":
        return None, None, {}
    if not stats_json.is_file():
        raise FileNotFoundError(
            f"--cls_norm stats requires {stats_json}. Pass --stats_json <path> or use --cls_norm layernorm."
        )
    data = json.loads(stats_json.read_text(encoding="utf-8"))
    mean = torch.tensor(data["cls_mean"], dtype=torch.float32, device=device).view(1, -1)
    std = torch.tensor(data["cls_std"], dtype=torch.float32, device=device).view(1, -1).clamp(min=1e-5)
    assert mean.size(1) == expected_dim and std.size(1) == expected_dim, (
        f"Stats dim mismatch: {mean.size(1)} vs expected {expected_dim}"
    )
    return mean, std, data


@torch.no_grad()
def calibrate_stream_cls_stats(
    stream_loader,
    croco: CroCoV2Encoder,
    target_samples: int,
    save_path: Path,
    device: torch.device,
    croco_model_name: str = "",
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """
    Quickly calibrate per-channel CroCo v2 CLS `mean` & `std` on the first `target_samples`
    real streamed images (~3-4s on GPU) and atomically persist `<out_dir>/cls_stats.json`
    so resumed runs reuse the exact same stationary normalization!
    """
    t0 = time.time()
    vecs: list[np.ndarray] = []
    seen = 0
    for batch in stream_loader:
        u8_crop_cpu, _, _, _ = batch
        u8_crop = u8_crop_cpu.to(device, non_blocking=(device.type == "cuda"))
        cls_f32 = croco.encode_cls(u8_crop).cpu().numpy()
        vecs.append(cls_f32)
        seen += int(cls_f32.shape[0])
        if seen >= target_samples:
            break

    assert vecs, "Calibration stream yielded 0 images!"
    arr = np.concatenate(vecs, axis=0)[:target_samples].astype(np.float64)
    mean_np = arr.mean(axis=0)
    std_np = np.maximum(arr.std(axis=0, ddof=1 if arr.shape[0] > 1 else 0), 1e-5)

    meta = {
        "num_samples": int(arr.shape[0]),
        "cls_dim": int(arr.shape[1]),
        "croco_model": croco_model_name,
        "croco_input": "shifted_square_crop",
        "calibrated_from": "streaming",
        "cls_mean": [float(v) for v in mean_np.tolist()],
        "cls_std": [float(v) for v in std_np.tolist()],
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = save_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp, save_path)

    print(
        f"[reg] Calibrated CroCo CLS stats on {arr.shape[0]} streamed images in {time.time() - t0:.1f}s "
        f"(mean_std={float(std_np.mean()):.4f}) -> {save_path}",
        flush=True,
    )
    mean_t = torch.tensor(mean_np, dtype=torch.float32, device=device).view(1, -1)
    std_t = torch.tensor(std_np, dtype=torch.float32, device=device).view(1, -1)
    return mean_t, std_t, meta


def normalize_cls_target(
    raw_cls: torch.Tensor,
    cls_norm: str,
    cls_mean: torch.Tensor | None,
    cls_std: torch.Tensor | None,
) -> torch.Tensor:
    x = raw_cls.float()
    if cls_norm == "stats":
        assert cls_mean is not None and cls_std is not None
        return (x - cls_mean) / cls_std
    if cls_norm == "layernorm":
        return F.layer_norm(x, (x.size(-1),), eps=1e-5)
    return x


def _apply_time_shift(t_lin: torch.Tensor, shift: float) -> torch.Tensor:
    if shift == 1.0:
        return t_lin
    return (shift * t_lin) / (1.0 + (shift - 1.0) * t_lin)


@torch.no_grad()
def sample_reg_euler_cfg(
    model,
    cond_ctx: torch.Tensor,
    uncond_ctx: torch.Tensor,
    height: int,
    width: int,
    reg_cls_dim: int,
    steps: int = 24,
    cfg_scale: float = 5.0,
    cls_cfg_scale: float | None = None,
    time_shift: float = 1.0,
    seed: int = 42,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Joint REG Euler CFG sampler from pure Gaussian `(z_1, cls_1) ~ N(0, I)` to `t = 0`:
      - Image latent uses velocity CFG:       `z_{t-dt}   = z_t - dt * v_z`
      - CroCo CLS uses exact x-pred ODE step: `cls_{t-dt} = (1 - dt/t) * cls_t + (dt/t) * cls_0_hat`
        (smooth at t=1, lands exactly on `cls_0_hat` at final step t=dt with zero 1/t blowup!).
    """
    device = cond_ctx.device
    b = cond_ctx.size(0)
    lat_h, lat_w = height // 8, width // 8
    tok_h, tok_w = lat_h // 2, lat_w // 2
    eff_cls_cfg = float(cfg_scale if cls_cfg_scale is None else cls_cfg_scale)

    gen = torch.Generator(device=device).manual_seed(int(seed))
    z = torch.randn((b, 4, lat_h, lat_w), generator=gen, device=device, dtype=torch.float32)
    cls_t = torch.randn((b, reg_cls_dim), generator=gen, device=device, dtype=torch.float32)

    pos_map = make_axial_pos_no_cache(tok_h, tok_w, device=device, dtype=torch.float32).unsqueeze(0).expand(b, -1, -1)
    ar_val = math.log(float(width) / float(height))
    addon_info = torch.full((b, 1), ar_val, device=device, dtype=torch.float32)

    ts = _apply_time_shift(torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32), float(time_shift))
    use_amp = device.type == "cuda" and amp_dtype != torch.float32

    for k in range(steps):
        t_cur = float(ts[k].item())
        t_next = float(ts[k + 1].item())
        dt = t_cur - t_next
        t_b = torch.full((b,), t_cur, device=device, dtype=torch.float32)

        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            v_u, cls_u = model(
                z, t_b, ctx=uncond_ctx, pos_map=pos_map, addon_info=addon_info,
                tread_rate=0.0, reg_cls=cls_t,
            )
            v_c, cls_c = model(
                z, t_b, ctx=cond_ctx, pos_map=pos_map, addon_info=addon_info,
                tread_rate=0.0, reg_cls=cls_t,
            )

        v_z = v_u.float() + float(cfg_scale) * (v_c.float() - v_u.float())
        cls_0_hat = cls_u.float() + eff_cls_cfg * (cls_c.float() - cls_u.float())

        z = z - dt * v_z
        alpha = min(1.0, dt / max(t_cur, 1e-6))
        cls_t = (1.0 - alpha) * cls_t + alpha * cls_0_hat

    return z, cls_t


# ---------------------------------------------------------------------------
# 3. Validation Grid Generation
# ---------------------------------------------------------------------------
def _make_grid(imgs: list[Image.Image], labels: list[str] | None = None, cols: int = 4) -> Image.Image:
    if not imgs:
        return Image.new("RGB", (64, 64), (0, 0, 0))
    n = len(imgs)
    cols = min(cols, n)
    rows = (n + cols - 1) // cols
    cell_w = max(im.width for im in imgs)
    cell_h = max(im.height for im in imgs)
    pad_top = 20 if labels else 0
    canvas = Image.new("RGB", (cols * cell_w, rows * (cell_h + pad_top)), (18, 18, 22))
    draw = ImageDraw.Draw(canvas) if labels else None
    for idx, im in enumerate(imgs):
        r, c = divmod(idx, cols)
        x0 = c * cell_w + (cell_w - im.width) // 2
        y0 = r * (cell_h + pad_top) + pad_top + (cell_h - im.height) // 2
        canvas.paste(im, (x0, y0))
        if labels and draw is not None and idx < len(labels):
            draw.text((c * cell_w + 6, r * (cell_h + pad_top) + 3), labels[idx][:52], fill=(235, 235, 240))
    return canvas


@torch.no_grad()
def _encode_prompts(
    te: MultiLayerTextEncoder,
    tokenizer,
    prompts: list[str],
    max_len: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    # Dynamic longest padding (multiple of 8) + exact zeroing of padding slots and dropped empty prompts:
    # avoids dumping 150-240 unmasked <|endoftext|> tokens into XUDiT while staying 100% FlashAttention-2 safe.
    non_empty = [bool(p and p.strip()) for p in prompts]
    fallback = tokenizer.pad_token or " "
    safe_prompts = [p if ne else fallback for p, ne in zip(prompts, non_empty)]
    toks = tokenizer(
        safe_prompts,
        padding="longest",
        pad_to_multiple_of=8,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    ids = toks.input_ids.to(device, non_blocking=(device.type == "cuda"))
    mask = toks.attention_mask.to(device, non_blocking=(device.type == "cuda"))
    # Ensure every row has >= 1 unmasked token inside Qwen3 causal SDPA (prevents all-masked NaN)
    qwen_mask = mask.clone()
    empty_rows = qwen_mask.sum(dim=1) == 0
    if empty_rows.any():
        qwen_mask[empty_rows, 0] = 1
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda" and amp_dtype != torch.float32)):
        ctx = te(ids, qwen_mask)
    zero_mask = mask.clone()
    for i, ne in enumerate(non_empty):
        if not ne:
            zero_mask[i].zero_()
    return ctx * zero_mask.unsqueeze(-1).to(dtype=ctx.dtype)


@torch.no_grad()
def run_reg_validation(
    model,
    te: MultiLayerTextEncoder,
    tokenizer,
    vae: AutoencoderKL,
    prompts: list[str],
    out_dir: Path,
    global_step: int,
    args,
    device: torch.device,
    amp_dtype: torch.dtype,
    wb_run=None,
    offload_vae: bool = True,
) -> dict[str, float]:
    model.eval()
    t0 = time.time()

    if offload_vae:
        vae.to(device)
    vae_mean, vae_std = get_eq_sdxl_stats(vae, device, amp_dtype)

    n_p = len(prompts)
    cond_all = _encode_prompts(te, tokenizer, prompts, args.max_ctx_len, device, amp_dtype)
    uncond_1 = _encode_prompts(te, tokenizer, [VAL_NEG_PROMPT], args.max_ctx_len, device, amp_dtype)

    val_bs = max(1, min(args.val_batch_size, n_p))
    sq_imgs: list[Image.Image] = []
    cls_outs: list[torch.Tensor] = []

    for s in range(0, n_p, val_bs):
        e = min(n_p, s + val_bs)
        c_sub = cond_all[s:e]
        u_sub = uncond_1.expand(e - s, -1, -1)
        z_0, cls_0 = sample_reg_euler_cfg(
            model=model,
            cond_ctx=c_sub,
            uncond_ctx=u_sub,
            height=args.crop_size,
            width=args.crop_size,
            reg_cls_dim=args.cls_dim,
            steps=args.val_steps,
            cfg_scale=args.val_cfg,
            cls_cfg_scale=args.val_cls_cfg,
            time_shift=args.val_time_shift,
            seed=args.seed + s,
            amp_dtype=amp_dtype,
        )
        sq_imgs.extend(decode_eq_sdxl(vae, z_0, vae_mean, vae_std))
        cls_outs.append(cls_0.cpu())

    grid_sq = _make_grid(sq_imgs, cols=4)
    sq_path = out_dir / f"val_step_{global_step:06d}_grid.jpg"
    grid_sq.save(sq_path, quality=92)

    ar_specs = [(512, 768), (768, 512), (512, 512), (672, 512)]
    ar_imgs: list[Image.Image] = []
    ar_labels: list[str] = []
    for i, (aw, ah) in enumerate(ar_specs):
        p_idx = i % n_p
        z_ar, cls_ar = sample_reg_euler_cfg(
            model=model,
            cond_ctx=cond_all[p_idx : p_idx + 1],
            uncond_ctx=uncond_1,
            height=ah,
            width=aw,
            reg_cls_dim=args.cls_dim,
            steps=args.val_steps,
            cfg_scale=args.val_cfg,
            cls_cfg_scale=args.val_cls_cfg,
            time_shift=args.val_time_shift,
            seed=args.seed + 1000 + i,
            amp_dtype=amp_dtype,
        )
        ar_imgs.extend(decode_eq_sdxl(vae, z_ar, vae_mean, vae_std))
        ar_labels.append(f"{aw}x{ah}")
        cls_outs.append(cls_ar.cpu())

    grid_ar = _make_grid(ar_imgs, labels=ar_labels, cols=4)
    ar_path = out_dir / f"val_step_{global_step:06d}_ar_grid.jpg"
    grid_ar.save(ar_path, quality=92)

    if offload_vae and device.type == "cuda":
        vae.to("cpu")
        torch.cuda.empty_cache()

    all_cls = torch.cat(cls_outs, dim=0)
    cls_norm_mean = float(all_cls.norm(dim=-1).mean().item())
    cls_std_mean = float(all_cls.std(dim=-1).mean().item())
    elapsed = time.time() - t0
    print(
        f"[val] step={global_step}: saved {sq_path.name} & {ar_path.name} in {elapsed:.1f}s "
        f"(gen_cls_std={cls_std_mean:.3f}, gen_cls_norm={cls_norm_mean:.2f})",
        flush=True,
    )

    metrics = {
        "val/gen_cls_norm": cls_norm_mean,
        "val/gen_cls_std": cls_std_mean,
        "val/seconds": elapsed,
    }
    if wb_run is not None and wandb is not None:
        wb_run.log(
            {
                **metrics,
                "val/grid_512": wandb.Image(str(sq_path), caption=f"Step {global_step} (512x512, REG x-pred)"),
                "val/grid_ar": wandb.Image(str(ar_path), caption=f"Step {global_step} (Multi-AR)"),
            },
            step=global_step,
        )
    model.train()
    return metrics


# ---------------------------------------------------------------------------
# 4. Checkpointing Helper
# ---------------------------------------------------------------------------
def save_reg_checkpoint(
    model,
    out_dir: Path,
    tag: str,
    epoch: int,
    global_step: int,
    save_dtype: torch.dtype | None,
    keep_last_n: int,
):
    sd_fp32 = clean_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
    latest_path = out_dir / "hdm_reg_latest.safetensors"
    atomic_save_safetensors(sd_fp32, latest_path)

    tagged_path = out_dir / f"hdm_reg_{tag}.safetensors"
    sd_tag = cast_state_dict_floating(sd_fp32, save_dtype)
    atomic_save_safetensors(sd_tag, tagged_path)

    state_tmp = out_dir / "train_state.json.tmp"
    state_tmp.write_text(
        json.dumps({"epoch": int(epoch), "step": int(global_step), "tag": str(tag)}, indent=2),
        encoding="utf-8",
    )
    os.replace(state_tmp, out_dir / "train_state.json")

    removed = prune_old_checkpoints(out_dir, keep_last_n, prefix="hdm_reg_")
    rm_str = f" (pruned {len(removed)})" if removed else ""
    print(f"[ckpt] Saved {latest_path.name} (FP32) + {tagged_path.name}{rm_str}", flush=True)


# ---------------------------------------------------------------------------
# 5. CLI & Main Training Loop
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="HDM-REG Trainer (Base HDM + MMDiT4 + 3-layer Qwen3 + CroCo v2 CLS x-prediction)")

    # Dataset mode: omit --wds_dir for zero-disk dual-stream (Anima-gen + Danbooru2026), OR pass --wds_dir for pre-cached shards
    p.add_argument("--wds_dir", type=str, default="", help="Optional pre-cached WDS shard dir (empty = zero-disk streaming)")
    p.add_argument("--stats_json", type=str, default="", help="Optional CLS stats JSON (default: <wds_dir>/dataset_stats.json or <out_dir>/cls_stats.json)")
    p.add_argument("--hf_repo", type=str, default="Shio-Koube/Anima-gen", help="Anima-gen paired img+txt HF dataset repo (set '' for 100%% Danbooru)")
    p.add_argument("--anima_local_dir", type=str, default="", help="Optional local dir of Anima-gen .tar shards")
    p.add_argument("--start_shard", type=int, default=120, help="Start shard ID for Anima-gen (or WDS shards when --wds_dir is set)")
    p.add_argument("--num_shards", type=int, default=80, help="Number of Anima-gen shards (0 = all)")
    p.add_argument("--anima_tag", type=str, default="anima_generated", help="Tag injected on Anima-gen samples (empty = disable)")

    p.add_argument("--danbooru_repo", type=str, default="nyanko-devs/danbooru2026")
    p.add_argument("--danbooru_local_dir", type=str, default="", help="Optional local dir of raw Danbooru .tar shards (streaming mode)")
    p.add_argument("--danbooru_start_shard", type=int, default=0)
    p.add_argument("--danbooru_num_shards", type=int, default=0, help="Number of Danbooru shards (0 = all 1000 shards)")
    p.add_argument("--danbooru_ratio", type=float, default=0.9, help="Fraction of real Danbooru2026 samples per batch (1.0=Danbooru only, 0.0=Anima only, 0.9=90%% Danbooru + 10%% Anima)")
    p.add_argument("--danbooru_meta_parquet", type=str, default="")
    p.add_argument("--danbooru_index_dir", type=str, default="/tmp/danbooru2026_anima_index")
    p.add_argument("--danbooru_rating", type=str, default="")
    p.add_argument("--danbooru_min_score", type=int, default=0, help="Minimum Danbooru score (0 = filter out negative-score posts only)")
    p.add_argument("--danbooru_min_year", type=int, default=0)
    p.add_argument("--min_side", type=int, default=256)
    p.add_argument("--keep_source_cache", action="store_true")

    p.add_argument("--num_workers", type=int, default=4, help="DataLoader workers (WDS mode)")
    p.add_argument("--decode_workers", type=int, default=8, help="Parallel PIL decode/crop threads (streaming mode)")
    p.add_argument("--shuffle_buf", type=int, default=256)
    p.add_argument("--no_tag_shuffle", action="store_true")
    p.add_argument("--tag_dropout", type=float, default=0.1)
    p.add_argument("--cond_drop_prob", type=float, default=0.1, help="CFG empty-prompt dropout probability")
    p.add_argument("--crop_size", type=int, default=512)

    # Models
    p.add_argument("--hdm_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime")
    p.add_argument("--te_repo", type=str, default="Qwen/Qwen3-0.6B-Base")
    p.add_argument("--vae_repo", type=str, default="KBlueLeaf/EQ-SDXL-VAE")
    p.add_argument("--vae_sample_mode", type=str, default="sample", choices=["sample", "mode"])
    p.add_argument("--croco_model", type=str, default="CroCo_V2_ViTBase_SmallDecoder.pth", choices=list(CROCO_V2_BASE_URLS.keys()))
    p.add_argument("--croco_ckpt", type=str, default="", help="Optional local CroCo v2 .pth path (streaming mode)")
    p.add_argument("--croco_cache_dir", type=str, default="/data/hf_cache/croco")

    p.add_argument("--init_ckpt_local", type=str, default="", help="Optional local safetensors init (overrides base HF download)")
    p.add_argument("--resume", type=str, default="", help="Resume checkpoint safetensors")
    p.add_argument("--start_epoch", type=int, default=1)
    p.add_argument("--start_step", type=int, default=0)
    p.add_argument("--mmdit_layers", type=int, default=4)
    p.add_argument("--mmdit_separate_attn", action="store_true", default=True)
    p.add_argument("--no_mmdit_separate_attn", dest="mmdit_separate_attn", action="store_false")
    p.add_argument("--tread_grid_size", type=int, default=4, help="Stratified TREAD grid size (4 = 4x4 stratified token drop)")
    p.add_argument("--tread_rate", type=float, default=0.5, help="TREAD dropout ratio during training")
    p.add_argument("--te_layers", type=str, default="10,19,28")
    p.add_argument("--max_ctx_len", type=int, default=256)

    # REG CLS x-prediction settings
    p.add_argument("--cls_dim", type=int, default=768)
    p.add_argument("--cls_norm", type=str, default="stats", choices=["stats", "layernorm", "none"])
    p.add_argument("--cls_calib_samples", type=int, default=1024, help="Streamed samples for 1-time CLS stats calibration")
    p.add_argument("--cls_loss_weight", type=float, default=0.05, help="Weight on CLS x-prediction MSE loss")
    p.add_argument("--cls_lr", type=float, default=1e-4, help="LR for reg_cls_* modules (0 = standard muP)")

    # Optional Looped-DiT + XSA
    p.add_argument("--loop", type=int, default=1, help="Looped-DiT middle_dec recurrence count (1 = disabled)")
    p.add_argument("--no_xsa", action="store_true")
    p.add_argument("--xsa_warmup_steps", type=int, default=1000)

    # Optimization & Performance
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--max_steps", type=int, default=0, help="Optional hard cap on optimizer steps (0 = unlimited)")
    p.add_argument("--lr", type=float, default=0.05, help="muP base LR (divided by fan_in -> ~4.9e-5 at dim=1024)")
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--no_cautious_wd", action="store_true")
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--grad_ckpt", type=str, default="none", choices=["none", "half", "full"])
    p.add_argument("--compile", action="store_true", help="Compile XUDiT blocks (and VAE/CroCo encoders in streaming mode)")
    p.add_argument("--activation_memory_budget", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)

    # Validation & Checkpointing
    p.add_argument("--out_dir", type=str, default="/data/outputs/hdm_reg")
    p.add_argument("--val_prompts_file", type=str, default="")
    p.add_argument("--val_num_prompts", type=int, default=12)
    p.add_argument("--val_batch_size", type=int, default=4)
    p.add_argument("--val_steps", type=int, default=24)
    p.add_argument("--val_cfg", type=float, default=5.0)
    p.add_argument("--val_cls_cfg", type=float, default=None, help="Optional separate CFG scale for CLS x-pred (default = val_cfg)")
    p.add_argument("--val_time_shift", type=float, default=1.0)
    p.add_argument("--val_every", type=int, default=0, help="Validate every N steps (0 = disable step-based val)")
    p.add_argument("--val_every_minutes", type=float, default=60.0)
    p.add_argument("--val_on_start", action="store_true")
    p.add_argument("--save_every", type=int, default=1, help="Save every N epochs")
    p.add_argument("--save_every_minutes", type=float, default=60.0)
    p.add_argument("--keep_last_n", type=int, default=3)
    p.add_argument("--save_dtype", type=str, default="bf16", choices=["fp32", "bf16", "fp16"])

    # Logging
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--wandb_project", type=str, default="")
    p.add_argument("--wandb_run_name", type=str, default="")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_streaming = not bool(args.wds_dir.strip())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    if device.type != "cuda":
        amp_dtype = torch.float32
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    save_dtype_map = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}
    save_dtype = save_dtype_map[args.save_dtype]
    grad_ckpt_val = {"none": False, "half": "half", "full": True}[args.grad_ckpt]
    hf_token = get_token()

    # 1. Setup data source (Zero-disk streaming: Danbooru2026 / Anima-gen / Dual-stream OR pre-cached WDS)
    danbooru_index: CompactDanbooruIndex | None = None
    croco: CroCoV2Encoder | None = None
    dan_use_local = False
    dan_shards: list[str] = []
    anima_use_local = False
    anima_shards: list[str] = []
    wds_shards: list[str] = []
    wds_dir: Path | None = None
    dan_ratio = max(0.0, min(1.0, float(args.danbooru_ratio)))
    if not args.hf_repo.strip() and not args.anima_local_dir.strip():
        dan_ratio = 1.0
    if not args.danbooru_repo.strip() and not args.danbooru_local_dir.strip():
        dan_ratio = 0.0
    need_danbooru = use_streaming and dan_ratio > 0.0
    need_anima = use_streaming and dan_ratio < 1.0

    if use_streaming:
        if need_danbooru:
            local_tars = list_local_tar_shards(
                args.danbooru_local_dir, args.danbooru_start_shard, args.danbooru_num_shards
            ) if args.danbooru_local_dir else []
            dan_use_local = len(local_tars) > 0
            dan_shards = local_tars if dan_use_local else list_danbooru_shards(
                args.danbooru_repo, args.danbooru_start_shard, args.danbooru_num_shards, hf_token
            )
            danbooru_index = CompactDanbooruIndex.load_or_build(
                Path(args.danbooru_index_dir),
                danbooru_repo=args.danbooru_repo,
                meta_parquet=args.danbooru_meta_parquet,
                rating_filter=args.danbooru_rating,
                min_score=args.danbooru_min_score,
                min_year=args.danbooru_min_year,
                hf_token=hf_token,
            )
        if need_anima:
            anima_use_local, anima_shards = list_anima_shards(
                args.hf_repo,
                local_dir=args.anima_local_dir,
                start_shard=args.start_shard,
                num_shards=args.num_shards,
                hf_token=hf_token,
            )

        if need_danbooru and need_anima:
            print(
                f"[data] Mode: DUAL-STREAM (danbooru_ratio={dan_ratio:.2f}) | "
                f"Danbooru={len(dan_shards)} shards (min_score={args.danbooru_min_score}) + "
                f"Anima={len(anima_shards)} shards (+{args.anima_tag or 'none'}) | cls_norm={args.cls_norm}",
                flush=True,
            )
        elif need_danbooru:
            print(
                f"[data] Mode: DANBOORU-ONLY STREAMING ({len(dan_shards)} shards, "
                f"min_score={args.danbooru_min_score}, decode_workers={args.decode_workers}, cls_norm={args.cls_norm})",
                flush=True,
            )
        else:
            print(
                f"[data] Mode: ANIMA-ONLY STREAMING ({len(anima_shards)} shards, "
                f"+{args.anima_tag or 'none'}, decode_workers={args.decode_workers}, cls_norm={args.cls_norm})",
                flush=True,
            )
    else:
        wds_dir = Path(args.wds_dir)
        wds_shards = list_local_tar_shards(wds_dir, args.start_shard, args.num_shards)
        assert wds_shards, f"No pre-cached .tar shards found in {wds_dir}!"
        print(
            f"[data] Mode: PRE-CACHED WDS ({len(wds_shards)} shards in {wds_dir}, "
            f"backend={'webdataset' if wds is not None else 'tarfile'}, cls_norm={args.cls_norm})",
            flush=True,
        )

    def _make_stream_loader(seed: int, shuffle_buf: int, tag_shuffle: bool, tag_dropout: float):
        dan_loader = None
        anima_loader = None
        if need_danbooru:
            assert danbooru_index is not None
            dan_loader = DanbooruRegStreamLoader(
                source_shards=dan_shards,
                use_local=dan_use_local,
                danbooru_repo=args.danbooru_repo,
                hf_token=hf_token,
                index=danbooru_index,
                batch_size=args.batch_size,
                crop_size=args.crop_size,
                min_side=args.min_side,
                decode_workers=args.decode_workers,
                shuffle_buf=shuffle_buf,
                tag_shuffle=tag_shuffle,
                tag_dropout=tag_dropout,
                pin_memory=(device.type == "cuda"),
                keep_source_cache=args.keep_source_cache,
                seed=seed,
            )
        if need_anima:
            anima_loader = AnimaRegStreamLoader(
                source_shards=anima_shards,
                use_local=anima_use_local,
                hf_repo=args.hf_repo,
                hf_token=hf_token,
                batch_size=args.batch_size,
                crop_size=args.crop_size,
                min_side=args.min_side,
                decode_workers=max(2, args.decode_workers // 2) if need_danbooru else args.decode_workers,
                shuffle_buf=shuffle_buf,
                tag_shuffle=tag_shuffle,
                tag_dropout=tag_dropout,
                required_tag=args.anima_tag,
                pin_memory=(device.type == "cuda"),
                keep_source_cache=args.keep_source_cache,
                seed=seed + 131,
            )
        if dan_loader is not None and anima_loader is not None:
            return DualRegStreamLoader(
                anima_loader=anima_loader,
                danbooru_loader=dan_loader,
                danbooru_ratio=dan_ratio,
                batch_size=args.batch_size,
                pin_memory=(device.type == "cuda"),
                seed=seed,
            )
        return dan_loader if dan_loader is not None else anima_loader

    # Validation prompts: explicit file > <wds_dir>/val_prompts.txt > built-in 12 real Danbooru2026 prompts
    prompts_file = args.val_prompts_file
    if not prompts_file and wds_dir is not None and (wds_dir / "val_prompts.txt").is_file():
        prompts_file = str(wds_dir / "val_prompts.txt")
    val_prompts = load_val_prompts(prompts_file, num_prompts=args.val_num_prompts)
    print(
        f"[val] Loaded {len(val_prompts)} real Danbooru2026 validation prompt(s) "
        f"({'from ' + prompts_file if prompts_file else 'built-in real Danbooru2026 prompts'})",
        flush=True,
    )

    # 2. Load frozen Qwen3-0.6B TE, EQ-SDXL-VAE, and (in streaming mode) CroCo v2 ViT-Base Encoder
    print(f"[te] Loading {args.te_repo} (layers={args.te_layers})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.te_repo, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    qwen = Qwen3Model.from_pretrained(args.te_repo, torch_dtype=amp_dtype, token=hf_token).to(device).eval()
    qwen.requires_grad_(False)
    te_layers = parse_te_layers(args.te_layers, int(qwen.config.num_hidden_layers))
    te = MultiLayerTextEncoder(qwen, te_layers).to(device).eval()
    te.requires_grad_(False)

    vae = AutoencoderKL.from_pretrained(args.vae_repo, torch_dtype=amp_dtype, token=hf_token).eval()
    vae.requires_grad_(False)
    vae_mean: torch.Tensor | None = None
    vae_std: torch.Tensor | None = None

    if use_streaming:
        vae = vae.to(device)
        vae_mean, vae_std = get_eq_sdxl_stats(vae, device, amp_dtype)
        croco_ckpt = Path(args.croco_ckpt) if args.croco_ckpt else download_croco_v2_base(args.croco_cache_dir, args.croco_model)
        print(f"[croco] Loading frozen CroCoV2Encoder from {croco_ckpt}...", flush=True)
        croco = CroCoV2Encoder(img_size=224, patch_size=16, embed_dim=args.cls_dim, depth=12, num_heads=12)
        croco.load_croco_checkpoint(croco_ckpt)
        croco = croco.to(device=device, dtype=amp_dtype).eval()
        croco.requires_grad_(False)
        if args.compile and device.type == "cuda":
            vae.encoder = torch.compile(vae.encoder, mode="default")
            for i in range(len(croco.enc_blocks)):
                croco.enc_blocks[i] = torch.compile(croco.enc_blocks[i], mode="default")
            print("[compile] Compiled VAE encoder + CroCoV2Encoder blocks for streaming.", flush=True)
    else:
        print(f"[vae] Staged {args.vae_repo} on CPU (moved to GPU only during validation).", flush=True)

    # 3. Load or calibrate CLS standardization stats
    if use_streaming:
        stats_path = Path(args.stats_json) if args.stats_json else (out_dir / "cls_stats.json")
        if args.cls_norm == "stats" and not stats_path.is_file():
            assert croco is not None
            calib_loader = _make_stream_loader(
                seed=args.seed + 77777,
                shuffle_buf=args.batch_size * 4,
                tag_shuffle=False,
                tag_dropout=0.0,
            )
            cls_mean, cls_std, stats_meta = calibrate_stream_cls_stats(
                calib_loader, croco, args.cls_calib_samples, stats_path, device, croco_model_name=args.croco_model
            )
        else:
            cls_mean, cls_std, stats_meta = load_cls_stats(stats_path, args.cls_norm, args.cls_dim, device)
    else:
        assert wds_dir is not None
        stats_path = Path(args.stats_json) if args.stats_json else (wds_dir / "dataset_stats.json")
        cls_mean, cls_std, stats_meta = load_cls_stats(stats_path, args.cls_norm, args.cls_dim, device)

    # 4. Load base HDM-xut-340M + MMDiT4 + 3-layer TE + REG CLS x-prediction modules
    model = load_hdm_eqsdxl(
        hdm_repo=args.hdm_repo,
        device=device,
        grad_ckpt=grad_ckpt_val,
        resume_path=args.resume,
        init_ckpt_local=args.init_ckpt_local,
        hf_token=hf_token,
        mmdit_layers=args.mmdit_layers,
        mmdit_separate_attn=args.mmdit_separate_attn,
        te_layers=te_layers,
        te_num_hidden_layers=int(qwen.config.num_hidden_layers),
        reg_cls_dim=args.cls_dim,
        tread_grid_size=args.tread_grid_size,
        tread_rate=args.tread_rate,
    )

    use_deep_sup = False
    if args.loop > 1:
        loop_info = model.enable_looping(num_loops=args.loop, use_xsa=(not args.no_xsa))
        use_deep_sup = True
        print(f"[loop] Enabled Looped-DiT: {loop_info}", flush=True)

    if args.compile and device.type == "cuda":
        print(f"[compile] Compiling XUDiT blocks (activation_memory_budget={args.activation_memory_budget})...", flush=True)
        model.compile_blocks(mode="default", dynamic=True, activation_memory_budget=args.activation_memory_budget)

    reg_cls_lr = args.cls_lr if args.cls_lr > 0.0 else None
    optimizer = build_mup_optimizer(
        model,
        base_lr=args.lr,
        weight_decay=args.weight_decay,
        use_cuda=(device.type == "cuda"),
        cautious_wd=(not args.no_cautious_wd),
        reg_cls_lr=reg_cls_lr,
    )
    base_group_lrs = [g["lr"] for g in optimizer.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    # 5. Optional W&B
    wb_run = None
    if args.wandb_project and wandb is not None:
        wb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or None,
            config={
                **vars(args),
                "mode": "dual_stream" if (need_danbooru and need_anima) else ("streaming" if use_streaming else "wds_precached"),
                "danbooru_ratio_effective": dan_ratio if use_streaming else None,
                "te_layers_parsed": te_layers,
                "num_danbooru_shards": len(dan_shards),
                "num_anima_shards": len(anima_shards),
                "num_wds_shards": len(wds_shards),
            },
        )

    global_step = int(args.start_step)
    if args.val_on_start:
        run_reg_validation(
            model, te, tokenizer, vae, val_prompts, out_dir, global_step, args, device, amp_dtype, wb_run,
            offload_vae=(not use_streaming),
        )

    # 6. Training Loop
    model.train()
    use_amp = device.type == "cuda" and amp_dtype != torch.float32
    last_val_t = time.time()
    last_save_t = time.time()
    ema_loss: float | None = None
    ema_fm: float | None = None
    ema_cls: float | None = None
    micro_step = 0
    optimizer.zero_grad(set_to_none=True)

    try:
        for epoch in range(args.start_epoch, args.epochs + 1):
            if use_streaming:
                assert croco is not None
                loader = _make_stream_loader(
                    seed=args.seed + epoch * 997,
                    shuffle_buf=args.shuffle_buf,
                    tag_shuffle=(not args.no_tag_shuffle),
                    tag_dropout=args.tag_dropout,
                )
            else:
                loader = build_reg_dataloader(
                    shard_paths=wds_shards,
                    batch_size=args.batch_size,
                    crop_size=args.crop_size,
                    num_workers=args.num_workers,
                    shuffle_buf=args.shuffle_buf,
                    tag_shuffle=(not args.no_tag_shuffle),
                    tag_dropout=args.tag_dropout,
                    pin_memory=(device.type == "cuda"),
                    seed=args.seed + epoch * 997,
                )

            pbar = tqdm(loader, desc=f"HDM-REG Ep {epoch}/{args.epochs}", dynamic_ncols=True)
            t_data_start = time.time()
            t_win_start = time.time()
            imgs_in_win = 0

            for batch in pbar:
                data_wait_ms = (time.time() - t_data_start) * 1000.0
                if use_streaming:
                    u8_crop_cpu, pos_cpu, ar_cpu, captions = batch
                    b = u8_crop_cpu.size(0)
                    u8_crop_gpu = u8_crop_cpu.to(device, non_blocking=(device.type == "cuda"))
                    pos_gpu = pos_cpu.to(device, dtype=torch.float32, non_blocking=(device.type == "cuda"))
                    ar_gpu = ar_cpu.to(device, dtype=torch.float32, non_blocking=(device.type == "cuda"))
                    assert vae_mean is not None and vae_std is not None and croco is not None
                    with torch.no_grad():
                        latents = encode_eq_sdxl_u8(vae, u8_crop_gpu, vae_mean, vae_std, amp_dtype, sample_mode=args.vae_sample_mode)
                        # Encode exact same 512x512 Shifted Square Crop (GPU antialiased bilinear -> 224x224, zero AR distortion)
                        raw_cls = croco.encode_cls(u8_crop_gpu)
                else:
                    z_cpu, pos_cpu, ar_cpu, cls_cpu, captions = batch
                    b = z_cpu.size(0)
                    latents = z_cpu.to(device, dtype=torch.float32, non_blocking=(device.type == "cuda"))
                    pos_gpu = pos_cpu.to(device, dtype=torch.float32, non_blocking=(device.type == "cuda"))
                    ar_gpu = ar_cpu.to(device, dtype=torch.float32, non_blocking=(device.type == "cuda"))
                    raw_cls = cls_cpu.to(device, dtype=torch.float32, non_blocking=(device.type == "cuda"))

                # CFG caption dropout
                if args.cond_drop_prob > 0.0:
                    captions = ["" if random.random() < args.cond_drop_prob else c for c in captions]

                cls_star = normalize_cls_target(raw_cls, args.cls_norm, cls_mean, cls_std)

                with torch.no_grad():
                    ctx = _encode_prompts(te, tokenizer, captions, args.max_ctx_len, device, amp_dtype)

                # Synchronized Logit-Normal(0, 1) linear interpolant
                t = torch.sigmoid(torch.randn((b, 1, 1, 1), device=device, dtype=torch.float32))
                t_1d = t.view(b, 1)

                noise_z = torch.randn_like(latents)
                noisy_z = t * noise_z + (1.0 - t) * latents
                target_z = noise_z - latents  # image velocity objective

                noise_cls = torch.randn_like(cls_star)
                noisy_cls = t_1d * noise_cls + (1.0 - t_1d) * cls_star  # CLS x-prediction objective

                if args.loop > 1 and not args.no_xsa and args.xsa_warmup_steps > 0:
                    xsa_a = min(1.0, float(global_step) / float(args.xsa_warmup_steps))
                    model.set_xsa_alpha(xsa_a)

                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    pred_z, pred_cls = model(
                        noisy_z,
                        t.view(b),
                        ctx=ctx,
                        pos_map=pos_gpu,
                        addon_info=ar_gpu,
                        reg_cls=noisy_cls,
                        return_loop_preds=use_deep_sup,
                    )

                    if use_deep_sup:
                        n_l = len(pred_z)
                        w_sum = float(n_l * (n_l + 1) // 2)
                        fm_loss = sum(((r + 1) / w_sum) * F.mse_loss(pred_z[r].float(), target_z) for r in range(n_l))
                        cls_loss = sum(((r + 1) / w_sum) * F.mse_loss(pred_cls[r].float(), cls_star) for r in range(n_l))
                        last_cls_pred = pred_cls[-1].detach().float()
                    else:
                        fm_loss = F.mse_loss(pred_z.float(), target_z)
                        cls_loss = F.mse_loss(pred_cls.float(), cls_star)
                        last_cls_pred = pred_cls.detach().float()

                    loss = fm_loss + float(args.cls_loss_weight) * cls_loss
                    loss_scaled = loss / float(args.grad_accum)

                if scaler.is_enabled():
                    scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()

                micro_step += 1
                imgs_in_win += b

                if micro_step % args.grad_accum == 0:
                    global_step += 1
                    if args.warmup_steps > 0 and global_step <= args.warmup_steps:
                        lr_mult = float(global_step) / float(args.warmup_steps)
                    else:
                        lr_mult = 1.0
                    for g, base_lr_g in zip(optimizer.param_groups, base_group_lrs):
                        g["lr"] = base_lr_g * lr_mult

                    if scaler.is_enabled():
                        scaler.unscale_(optimizer)
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()) if args.grad_clip > 0 else 0.0
                    if scaler.is_enabled():
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                    loss_v = float(loss.item())
                    fm_v = float(fm_loss.item())
                    cls_v = float(cls_loss.item())
                    cls_cos = float(F.cosine_similarity(last_cls_pred, cls_star.float(), dim=-1).mean().item())
                    ema_loss = loss_v if ema_loss is None else 0.98 * ema_loss + 0.02 * loss_v
                    ema_fm = fm_v if ema_fm is None else 0.98 * ema_fm + 0.02 * fm_v
                    ema_cls = cls_v if ema_cls is None else 0.98 * ema_cls + 0.02 * cls_v

                    dt_win = max(time.time() - t_win_start, 1e-3)
                    ips = imgs_in_win / dt_win
                    pbar.set_postfix(
                        step=global_step,
                        fm=f"{ema_fm:.4f}",
                        cls=f"{ema_cls:.4f}",
                        cos=f"{cls_cos:.3f}",
                        ips=f"{ips:.1f}",
                    )

                    if global_step % args.log_every == 0:
                        if wb_run is not None:
                            wb_run.log(
                                {
                                    "train/loss": loss_v,
                                    "train/fm_loss": fm_v,
                                    "train/cls_mse": cls_v,
                                    "train/cls_cos_sim": cls_cos,
                                    "train/ema_loss": ema_loss,
                                    "train/ema_fm": ema_fm,
                                    "train/ema_cls": ema_cls,
                                    "train/grad_norm": grad_norm,
                                    "train/lr_mult": lr_mult,
                                    "train/img_per_sec": ips,
                                    "train/data_wait_ms": data_wait_ms,
                                    "train/epoch": epoch,
                                },
                                step=global_step,
                            )
                        t_win_start = time.time()
                        imgs_in_win = 0

                    now = time.time()
                    need_val = (args.val_every > 0 and global_step % args.val_every == 0) or (
                        args.val_every_minutes > 0 and (now - last_val_t) >= args.val_every_minutes * 60.0
                    )
                    if need_val:
                        run_reg_validation(
                            model, te, tokenizer, vae, val_prompts, out_dir, global_step, args, device, amp_dtype, wb_run,
                            offload_vae=(not use_streaming),
                        )
                        last_val_t = time.time()

                    if args.save_every_minutes > 0 and (now - last_save_t) >= args.save_every_minutes * 60.0:
                        save_reg_checkpoint(model, out_dir, f"step_{global_step:06d}", epoch, global_step, save_dtype, args.keep_last_n)
                        last_save_t = time.time()

                    if args.max_steps > 0 and global_step >= args.max_steps:
                        break

                t_data_start = time.time()

            pbar.close()

            if args.save_every > 0 and epoch % args.save_every == 0:
                save_reg_checkpoint(model, out_dir, f"epoch_{epoch:03d}_step_{global_step:06d}", epoch, global_step, save_dtype, args.keep_last_n)
                last_save_t = time.time()

            if args.max_steps > 0 and global_step >= args.max_steps:
                print(f"[train] Reached --max_steps {args.max_steps}. Stopping cleanly.", flush=True)
                break
    finally:
        if danbooru_index is not None:
            danbooru_index.close()

    if wb_run is not None:
        wb_run.finish()
    print(f"[train] Finished cleanly at step={global_step}!", flush=True)


if __name__ == "__main__":
    main()
