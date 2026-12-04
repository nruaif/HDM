"""
Pre-cache `nyanko-devs/danbooru2026` into WebDataset `.tar` shards containing:
  - `<pid>.latent.npy`     : normalized EQ-SDXL-VAE latent (`float16`, `[4, H/8, W/8]`,
                             aspect-preserving 512px short side snapped to multiples of 16px,
                             ready for on-the-fly HDM Shifted Square Crop!)
  - `<pid>.croco_cls.npy`  : mean-pooled CroCo v2 ViT-Base encoder vector (`float16`, `[768]`)
  - `<pid>.txt`            : Anima-formatted Danbooru caption (`format_danbooru_as_anima_prompt`)

Also maintains exact global Welford statistics (`dataset_stats.json` with `cls_mean [768]` and
`cls_std [768]`, merged across per-shard `stats/data-XXXX.stats.json` so multi-pod / resumed
runs stay exact) and exports `val_prompts.txt` from real high-quality Danbooru prompts.

Storage footprint: ~34 KB/image -> 80 shards (~840k images) ≈ 28 GB (~1M images ≈ 34 GB).

Usage (from local cached Danbooru tars or streaming HF Xet):
    python3 -u scripts/precache_danbooru_croco_wds.py \
        --danbooru_repo nyanko-devs/danbooru2026 \
        --start_shard 0 \
        --num_shards 80 \
        --danbooru_index_dir /data/danbooru2026_anima_index \
        --out_dir /data/danbooru_reg_wds \
        --batch_size 16 \
        --decode_workers 8
"""

from __future__ import annotations

import argparse
import io
import json
import os
import queue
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
from diffusers import AutoencoderKL
from huggingface_hub.utils import get_token
from PIL import Image
from tqdm import tqdm

import xut.env
xut.env.TORCH_COMPILE = False
from xut.train_helpers import (
    CROCO_V2_BASE_URLS,
    POST_ID_RE,
    CompactDanbooruIndex,
    CroCoV2Encoder,
    cleanup_cached_tar,
    composite_rgb,
    download_croco_v2_base,
    download_tar_xet,
    encode_eq_sdxl_u8,
    extract_shard_id,
    get_eq_sdxl_stats,
    list_danbooru_shards,
    list_local_tar_shards,
    resize_snap_short_side_pil,
)

Image.MAX_IMAGE_PIXELS = 200_000_000

VAL_BAN_SUBSTRS = (
    "comic", "4koma", "monochrome", "greyscale", "speech bubble",
    "translated", "text focus", "pixel art", "sketch", "lineart",
    "chibi", "cosplay", "character profile", "reference sheet",
    "multiple views", "simple background", "white background", "photo",
)


# ---------------------------------------------------------------------------
# Exact Online & Parallel Chan/Welford Stats Accumulator
# ---------------------------------------------------------------------------
class WelfordVectorStats:
    """Numerically stable float64 online mean & M2 accumulator with exact Chan parallel merge."""

    def __init__(self, dim: int):
        self.dim = int(dim)
        self.count = 0
        self.mean = np.zeros(self.dim, dtype=np.float64)
        self.m2 = np.zeros(self.dim, dtype=np.float64)

    def update_batch(self, x: np.ndarray):
        x64 = np.asarray(x, dtype=np.float64)
        if x64.ndim == 1:
            x64 = x64[None, :]
        n_b = int(x64.shape[0])
        if n_b == 0:
            return
        mean_b = x64.mean(axis=0)
        m2_b = np.square(x64 - mean_b).sum(axis=0)
        self.merge_raw(n_b, mean_b, m2_b)

    def merge_raw(self, n_b: int, mean_b: np.ndarray, m2_b: np.ndarray):
        if n_b <= 0:
            return
        if self.count == 0:
            self.count = int(n_b)
            self.mean = np.asarray(mean_b, dtype=np.float64).copy()
            self.m2 = np.asarray(m2_b, dtype=np.float64).copy()
            return
        n_a = self.count
        n_ab = n_a + int(n_b)
        delta = np.asarray(mean_b, dtype=np.float64) - self.mean
        self.mean = self.mean + delta * (float(n_b) / float(n_ab))
        self.m2 = self.m2 + np.asarray(m2_b, dtype=np.float64) + (delta * delta) * (float(n_a) * float(n_b) / float(n_ab))
        self.count = n_ab

    def std(self, eps: float = 1e-6) -> np.ndarray:
        if self.count <= 1:
            return np.ones(self.dim, dtype=np.float64)
        var = np.maximum(self.m2 / float(self.count - 1), eps * eps)
        return np.sqrt(var)

    def to_shard_dict(self, shard_name: str) -> dict:
        return {
            "shard": shard_name,
            "count": int(self.count),
            "mean": self.mean.tolist(),
            "m2": self.m2.tolist(),
        }


def rebuild_global_dataset_stats(out_dir: Path, meta: dict) -> dict:
    """Merge all per-shard `stats/data-*.stats.json` into exact `dataset_stats.json`."""
    stats_dir = out_dir / "stats"
    cls_dim = int(meta.get("cls_dim", 768))
    agg = WelfordVectorStats(cls_dim)
    shard_files = sorted(stats_dir.glob("*.stats.json")) if stats_dir.is_dir() else []
    num_shards = 0
    for sf in shard_files:
        try:
            d = json.loads(sf.read_text(encoding="utf-8"))
            n_b = int(d.get("count", 0))
            if n_b > 0:
                agg.merge_raw(n_b, np.asarray(d["mean"], dtype=np.float64), np.asarray(d["m2"], dtype=np.float64))
                num_shards += 1
        except Exception as e:
            print(f"[warn] Skipping corrupt stats file {sf.name}: {e}", flush=True)

    out = dict(meta)
    out.update({
        "num_samples": int(agg.count),
        "num_shards": int(num_shards),
        "cls_dim": cls_dim,
        "cls_mean": [float(v) for v in agg.mean.tolist()],
        "cls_std": [float(v) for v in agg.std().tolist()],
    })
    dst = out_dir / "dataset_stats.json"
    tmp = out_dir / "dataset_stats.json.tmp"
    tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    os.replace(tmp, dst)
    return out


# ---------------------------------------------------------------------------
# WebDataset Writing & CPU Image Decoding Helpers
# ---------------------------------------------------------------------------
def _encode_npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def _tar_add_bytes(tf: tarfile.TarFile, name: str, payload: bytes):
    ti = tarfile.TarInfo(name=name)
    ti.size = len(payload)
    ti.mtime = 0
    tf.addfile(ti, io.BytesIO(payload))


def _decode_one_image(
    post_id: int,
    raw_bytes: bytes,
    caption: str,
    short_side: int,
    max_long_side: int,
    min_side: int,
    croco_size: int,
) -> tuple[int, np.ndarray, np.ndarray, str] | None:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            if min(im.size) < min_side:
                return None
            rgb = composite_rgb(im)
        ar_img = resize_snap_short_side_pil(
            rgb, short_side=short_side, snap_multiple=16, max_long_side=max_long_side
        )
        # Full-frame 224x224 resize preserves head/composition on tall anime portraits
        c_img = rgb.resize((croco_size, croco_size), Image.Resampling.BICUBIC)
        u8_ar = np.asarray(ar_img, dtype=np.uint8).transpose(2, 0, 1).copy()
        u8_c = np.asarray(c_img, dtype=np.uint8).transpose(2, 0, 1).copy()
        return post_id, u8_ar, u8_c, caption
    except Exception:
        return None


def _is_good_val_prompt(cap: str) -> bool:
    if "safe," not in cap and not cap.endswith("safe"):
        return False
    if "masterpiece," not in cap:
        return False
    tags = [t.strip() for t in cap.split(",") if t.strip()]
    if len(tags) < 22 or len(tags) > 55:
        return False
    low = cap.lower()
    return not any(b in low for b in VAL_BAN_SUBSTRS)


def precache_single_tar(
    src_tar_path: str,
    out_tar_path: Path,
    stats_json_path: Path,
    index: CompactDanbooruIndex,
    vae: AutoencoderKL,
    vae_mean: torch.Tensor,
    vae_std: torch.Tensor,
    croco: CroCoV2Encoder,
    device: torch.device,
    amp_dtype: torch.dtype,
    batch_size: int = 16,
    decode_workers: int = 8,
    short_side: int = 512,
    max_long_side: int = 1024,
    min_side: int = 256,
    vae_sample_mode: str = "sample",
    max_buffered: int = 256,
    val_prompt_collector: list[str] | None = None,
    max_val_prompts: int = 24,
) -> tuple[int, int, float]:
    """
    Stream one source Danbooru `.tar` sequentially, encode EQ-SDXL latents (AR-bucketed) +
    CroCo v2 ViT-Base mean-pooled CLS vectors on GPU, and atomically write a WebDataset `.tar`
    shard + per-shard Welford `.stats.json`.
    Returns `(written_count, skipped_count, elapsed_sec)`.
    """
    t0 = time.time()
    out_tar_path.parent.mkdir(parents=True, exist_ok=True)
    stats_json_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = out_tar_path.with_suffix(".tar.tmp")
    tmp_stats = stats_json_path.with_suffix(".stats.json.tmp")

    welford = WelfordVectorStats(croco.embed_dim)
    written = 0
    skipped = 0
    buckets: dict[tuple[int, int], list[tuple[int, np.ndarray, np.ndarray, str]]] = defaultdict(list)
    buffered_total = 0

    def _flush_list(tf_out: tarfile.TarFile, items: list[tuple[int, np.ndarray, np.ndarray, str]]):
        nonlocal written
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            u8_ar = torch.from_numpy(np.stack([it[1] for it in chunk], axis=0))
            u8_c = torch.from_numpy(np.stack([it[2] for it in chunk], axis=0))
            if device.type == "cuda":
                u8_ar = u8_ar.pin_memory().to(device, non_blocking=True)
                u8_c = u8_c.pin_memory().to(device, non_blocking=True)
            else:
                u8_ar = u8_ar.to(device)
                u8_c = u8_c.to(device)

            with torch.no_grad():
                z_fp32 = encode_eq_sdxl_u8(vae, u8_ar, vae_mean, vae_std, amp_dtype, sample_mode=vae_sample_mode)
                cls_fp32 = croco.encode_cls(u8_c)

            z_np = z_fp32.to(dtype=torch.float16).cpu().numpy()
            cls_f32_np = cls_fp32.cpu().numpy()
            cls_f16_np = cls_f32_np.astype(np.float16)
            welford.update_batch(cls_f32_np)

            for idx_i, (pid, _, _, cap) in enumerate(chunk):
                key = f"{pid:09d}"
                _tar_add_bytes(tf_out, f"{key}.latent.npy", _encode_npy_bytes(z_np[idx_i]))
                _tar_add_bytes(tf_out, f"{key}.croco_cls.npy", _encode_npy_bytes(cls_f16_np[idx_i]))
                _tar_add_bytes(tf_out, f"{key}.txt", cap.encode("utf-8"))
                written += 1
                if val_prompt_collector is not None and len(val_prompt_collector) < max_val_prompts:
                    if _is_good_val_prompt(cap) and cap not in val_prompt_collector:
                        val_prompt_collector.append(cap)

    def _enqueue_decoded(tf_out: tarfile.TarFile, res):
        nonlocal skipped, buffered_total
        if res is None:
            skipped += 1
            return
        shape_key = (int(res[1].shape[1]), int(res[1].shape[2]))
        buckets[shape_key].append(res)
        buffered_total += 1
        if len(buckets[shape_key]) >= batch_size:
            items = buckets.pop(shape_key)
            buffered_total -= len(items)
            _flush_list(tf_out, items)
        elif buffered_total >= max_buffered:
            biggest_key = max(buckets.keys(), key=lambda k: len(buckets[k]))
            items = buckets.pop(biggest_key)
            buffered_total -= len(items)
            _flush_list(tf_out, items)

    try:
        with (
            tarfile.open(tmp_tar, "w") as tf_out,
            ThreadPoolExecutor(max_workers=max(1, decode_workers)) as pool,
            tarfile.open(src_tar_path, "r|", bufsize=1024 * 1024) as tf_in,
        ):
            in_flight = []
            max_in_flight = max(batch_size * 4, decode_workers * 8)

            for m in tf_in:
                if not m.isfile():
                    continue
                low_name = m.name.lower()
                if not low_name.endswith((".webp", ".jpg", ".jpeg", ".png")):
                    continue
                stem = Path(m.name).stem
                pm = POST_ID_RE.search(stem)
                if not pm:
                    skipped += 1
                    continue
                pid = int(pm.group(1))
                cap = index.get(pid)
                if not cap:
                    skipped += 1
                    continue
                fobj = tf_in.extractfile(m)
                if fobj is None:
                    skipped += 1
                    continue
                raw = fobj.read()
                in_flight.append(
                    pool.submit(
                        _decode_one_image,
                        pid,
                        raw,
                        cap,
                        short_side,
                        max_long_side,
                        min_side,
                        croco.img_size,
                    )
                )
                if len(in_flight) >= max_in_flight:
                    for fut in in_flight:
                        _enqueue_decoded(tf_out, fut.result())
                    in_flight.clear()

            for fut in in_flight:
                _enqueue_decoded(tf_out, fut.result())
            in_flight.clear()

            # Flush all remaining AR buckets
            for shape_key in sorted(buckets.keys(), key=lambda k: len(buckets[k]), reverse=True):
                items = buckets.pop(shape_key)
                _flush_list(tf_out, items)

        os.replace(tmp_tar, out_tar_path)
        tmp_stats.write_text(json.dumps(welford.to_shard_dict(out_tar_path.name)), encoding="utf-8")
        os.replace(tmp_stats, stats_json_path)
    except Exception:
        tmp_tar.unlink(missing_ok=True)
        tmp_stats.unlink(missing_ok=True)
        raise

    return written, skipped, time.time() - t0


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Pre-cache Danbooru2026 -> WebDataset (EQ-SDXL latent + CroCo v2 CLS + Anima caption)")
    p.add_argument("--danbooru_repo", type=str, default="nyanko-devs/danbooru2026")
    p.add_argument("--danbooru_local_dir", type=str, default="", help="Optional local dir of Danbooru .tar shards (skips HF download)")
    p.add_argument("--danbooru_meta_parquet", type=str, default="", help="Optional local posts-snapshot.parquet path")
    p.add_argument("--danbooru_index_dir", type=str, default="/data/danbooru2026_anima_index")
    p.add_argument("--danbooru_rating", type=str, default="", help="Optional comma-separated rating filter (e.g. g,s)")
    p.add_argument("--danbooru_min_score", type=int, default=-999999)
    p.add_argument("--danbooru_min_year", type=int, default=0)
    p.add_argument("--start_shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=80, help="Number of Danbooru shards to cache (0 = all)")
    p.add_argument("--keep_source_cache", action="store_true", help="Keep downloaded HF source tars instead of deleting after encoding")

    p.add_argument("--vae_repo", type=str, default="KBlueLeaf/EQ-SDXL-VAE")
    p.add_argument("--vae_sample_mode", type=str, default="sample", choices=["sample", "mode"])
    p.add_argument("--croco_model", type=str, default="CroCo_V2_ViTBase_SmallDecoder.pth", choices=list(CROCO_V2_BASE_URLS.keys()))
    p.add_argument("--croco_ckpt", type=str, default="", help="Optional pre-downloaded local CroCo v2 .pth path")
    p.add_argument("--croco_cache_dir", type=str, default="/data/hf_cache/croco")

    p.add_argument("--short_side", type=int, default=512)
    p.add_argument("--max_long_side", type=int, default=1024)
    p.add_argument("--min_side", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--decode_workers", type=int, default=8)
    p.add_argument("--max_buffered", type=int, default=256)
    p.add_argument("--compile_croco", action="store_true", help="torch.compile CroCoV2Encoder blocks")
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])

    p.add_argument("--out_dir", type=str, default="/data/danbooru_reg_wds")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--max_val_prompts", type=int, default=24)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_dir = out_dir / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    if device.type != "cuda":
        amp_dtype = torch.float32
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    hf_token = get_token()

    # 1. Discover source Danbooru2026 shards
    local_tars = list_local_tar_shards(args.danbooru_local_dir, args.start_shard, args.num_shards) if args.danbooru_local_dir else []
    use_local = len(local_tars) > 0
    source_shards = local_tars if use_local else list_danbooru_shards(
        args.danbooru_repo, args.start_shard, args.num_shards, hf_token
    )
    print(
        f"[precache] Source: {'LOCAL ' + args.danbooru_local_dir if use_local else args.danbooru_repo} "
        f"({len(source_shards)} shards) -> {out_dir}",
        flush=True,
    )

    # Check which shards actually need work before loading heavy models
    todo: list[tuple[int, str, Path, Path]] = []
    for idx_i, shard_ref in enumerate(source_shards):
        sid = extract_shard_id(shard_ref)
        if sid is None:
            sid = args.start_shard + idx_i
        out_tar = out_dir / f"data-{sid:04d}.tar"
        st_json = stats_dir / f"data-{sid:04d}.stats.json"
        if not args.overwrite and out_tar.is_file() and st_json.is_file():
            continue
        todo.append((sid, shard_ref, out_tar, st_json))

    meta_info = {
        "source_repo": args.danbooru_repo,
        "croco_model": args.croco_model,
        "vae_repo": args.vae_repo,
        "vae_sample_mode": args.vae_sample_mode,
        "short_side": int(args.short_side),
        "max_long_side": int(args.max_long_side),
        "cls_dim": 768,
    }

    if not todo:
        stats = rebuild_global_dataset_stats(out_dir, meta_info)
        print(
            f"[precache] All {len(source_shards)} shard(s) already cached! "
            f"Total={stats['num_samples']:,} samples across {stats['num_shards']} shards. "
            f"Stats verified at {out_dir / 'dataset_stats.json'}",
            flush=True,
        )
        return

    print(
        f"[precache] {len(source_shards) - len(todo)} already cached, {len(todo)} shard(s) remaining.",
        flush=True,
    )

    # 2. Load Danbooru2026 compact mmap caption index
    index = CompactDanbooruIndex.load_or_build(
        Path(args.danbooru_index_dir),
        danbooru_repo=args.danbooru_repo,
        meta_parquet=args.danbooru_meta_parquet,
        rating_filter=args.danbooru_rating,
        min_score=args.danbooru_min_score,
        min_year=args.danbooru_min_year,
        hf_token=hf_token,
    )

    # 3. Load frozen EQ-SDXL-VAE + CroCo v2 ViT-Base Encoder
    print(f"[precache] Loading EQ-SDXL-VAE ({args.vae_repo})...", flush=True)
    vae = AutoencoderKL.from_pretrained(args.vae_repo, torch_dtype=amp_dtype, token=hf_token).to(device).eval()
    vae.requires_grad_(False)
    vae_mean, vae_std = get_eq_sdxl_stats(vae, device, amp_dtype)

    croco_ckpt = Path(args.croco_ckpt) if args.croco_ckpt else download_croco_v2_base(args.croco_cache_dir, args.croco_model)
    print(f"[precache] Loading CroCoV2Encoder from {croco_ckpt}...", flush=True)
    croco = CroCoV2Encoder(img_size=224, patch_size=16, embed_dim=768, depth=12, num_heads=12)
    croco.load_croco_checkpoint(croco_ckpt)
    croco = croco.to(device=device, dtype=amp_dtype).eval()
    croco.requires_grad_(False)
    if args.compile_croco and device.type == "cuda":
        for i in range(len(croco.enc_blocks)):
            croco.enc_blocks[i] = torch.compile(croco.enc_blocks[i], mode="default")

    # Optional async prefetcher for remote HF Xet shards
    val_prompts_file = out_dir / "val_prompts.txt"
    val_collector: list[str] | None = [] if not val_prompts_file.is_file() else None
    dl_q: queue.Queue = queue.Queue(maxsize=1)
    stop_evt = threading.Event()

    def _downloader():
        try:
            for item in todo:
                if stop_evt.is_set():
                    break
                sid, shard_ref, out_tar, st_json = item
                if use_local:
                    dl_q.put((sid, shard_ref, False, out_tar, st_json))
                else:
                    local_p = download_tar_xet(args.danbooru_repo, shard_ref, hf_token)
                    dl_q.put((sid, local_p, not args.keep_source_cache, out_tar, st_json))
        except BaseException as exc:
            dl_q.put(exc)
        finally:
            dl_q.put(None)

    dl_thread = threading.Thread(target=_downloader, daemon=True)
    dl_thread.start()

    total_written = 0
    total_skipped = 0
    t_all = time.time()
    pbar = tqdm(total=len(todo), desc="Precaching Danbooru->REG WDS", unit="shard")

    try:
        while True:
            item = dl_q.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            sid, local_tar, should_cleanup, out_tar, st_json = item
            try:
                n_w, n_s, dt = precache_single_tar(
                    src_tar_path=local_tar,
                    out_tar_path=out_tar,
                    stats_json_path=st_json,
                    index=index,
                    vae=vae,
                    vae_mean=vae_mean,
                    vae_std=vae_std,
                    croco=croco,
                    device=device,
                    amp_dtype=amp_dtype,
                    batch_size=args.batch_size,
                    decode_workers=args.decode_workers,
                    short_side=args.short_side,
                    max_long_side=args.max_long_side,
                    min_side=args.min_side,
                    vae_sample_mode=args.vae_sample_mode,
                    max_buffered=args.max_buffered,
                    val_prompt_collector=val_collector,
                    max_val_prompts=args.max_val_prompts,
                )
            finally:
                if should_cleanup:
                    cleanup_cached_tar(local_tar)

            total_written += n_w
            total_skipped += n_s
            ips = n_w / max(dt, 1e-3)
            stats = rebuild_global_dataset_stats(out_dir, meta_info)
            if val_collector and not val_prompts_file.is_file() and len(val_collector) >= min(12, args.max_val_prompts):
                tmp_vp = val_prompts_file.with_suffix(".txt.tmp")
                tmp_vp.write_text("\n".join(val_collector) + "\n", encoding="utf-8")
                os.replace(tmp_vp, val_prompts_file)
                print(f"[precache] Saved {len(val_collector)} real Danbooru val prompts -> {val_prompts_file}", flush=True)

            pbar.update(1)
            pbar.set_postfix(
                shard=f"{sid:04d}",
                wrote=n_w,
                ips=f"{ips:.1f}",
                total=f"{stats['num_samples']:,}",
            )
            print(
                f"[precache] shard {sid:04d}: wrote={n_w:,} skipped={n_s:,} ({ips:.1f} img/s, {dt:.1f}s) | "
                f"global={stats['num_samples']:,} imgs, cls_std_mean={float(np.mean(stats['cls_std'])):.4f}",
                flush=True,
            )
    finally:
        stop_evt.set()
        pbar.close()
        index.close()

    if val_collector and not val_prompts_file.is_file():
        tmp_vp = val_prompts_file.with_suffix(".txt.tmp")
        tmp_vp.write_text("\n".join(val_collector) + "\n", encoding="utf-8")
        os.replace(tmp_vp, val_prompts_file)

    final_stats = rebuild_global_dataset_stats(out_dir, meta_info)
    print(
        f"\n[precache] DONE in {(time.time() - t_all) / 60:.1f}m! "
        f"New={total_written:,}, Skipped={total_skipped:,}, "
        f"Global total={final_stats['num_samples']:,} samples across {final_stats['num_shards']} shards -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
