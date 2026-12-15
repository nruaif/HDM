#!/usr/bin/env python3
"""
Resumable 3M Real Danbooru2026 FLUX.2 VAE 256px Latent Precacher (Shifted-Square-Crop Ready).

Streams `nyanko-devs/danbooru2026` tar shards (zero raw-tar disk bloat via `cleanup_cached_tar`),
resizes each image's shortest side to `256` (preserving aspect ratio, snapped to 16px, max long
side `512`), encodes with `AutoencoderKLFlux2` (`black-forest-labs/FLUX.2-dev/vae`), patchifies
to 128ch `p=1` BN-normalized latents `[128, H/16, W/16]`, and writes atomic bucketed
`.safetensors` + `.meta.json` shards (10,000 images/shard -> 300 shards for 3M images).

Storage footprint for 3,000,000 full-AR 256px images:
  - `--cache_dtype fp8`  (default, float8_e4m3fn): ~130 GB total (~440 MB/shard)
  - `--cache_dtype fp16` (float16):                ~260 GB total (~880 MB/shard)

Because full aspect-ratio `[128, H/16, W/16]` latents are stored, `train_hdm_lightgen.py`
performs exact HDM Shifted Square Crop (`16x16` tokens + `pos_map` + `log_ar`) on the fly
with a fresh random shift every epoch!
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import sys
import tarfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2
from PIL import Image
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from xut.train_helpers import (  # noqa: E402
    POST_ID_RE,
    CompactDanbooruIndex,
    cleanup_cached_tar,
    download_tar_xet,
    list_danbooru_shards,
    resize_snap_short_side_pil,
)

Image.MAX_IMAGE_PIXELS = 200_000_000
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def parse_args():
    p = argparse.ArgumentParser(description="Precache 3M real Danbooru2026 images as FLUX.2 256px 128ch latents.")
    p.add_argument("--output_dir", type=str, required=True, help="Directory to write shard_XXXXX.safetensors + .meta.json")
    p.add_argument("--danbooru_repo", type=str, default="nyanko-devs/danbooru2026")
    p.add_argument("--danbooru_index_dir", type=str, default="/tmp/danbooru2026_index_nofilter")
    p.add_argument("--meta_parquet", type=str, default="")
    p.add_argument("--flux2_repo", type=str, default="black-forest-labs/FLUX.2-dev")
    p.add_argument("--max_samples", type=int, default=3_000_000)
    p.add_argument("--max_cache_gb", type=float, default=0.0, help="Stop precaching once output_dir reaches this size in GB (0 = no cap)")
    p.add_argument("--samples_per_shard", type=int, default=10_000)
    p.add_argument("--start_shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=0, help="0 = all available Danbooru2026 shards")
    p.add_argument("--short_side", type=int, default=256)
    p.add_argument("--max_long_side", type=int, default=512)
    p.add_argument("--snap_multiple", type=int, default=16)
    p.add_argument("--encode_batch_size", type=int, default=64)
    p.add_argument("--decode_workers", type=int, default=8)
    p.add_argument("--cache_dtype", type=str, default="int8", choices=["int8", "fp8", "fp16", "bf16"])
    p.add_argument("--sample_mode", type=str, default="mode", choices=["mode", "sample"])
    p.add_argument("--rating_filter", type=str, default="", help="Empty = no filter")
    p.add_argument("--min_score", type=int, default=-999999)
    p.add_argument("--min_year", type=int, default=0)
    p.add_argument("--compile_vae", action="store_true", help="torch.compile AutoencoderKLFlux2 encoder")
    p.add_argument("--hf_token", type=str, default=None)
    p.add_argument("--hf_upload_repo", type=str, default="", help="Optional HF dataset repo to upload finished shards")
    p.add_argument("--delete_after_upload", action="store_true", help="Delete local shard after HF upload")
    return p.parse_args()


def get_cache_dtype(name: str) -> torch.dtype:
    if name == "int8":
        return torch.int8
    if name == "fp8":
        return torch.float8_e4m3fn
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unsupported cache_dtype: {name}")


def patchify_flux2_latents(z: torch.Tensor) -> torch.Tensor:
    """[B, 32, H/8, W/8] -> [B, 128, H/16, W/16] (exact FLUX.2 2x2 patchify)."""
    b, c, h, w = z.shape
    return z.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)


def _decode_one(raw_bytes: bytes, caption: str, short_side: int, snap_multiple: int, max_long_side: int):
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            img_r = resize_snap_short_side_pil(
                img,
                short_side=short_side,
                snap_multiple=snap_multiple,
                max_long_side=max_long_side,
            )
        arr = np.asarray(img_r, dtype=np.uint8).transpose(2, 0, 1).copy()  # [3, H, W]
        return (img_r.height, img_r.width), arr, caption
    except Exception:
        return None


@torch.no_grad()
def encode_bucket_batch(
    vae: AutoencoderKLFlux2,
    arrs: list[np.ndarray],
    bn_mean: torch.Tensor,
    bn_std: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
    out_dtype: torch.dtype,
    sample_mode: str,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    batch_u8 = torch.from_numpy(np.stack(arrs, axis=0)).to(device=device, non_blocking=True)
    x = batch_u8.to(dtype=amp_dtype).mul_(1.0 / 127.5).sub_(1.0)
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        dist = vae.encode(x).latent_dist
        z32 = dist.mode() if sample_mode == "mode" else dist.sample()
    z128 = patchify_flux2_latents(z32.float())
    z_norm = (z128 - bn_mean) / bn_std
    if out_dtype == torch.int8:
        scale = (z_norm.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6) / 127.0).to(torch.float16)
        q = torch.round(z_norm / scale.float()).clamp(-127.0, 127.0).to(torch.int8)
        return q.cpu(), scale.cpu()
    if out_dtype == torch.float8_e4m3fn:
        z_norm = z_norm.clamp(-440.0, 440.0)
    return z_norm.to(dtype=out_dtype).cpu(), None


def flush_output_shard(
    out_dir: Path,
    shard_idx: int,
    bucket_latents: dict[tuple[int, int], list[torch.Tensor]],
    bucket_scales: dict[tuple[int, int], list[torch.Tensor]],
    bucket_captions: dict[tuple[int, int], list[str]],
    cache_dtype_name: str,
    source_shards_seen: list[str],
    hf_upload_repo: str = "",
    hf_token: str | None = None,
    delete_after_upload: bool = False,
) -> int:
    tensors: dict[str, torch.Tensor] = {}
    meta_buckets: dict[str, list[str]] = {}
    total = 0
    for (lh, lw), t_list in sorted(bucket_latents.items()):
        if not t_list:
            continue
        key = f"{lh}x{lw}"
        cat = torch.cat(t_list, dim=0).contiguous()
        tensors[f"lat_{key}"] = cat
        s_list = bucket_scales.get((lh, lw))
        if s_list:
            tensors[f"scale_{key}"] = torch.cat(s_list, dim=0).contiguous()
        meta_buckets[key] = list(bucket_captions[(lh, lw)])
        total += int(cat.size(0))

    if total == 0:
        return 0

    st_path = out_dir / f"shard_{shard_idx:05d}.safetensors"
    meta_path = out_dir / f"shard_{shard_idx:05d}.meta.json"
    st_tmp = st_path.with_suffix(".safetensors.tmp")
    meta_tmp = meta_path.with_suffix(".meta.json.tmp")

    save_file(tensors, str(st_tmp))
    meta_obj = {
        "shard_idx": shard_idx,
        "count": total,
        "dtype": cache_dtype_name,
        "buckets": meta_buckets,
        "source_shards": source_shards_seen,
    }
    meta_tmp.write_text(json.dumps(meta_obj, ensure_ascii=False), encoding="utf-8")
    os.replace(st_tmp, st_path)
    os.replace(meta_tmp, meta_path)

    mb = st_path.stat().st_size / (1024 * 1024)
    print(f"[cache] Wrote {st_path.name}: {total:,} samples ({mb:.1f} MB, {len(tensors)} AR buckets)", flush=True)

    if hf_upload_repo:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token)
        api.upload_file(
            path_or_fileobj=str(st_path),
            path_in_repo=f"shards/{st_path.name}",
            repo_id=hf_upload_repo,
            repo_type="dataset",
        )
        api.upload_file(
            path_or_fileobj=str(meta_path),
            path_in_repo=f"shards/{meta_path.name}",
            repo_id=hf_upload_repo,
            repo_type="dataset",
        )
        print(f"[cache] Uploaded {st_path.name} -> hf://datasets/{hf_upload_repo}/shards/", flush=True)
        if delete_after_upload:
            st_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)

    bucket_latents.clear()
    bucket_scales.clear()
    bucket_captions.clear()
    return total


def load_resume_state(out_dir: Path) -> tuple[int, int, set[str]]:
    state_path = out_dir / "precache_state.json"
    if state_path.is_file():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
            return (
                int(st.get("next_shard_idx", 0)),
                int(st.get("total_cached", 0)),
                set(st.get("completed_source_shards", [])),
            )
        except Exception:
            pass
    # Fallback scan of existing meta files
    existing = sorted(out_dir.glob("shard_*.meta.json"))
    if not existing:
        return 0, 0, set()
    total = 0
    done_src: set[str] = set()
    max_idx = -1
    for mp in existing:
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
            total += int(m.get("count", 0))
            max_idx = max(max_idx, int(m.get("shard_idx", 0)))
            done_src.update(m.get("source_shards", []))
        except Exception:
            pass
    return max_idx + 1, total, done_src


def save_resume_state(out_dir: Path, next_shard_idx: int, total_cached: int, completed_source_shards: set[str]):
    state_path = out_dir / "precache_state.json"
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(
            {
                "next_shard_idx": int(next_shard_idx),
                "total_cached": int(total_cached),
                "completed_source_shards": sorted(completed_source_shards),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(tmp, state_path)


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = args.hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    out_dtype = get_cache_dtype(args.cache_dtype)

    next_shard_idx, total_cached, completed_src = load_resume_state(out_dir)
    print(
        f"[init] target={args.max_samples:,} | already_cached={total_cached:,} | "
        f"next_shard={next_shard_idx:05d} | dtype={args.cache_dtype} | "
        f"short_side={args.short_side} max_long={args.max_long_side}",
        flush=True,
    )
    def _dir_size_gb(d: Path) -> float:
        return sum(f.stat().st_size for f in d.glob("shard_*") if f.is_file()) / (1024.0 ** 3)

    if args.max_cache_gb > 0 and _dir_size_gb(out_dir) >= args.max_cache_gb:
        print(f"[done] Cache already >= {args.max_cache_gb:.1f} GB ({_dir_size_gb(out_dir):.1f} GB). Nothing to do!", flush=True)
        return

    index = CompactDanbooruIndex.load_or_build(
        Path(args.danbooru_index_dir),
        danbooru_repo=args.danbooru_repo,
        meta_parquet=args.meta_parquet,
        rating_filter=args.rating_filter,
        min_score=args.min_score,
        min_year=args.min_year,
        hf_token=hf_token,
    )

    all_shards = list_danbooru_shards(
        args.danbooru_repo,
        start_shard=args.start_shard,
        num_shards=args.num_shards,
        hf_token=hf_token,
    )
    pending_shards = [s for s in all_shards if s not in completed_src]
    print(
        f"[shards] {len(pending_shards)} pending / {len(all_shards)} total Danbooru2026 shards",
        flush=True,
    )

    print(f"[vae] Loading AutoencoderKLFlux2 from {args.flux2_repo}/vae ...", flush=True)
    vae = AutoencoderKLFlux2.from_pretrained(
        args.flux2_repo,
        subfolder="vae",
        torch_dtype=amp_dtype,
        token=hf_token,
    ).to(device).eval()
    vae.requires_grad_(False)
    bn_mean = vae.bn.running_mean.to(device=device, dtype=torch.float32).view(1, 128, 1, 1)
    bn_std = torch.sqrt(
        vae.bn.running_var.to(device=device, dtype=torch.float32).view(1, 128, 1, 1)
        + float(vae.config.batch_norm_eps)
    )
    if args.compile_vae and device.type == "cuda":
        vae.encoder = torch.compile(vae.encoder, mode="default", dynamic=True)
        print("[vae] Compiled vae.encoder with torch.compile(dynamic=True)", flush=True)

    bucket_latents: dict[tuple[int, int], list[torch.Tensor]] = defaultdict(list)
    bucket_scales: dict[tuple[int, int], list[torch.Tensor]] = defaultdict(list)
    bucket_captions: dict[tuple[int, int], list[str]] = defaultdict(list)
    pending_imgs: dict[tuple[int, int], list[tuple[np.ndarray, str]]] = defaultdict(list)
    buffered_count = 0
    shard_sources_cur: list[str] = []

    t_start = time.time()
    session_encoded = 0

    def _encode_pending(force_all: bool = False):
        nonlocal buffered_count, session_encoded, total_cached, next_shard_idx, shard_sources_cur
        for (h_px, w_px), items in list(pending_imgs.items()):
            while len(items) >= args.encode_batch_size or (force_all and len(items) > 0):
                take = min(len(items), args.encode_batch_size)
                chunk = items[:take]
                del items[:take]
                arrs = [c[0] for c in chunk]
                caps = [c[1] for c in chunk]
                lat, sc = encode_bucket_batch(
                    vae, arrs, bn_mean, bn_std, device, amp_dtype, out_dtype, args.sample_mode
                )
                lh, lw = h_px // 16, w_px // 16
                bucket_latents[(lh, lw)].append(lat)
                if sc is not None:
                    bucket_scales[(lh, lw)].append(sc)
                bucket_captions[(lh, lw)].extend(caps)
                buffered_count += take
                session_encoded += take

                if buffered_count >= args.samples_per_shard or (total_cached + buffered_count >= args.max_samples):
                    n_written = flush_output_shard(
                        out_dir,
                        next_shard_idx,
                        bucket_latents,
                        bucket_scales,
                        bucket_captions,
                        args.cache_dtype,
                        shard_sources_cur,
                        hf_upload_repo=args.hf_upload_repo,
                        hf_token=hf_token,
                        delete_after_upload=args.delete_after_upload,
                    )
                    total_cached += n_written
                    next_shard_idx += 1
                    buffered_count = 0
                    shard_sources_cur = []
                    save_resume_state(out_dir, next_shard_idx, total_cached, completed_src)
                    elapsed = max(1e-3, time.time() - t_start)
                    ips = session_encoded / elapsed
                    eta_h = max(0, args.max_samples - total_cached) / max(1e-3, ips) / 3600.0
                    print(
                        f"[progress] {total_cached:,}/{args.max_samples:,} ({100.0 * total_cached / args.max_samples:.2f}%) | "
                        f"{ips:.1f} img/s | ETA {eta_h:.2f}h",
                        flush=True,
                    )
                    if total_cached >= args.max_samples or (args.max_cache_gb > 0 and _dir_size_gb(out_dir) >= args.max_cache_gb):
                        return

    # Prefetch next tar shard in background while GPU encodes current shard
    dl_pool = ThreadPoolExecutor(max_workers=1)
    dec_pool = ThreadPoolExecutor(max_workers=max(1, args.decode_workers))

    try:
        next_fut = (
            dl_pool.submit(download_tar_xet, args.danbooru_repo, pending_shards[0], hf_token)
            if pending_shards
            else None
        )

        for idx_s, rel_shard in enumerate(pending_shards):
            if total_cached >= args.max_samples or (args.max_cache_gb > 0 and _dir_size_gb(out_dir) >= args.max_cache_gb):
                break
            local_tar = next_fut.result()
            if idx_s + 1 < len(pending_shards):
                next_fut = dl_pool.submit(download_tar_xet, args.danbooru_repo, pending_shards[idx_s + 1], hf_token)
            else:
                next_fut = None

            shard_sources_cur.append(rel_shard)
            raw_jobs: list[tuple[bytes, str]] = []
            try:
                with tarfile.open(local_tar, "r") as tf:
                    for member in tf:
                        if not member.isfile():
                            continue
                        low = member.name.lower()
                        if not low.endswith(IMG_EXTS):
                            continue
                        stem = Path(member.name).stem
                        m = POST_ID_RE.search(stem)
                        if not m:
                            continue
                        cap = index.get(int(m.group(1)))
                        if not cap:
                            continue
                        f_obj = tf.extractfile(member)
                        if f_obj is None:
                            continue
                        raw_jobs.append((f_obj.read(), cap))

                        # Decode & encode in chunks of 512 to keep RAM flat
                        if len(raw_jobs) >= 512:
                            futs = [
                                dec_pool.submit(
                                    _decode_one, rb, cp, args.short_side, args.snap_multiple, args.max_long_side
                                )
                                for rb, cp in raw_jobs
                            ]
                            raw_jobs.clear()
                            for ft in futs:
                                res = ft.result()
                                if res is not None:
                                    hw, arr, cp = res
                                    pending_imgs[hw].append((arr, cp))
                            _encode_pending(force_all=False)
                            if total_cached >= args.max_samples:
                                break

                if raw_jobs and total_cached < args.max_samples:
                    futs = [
                        dec_pool.submit(
                            _decode_one, rb, cp, args.short_side, args.snap_multiple, args.max_long_side
                        )
                        for rb, cp in raw_jobs
                    ]
                    raw_jobs.clear()
                    for ft in futs:
                        res = ft.result()
                        if res is not None:
                            hw, arr, cp = res
                            pending_imgs[hw].append((arr, cp))
                    _encode_pending(force_all=False)
            finally:
                cleanup_cached_tar(local_tar)
                completed_src.add(rel_shard)
                save_resume_state(out_dir, next_shard_idx, total_cached, completed_src)

        # Flush any remaining samples
        if total_cached < args.max_samples:
            _encode_pending(force_all=True)
            if buffered_count > 0:
                n_written = flush_output_shard(
                    out_dir,
                    next_shard_idx,
                    bucket_latents,
                    bucket_scales,
                    bucket_captions,
                    args.cache_dtype,
                    shard_sources_cur,
                    hf_upload_repo=args.hf_upload_repo,
                    hf_token=hf_token,
                    delete_after_upload=args.delete_after_upload,
                )
                total_cached += n_written
                next_shard_idx += 1
                save_resume_state(out_dir, next_shard_idx, total_cached, completed_src)
    finally:
        dl_pool.shutdown(wait=False)
        dec_pool.shutdown(wait=False)
        index.close()
        gc.collect()

    print(
        f"[DONE] Cached {total_cached:,} FLUX.2 256px latents into {out_dir} in {(time.time() - t_start) / 3600.0:.2f}h",
        flush=True,
    )


if __name__ == "__main__":
    main()
