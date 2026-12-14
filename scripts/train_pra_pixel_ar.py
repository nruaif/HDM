#!/usr/bin/env python3
"""
PRA-L (arXiv:2606.27978v2) Tag-Prefix 1D Pixel-Space AR Pretraining on Real Danbooru2026.

Trains end-to-end on raw 256x256 RGB patches (NO VAE) with 1-token-per-tag embeddings
concatenated at the beginning of a 1D causal sequence (NO Text Encoder):
  `[tag_1, ..., tag_K, <bos_img>, patch_1, ..., patch_256]`

Supports single-GPU and multi-GPU DDP (`torchrun --nproc_per_node=2`).
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import mmap
import os
import queue
import random
import sys
import tarfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torch.nn.parallel import DistributedDataParallel as DDP

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from xut.modules.pra_pixel_ar import PRAConfig, PRAPixelAR  # noqa: E402
from xut.train_helpers import (  # noqa: E402
    POST_ID_RE,
    VAL_PROMPTS,
    atomic_save_safetensors,
    cast_state_dict_floating,
    cleanup_cached_tar,
    composite_rgb,
    download_tar_xet,
    list_danbooru_shards,
    prune_old_checkpoints,
)

Image.MAX_IMAGE_PIXELS = 200_000_000
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")
PAD_ID = 0
NULL_ID = 1
BOS_ID = 2


def parse_args():
    p = argparse.ArgumentParser(description="Train PRA-L (No VAE, No TE, Tag-Prefix 1D) on Danbooru2026.")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--danbooru_repo", type=str, default="nyanko-devs/danbooru2026")
    p.add_argument("--index_dir", type=str, default="/tmp/danbooru2026_tag_vocab_index")
    p.add_argument("--meta_parquet", type=str, default="")
    p.add_argument("--vocab_size", type=int, default=65536)
    p.add_argument("--max_tag_len", type=int, default=64)
    p.add_argument("--start_shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=0)
    p.add_argument("--hf_token", type=str, default=None)

    # PRA-L config overrides
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--patch_size", type=int, default=16)
    p.add_argument("--dz", type=int, default=16)
    p.add_argument("--ar_layers", type=int, default=30)
    p.add_argument("--ar_heads", type=int, default=16)
    p.add_argument("--ar_dim", type=int, default=1024)
    p.add_argument("--ar_mlp_dim", type=int, default=2816)
    p.add_argument("--dec_layers", type=int, default=8)
    p.add_argument("--dec_heads", type=int, default=12)
    p.add_argument("--dec_dim", type=int, default=768)
    p.add_argument("--dec_mlp_dim", type=int, default=2048)
    p.add_argument("--diff_blocks", type=int, default=8)
    p.add_argument("--diff_dim", type=int, default=1024)

    # Optimization (Appendix D defaults)
    p.add_argument("--steps", type=int, default=500_000)
    p.add_argument("--batch_size", type=int, default=64, help="Per-GPU batch size")
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min_lr_ratio", type=float, default=0.05)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--warmup_steps", type=int, default=20_000)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--ema_decay", type=float, default=0.9999)
    p.add_argument("--ema_start_step", type=int, default=1000)
    p.add_argument("--cfg_drop_prob", type=float, default=0.1)
    p.add_argument("--tag_dropout", type=float, default=0.1)
    p.add_argument("--decode_workers", type=int, default=8)
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--no_lpips", action="store_true")
    p.add_argument("--seed", type=int, default=42)

    # Validation, Checkpoints, Logging
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--auto_resume", action="store_true")
    p.add_argument("--val_every_mins", type=float, default=30.0)
    p.add_argument("--save_every_mins", type=float, default=30.0)
    p.add_argument("--val_num_prompts", type=int, default=8)
    p.add_argument("--val_cfg", type=float, default=4.0)
    p.add_argument("--val_flow_steps", type=int, default=100)
    p.add_argument("--val_at_step0", action="store_true")
    p.add_argument("--keep_last_n", type=int, default=3)
    p.add_argument("--save_dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--wandb_project", type=str, default="")
    p.add_argument("--wandb_run_name", type=str, default="")
    return p.parse_args()


# ---------------------------------------------------------------------------
# 1. Mmap 1-Token-Per-Tag Danbooru2026 Index
# ---------------------------------------------------------------------------
class TagVocabIndex:
    """Memory-mapped index mapping `post_id -> uint32[]` 1-token-per-tag IDs + `vocab.json`."""

    def __init__(self, index_dir: Path):
        self.index_dir = Path(index_dir)
        self.vocab: dict[str, int] = json.loads((self.index_dir / "vocab.json").read_text(encoding="utf-8"))
        self.ids = np.load(self.index_dir / "ids.npy", mmap_mode="r")
        self.offsets = np.load(self.index_dir / "offsets.npy", mmap_mode="r")
        self._blob_file = open(self.index_dir / "tags.bin", "rb")
        self._blob = mmap.mmap(self._blob_file.fileno(), 0, access=mmap.ACCESS_READ)
        self._n = int(self.ids.shape[0])

    def __len__(self) -> int:
        return self._n

    def get(self, post_id: int) -> np.ndarray | None:
        if self._n == 0:
            return None
        idx = int(np.searchsorted(self.ids, post_id))
        if idx < self._n and int(self.ids[idx]) == post_id:
            s = int(self.offsets[idx])
            e = int(self.offsets[idx + 1])
            return np.frombuffer(self._blob[s * 4 : e * 4], dtype=np.uint32).copy()
        return None

    def encode_tag_strings(self, tags: list[str]) -> list[int]:
        out = []
        for t in tags:
            k = t.strip().lower().replace(" ", "_")
            tid = self.vocab.get(k)
            if tid is not None:
                out.append(tid)
        return out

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
    def build_if_needed(
        cls,
        index_dir: Path,
        danbooru_repo: str,
        vocab_size: int = 65536,
        meta_parquet: str = "",
        hf_token: str | None = None,
    ):
        index_dir = Path(index_dir)
        meta_p = index_dir / "index_meta.json"
        if (
            meta_p.is_file()
            and (index_dir / "vocab.json").is_file()
            and (index_dir / "ids.npy").is_file()
            and (index_dir / "offsets.npy").is_file()
            and (index_dir / "tags.bin").is_file()
        ):
            try:
                m = json.loads(meta_p.read_text(encoding="utf-8"))
                if int(m.get("vocab_size", 0)) == int(vocab_size):
                    print(f"[vocab] Using cached tag index at {index_dir} ({m.get('count', 0):,} posts)", flush=True)
                    return
            except Exception:
                pass

        import pyarrow.parquet as pq

        if meta_parquet and Path(meta_parquet).is_file():
            pq_path = meta_parquet
        else:
            print(f"[vocab] Downloading metadata/posts-snapshot.parquet from {danbooru_repo}...", flush=True)
            pq_path = hf_hub_download(
                repo_id=danbooru_repo,
                filename="metadata/posts-snapshot.parquet",
                repo_type="dataset",
                token=hf_token,
            )

        pf = pq.ParquetFile(pq_path)
        avail = set(pf.schema_arrow.names)
        cols = [
            c
            for c in (
                "id",
                "created_at",
                "rating",
                "score",
                "tag_string_artist",
                "tag_string_character",
                "tag_string_copyright",
                "tag_string_general",
            )
            if c in avail
        ]

        print("[vocab] Pass 1/2: Counting Danbooru2026 tag frequencies...", flush=True)
        t0 = time.time()
        counts: Counter[str] = Counter()
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=[c for c in cols if c != "id"])
            for col_name in ("tag_string_character", "tag_string_copyright", "tag_string_artist", "tag_string_general"):
                if col_name not in avail:
                    continue
                for s in tbl[col_name].to_pylist():
                    if s:
                        counts.update(s.split())

        vocab: dict[str, int] = {"<pad>": PAD_ID, "<null>": NULL_ID, "<bos_img>": BOS_ID}
        # Reserve meta tags (rating & year buckets)
        for meta_t in ("rating:g", "rating:s", "rating:q", "rating:e", "year:newest", "year:recent", "year:mid", "year:early", "year:old"):
            if len(vocab) < vocab_size:
                vocab[meta_t] = len(vocab)

        for tag, _ in counts.most_common(vocab_size - len(vocab)):
            if tag not in vocab:
                vocab[tag] = len(vocab)
            if len(vocab) >= vocab_size:
                break

        print(f"[vocab] Built {len(vocab):,}-token vocabulary in {time.time() - t0:.1f}s. Pass 2/2: Packing posts...", flush=True)
        index_dir.mkdir(parents=True, exist_ok=True)
        raw_ids: list[np.ndarray] = []
        raw_lens: list[np.ndarray] = []
        unsorted_blob = index_dir / "tags_unsorted.bin.tmp"

        with open(unsorted_blob, "wb") as bf:
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=cols)
                ids = tbl["id"].to_pylist()
                n_rg = len(ids)
                ratings = tbl["rating"].to_pylist() if "rating" in avail else [""] * n_rg
                arts = tbl["tag_string_artist"].to_pylist() if "tag_string_artist" in avail else [""] * n_rg
                chars = tbl["tag_string_character"].to_pylist() if "tag_string_character" in avail else [""] * n_rg
                copys = tbl["tag_string_copyright"].to_pylist() if "tag_string_copyright" in avail else [""] * n_rg
                gens = tbl["tag_string_general"].to_pylist() if "tag_string_general" in avail else [""] * n_rg
                createds = tbl["created_at"].to_pylist() if "created_at" in avail else [None] * n_rg

                rg_ids: list[int] = []
                rg_lens: list[int] = []
                rg_tokens: list[int] = []

                for pid, rat, art, ch, cp, gn, cr in zip(ids, ratings, arts, chars, copys, gens, createds):
                    toks: list[int] = []
                    rat_l = (rat or "").lower()
                    if f"rating:{rat_l}" in vocab:
                        toks.append(vocab[f"rating:{rat_l}"])
                    yr = None
                    if cr is not None:
                        yr = int(cr.year) if hasattr(cr, "year") else int(str(cr)[:4])
                    if yr is not None:
                        yk = "year:newest" if yr >= 2024 else ("year:recent" if yr >= 2021 else ("year:mid" if yr >= 2017 else ("year:early" if yr >= 2013 else "year:old")))
                        if yk in vocab:
                            toks.append(vocab[yk])
                    for group_s in (ch, cp, art, gn):
                        if not group_s:
                            continue
                        for t in group_s.split():
                            tid = vocab.get(t)
                            if tid is not None:
                                toks.append(tid)
                    if not toks:
                        continue
                    rg_ids.append(int(pid))
                    rg_lens.append(len(toks))
                    rg_tokens.extend(toks)

                if rg_ids:
                    arr_tok = np.asarray(rg_tokens, dtype=np.uint32)
                    bf.write(arr_tok.tobytes())
                    raw_ids.append(np.asarray(rg_ids, dtype=np.int64))
                    raw_lens.append(np.asarray(rg_lens, dtype=np.uint32))

        ids_all = np.concatenate(raw_ids)
        lens_all = np.concatenate(raw_lens)
        del raw_ids, raw_lens

        if np.all(ids_all[:-1] <= ids_all[1:]):
            off_arr = np.empty(len(ids_all) + 1, dtype=np.uint64)
            off_arr[0] = 0
            np.cumsum(lens_all, dtype=np.uint64, out=off_arr[1:])
            os.replace(unsorted_blob, index_dir / "tags.bin")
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

            blob_tmp = index_dir / "tags.bin.tmp"
            with open(unsorted_blob, "rb") as sf, open(blob_tmp, "wb") as df:
                smm = mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ)
                try:
                    buf = bytearray()
                    for idx_i in order.tolist():
                        s_b = int(src_off[idx_i]) * 4
                        e_b = int(src_off[idx_i + 1]) * 4
                        buf.extend(smm[s_b:e_b])
                        if len(buf) >= 16 * 1024 * 1024:
                            df.write(buf)
                            buf.clear()
                    if buf:
                        df.write(buf)
                finally:
                    smm.close()
            unsorted_blob.unlink(missing_ok=True)
            os.replace(blob_tmp, index_dir / "tags.bin")

        np.save(index_dir / "ids.npy.tmp", ids_all)
        np.save(index_dir / "offsets.npy.tmp", off_arr)
        os.replace(index_dir / "ids.npy.tmp.npy", index_dir / "ids.npy")
        os.replace(index_dir / "offsets.npy.tmp.npy", index_dir / "offsets.npy")
        (index_dir / "vocab.json.tmp").write_text(json.dumps(vocab), encoding="utf-8")
        os.replace(index_dir / "vocab.json.tmp", index_dir / "vocab.json")
        meta_p.write_text(
            json.dumps({"vocab_size": int(vocab_size), "actual_vocab": len(vocab), "count": int(len(ids_all))}, indent=2),
            encoding="utf-8",
        )
        print(f"[vocab] Packed {len(ids_all):,} posts in {time.time() - t0:.1f}s -> {index_dir}", flush=True)


# ---------------------------------------------------------------------------
# 2. Streaming Real Danbooru2026 Image + Tag Batch Producer
# ---------------------------------------------------------------------------
def _decode_crop_256(raw_bytes: bytes, raw_tags: np.ndarray, image_size: int, max_tag_len: int, tag_dropout: float, cfg_drop_prob: float):
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            img = composite_rgb(img)
            w, h = img.size
            scale = float(image_size) / float(min(w, h))
            nw = max(image_size, int(round(w * scale)))
            nh = max(image_size, int(round(h * scale)))
            if nw != w or nh != h:
                img = img.resize((nw, nh), Image.Resampling.BILINEAR, reducing_gap=3.0)
            x0 = random.randint(0, nw - image_size) if nw > image_size else 0
            y0 = random.randint(0, nh - image_size) if nh > image_size else 0
            crop = img.crop((x0, y0, x0 + image_size, y0 + image_size))
        arr = np.asarray(crop, dtype=np.uint8).transpose(2, 0, 1).copy()  # [3, 256, 256]

        if random.random() < cfg_drop_prob:
            t_vec = np.full((max_tag_len,), PAD_ID, dtype=np.int64)
            t_vec[0] = NULL_ID
        else:
            t_list = raw_tags.tolist()
            if len(t_list) > 2:
                head, tail = t_list[:2], t_list[2:]
                random.shuffle(tail)
                t_list = head + tail
            if tag_dropout > 0.0 and len(t_list) > 3:
                kept = [t for t in t_list if random.random() > tag_dropout]
                if kept:
                    t_list = kept
            t_list = t_list[:max_tag_len]
            t_vec = np.full((max_tag_len,), PAD_ID, dtype=np.int64)
            t_vec[: len(t_list)] = t_list
        return arr, t_vec
    except Exception:
        return None


def stream_danbooru_batches(
    index: TagVocabIndex,
    danbooru_repo: str,
    shard_paths: list[str],
    batch_size: int,
    image_size: int,
    max_tag_len: int,
    tag_dropout: float,
    cfg_drop_prob: float,
    decode_workers: int,
    rank: int,
    world_size: int,
    seed: int,
    hf_token: str | None,
):
    q: queue.Queue = queue.Queue(maxsize=4)
    stop_ev = threading.Event()

    def _worker():
        rng = random.Random(seed + rank * 997)
        dl_pool = ThreadPoolExecutor(max_workers=1)
        dec_pool = ThreadPoolExecutor(max_workers=max(1, decode_workers))
        epoch = 0
        try:
            while not stop_ev.is_set():
                my_shards = [s for i, s in enumerate(shard_paths) if i % world_size == rank]
                if not my_shards:
                    my_shards = list(shard_paths)
                rng.shuffle(my_shards)

                next_fut = dl_pool.submit(download_tar_xet, danbooru_repo, my_shards[0], hf_token)
                buf_imgs: list[np.ndarray] = []
                buf_tags: list[np.ndarray] = []

                for s_idx, rel_shard in enumerate(my_shards):
                    if stop_ev.is_set():
                        break
                    local_tar = next_fut.result()
                    if s_idx + 1 < len(my_shards):
                        next_fut = dl_pool.submit(download_tar_xet, danbooru_repo, my_shards[s_idx + 1], hf_token)
                    else:
                        next_fut = None

                    raw_jobs: list[tuple[bytes, np.ndarray]] = []
                    try:
                        with tarfile.open(local_tar, "r") as tf:
                            for member in tf:
                                if stop_ev.is_set():
                                    break
                                if not member.isfile() or not member.name.lower().endswith(IMG_EXTS):
                                    continue
                                m = POST_ID_RE.search(Path(member.name).stem)
                                if not m:
                                    continue
                                t_arr = index.get(int(m.group(1)))
                                if t_arr is None or t_arr.size == 0:
                                    continue
                                f_obj = tf.extractfile(member)
                                if f_obj is None:
                                    continue
                                raw_jobs.append((f_obj.read(), t_arr))
                                if len(raw_jobs) >= 256:
                                    futs = [
                                        dec_pool.submit(
                                            _decode_crop_256,
                                            rb,
                                            ta,
                                            image_size,
                                            max_tag_len,
                                            tag_dropout,
                                            cfg_drop_prob,
                                        )
                                        for rb, ta in raw_jobs
                                    ]
                                    raw_jobs.clear()
                                    for ft in futs:
                                        res = ft.result()
                                        if res is not None:
                                            buf_imgs.append(res[0])
                                            buf_tags.append(res[1])
                                            if len(buf_imgs) >= batch_size:
                                                b_i = torch.from_numpy(np.stack(buf_imgs[:batch_size], axis=0))
                                                b_t = torch.from_numpy(np.stack(buf_tags[:batch_size], axis=0))
                                                del buf_imgs[:batch_size], buf_tags[:batch_size]
                                                while not stop_ev.is_set():
                                                    try:
                                                        q.put((b_i, b_t), timeout=0.5)
                                                        break
                                                    except queue.Full:
                                                        continue
                        if raw_jobs and not stop_ev.is_set():
                            futs = [
                                dec_pool.submit(
                                    _decode_crop_256,
                                    rb,
                                    ta,
                                    image_size,
                                    max_tag_len,
                                    tag_dropout,
                                    cfg_drop_prob,
                                )
                                for rb, ta in raw_jobs
                            ]
                            raw_jobs.clear()
                            for ft in futs:
                                res = ft.result()
                                if res is not None:
                                    buf_imgs.append(res[0])
                                    buf_tags.append(res[1])
                                    if len(buf_imgs) >= batch_size:
                                        b_i = torch.from_numpy(np.stack(buf_imgs[:batch_size], axis=0))
                                        b_t = torch.from_numpy(np.stack(buf_tags[:batch_size], axis=0))
                                        del buf_imgs[:batch_size], buf_tags[:batch_size]
                                        while not stop_ev.is_set():
                                            try:
                                                q.put((b_i, b_t), timeout=0.5)
                                                break
                                            except queue.Full:
                                                continue
                    finally:
                        cleanup_cached_tar(local_tar)
                epoch += 1
        except Exception as exc:
            q.put(exc)
        finally:
            dl_pool.shutdown(wait=False)
            dec_pool.shutdown(wait=False)

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    try:
        while True:
            item = q.get()
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop_ev.set()


# ---------------------------------------------------------------------------
# 3. Helpers: LR Schedule, EMA, Validation, Checkpointing
# ---------------------------------------------------------------------------
def lr_mult(step: int, warmup_steps: int, total_steps: int, min_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def update_ema(ema_sd: dict[str, torch.Tensor], raw_model: PRAPixelAR, decay: float):
    for k, v in raw_model.state_dict().items():
        if k in ema_sd and v.is_floating_point():
            ema_sd[k].mul_(decay).add_(v.detach().float().cpu(), alpha=1.0 - decay)


def make_image_grid(imgs: list[Image.Image], cols: int = 4) -> Image.Image:
    w, h = imgs[0].size
    rows = math.ceil(len(imgs) / cols)
    grid = Image.new("RGB", (cols * w, rows * h), (0, 0, 0))
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        grid.paste(im, (c * w, r * h))
    return grid


@torch.no_grad()
def run_validation(
    raw_model: PRAPixelAR,
    ema_sd: dict[str, torch.Tensor] | None,
    val_tag_ids: torch.Tensor,
    args,
    out_dir: Path,
    step: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    wandb_run=None,
):
    raw_model.eval()
    backup_sd = None
    if ema_sd is not None and step >= args.ema_start_step:
        backup_sd = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
        raw_model.load_state_dict({k: v.to(device=device) for k, v in ema_sd.items()}, strict=False)

    print(
        f"[val] Step {step}: sequential rollout {val_tag_ids.size(0)} images @ {args.image_size}px "
        f"(flow_steps={args.val_flow_steps}, CFG={args.val_cfg})...",
        flush=True,
    )
    t0 = time.time()
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        gen_imgs = raw_model.sample(
            val_tag_ids.to(device),
            cfg_scale=args.val_cfg,
            flow_steps=args.val_flow_steps,
            seed=args.seed,
        )

    if backup_sd is not None:
        raw_model.load_state_dict(backup_sd, strict=False)
        del backup_sd

    gen_imgs = (gen_imgs.float() / 2.0 + 0.5).clamp(0.0, 1.0)
    arrs = (gen_imgs.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype("uint8")
    pils = [Image.fromarray(a) for a in arrs]
    grid = make_image_grid(pils, cols=4)

    val_dir = out_dir / "val"
    val_dir.mkdir(parents=True, exist_ok=True)
    grid_path = val_dir / f"val_step_{step:07d}.png"
    grid.save(grid_path)
    print(f"[val] Saved {grid_path} in {time.time() - t0:.1f}s", flush=True)

    if wandb_run is not None:
        import wandb

        wandb_run.log({"val/grid": wandb.Image(grid, caption=f"step {step}")}, step=step)

    raw_model.train()


def save_checkpoint(
    raw_model: PRAPixelAR,
    ema_sd: dict[str, torch.Tensor] | None,
    out_dir: Path,
    step: int,
    save_dtype: torch.dtype | None,
    keep_last_n: int,
):
    raw_sd = {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}
    raw_sd = cast_state_dict_floating(raw_sd, save_dtype)

    step_path = out_dir / f"pra_l_step_{step:07d}.safetensors"
    latest_path = out_dir / "pra_l_latest.safetensors"
    atomic_save_safetensors(raw_sd, step_path)
    atomic_save_safetensors(raw_sd, latest_path)

    meta_json = json.dumps({"step": int(step), "time": time.time()}, indent=2)
    step_path.with_suffix(".json").write_text(meta_json, encoding="utf-8")
    latest_path.with_suffix(".json").write_text(meta_json, encoding="utf-8")

    if ema_sd is not None:
        ema_save = cast_state_dict_floating(ema_sd, save_dtype)
        atomic_save_safetensors(ema_save, out_dir / "pra_l_ema_latest.safetensors")

    removed = prune_old_checkpoints(out_dir, keep_last_n=keep_last_n, prefix="pra_l_step_")
    for rp in removed:
        (out_dir / rp).with_suffix(".json").unlink(missing_ok=True)
    print(f"[ckpt] Saved {step_path.name} (pruned {len(removed)} old)", flush=True)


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
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    save_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.save_dtype]

    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = args.hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)

    # 1. Build/Load 1-token-per-tag Danbooru2026 mmap index on rank 0
    index_dir = Path(args.index_dir)
    if rank == 0:
        TagVocabIndex.build_if_needed(
            index_dir=index_dir,
            danbooru_repo=args.danbooru_repo,
            vocab_size=args.vocab_size,
            meta_parquet=args.meta_parquet,
            hf_token=hf_token,
        )
    if is_ddp:
        dist.barrier()
    index = TagVocabIndex(index_dir)
    shard_paths = list_danbooru_shards(
        args.danbooru_repo, start_shard=args.start_shard, num_shards=args.num_shards, hf_token=hf_token
    )
    if rank == 0:
        print(
            f"[init] PRA-L | world_size={world_size} | vocab={len(index.vocab):,} | "
            f"posts={len(index):,} | shards={len(shard_paths)}",
            flush=True,
        )

    # 2. Build PRA-L Model (No VAE, No TE!)
    cfg = PRAConfig(
        image_size=args.image_size,
        patch_size=args.patch_size,
        dz=args.dz,
        vocab_size=args.vocab_size,
        ar_layers=args.ar_layers,
        ar_heads=args.ar_heads,
        ar_dim=args.ar_dim,
        ar_mlp_dim=args.ar_mlp_dim,
        dec_layers=args.dec_layers,
        dec_heads=args.dec_heads,
        dec_dim=args.dec_dim,
        dec_mlp_dim=args.dec_mlp_dim,
        diff_blocks=args.diff_blocks,
        diff_dim=args.diff_dim,
    )
    raw_model = PRAPixelAR(cfg).to(device)
    raw_model.set_grad_ckpt(args.grad_ckpt)

    start_step = 0
    resume_file = args.resume
    if not resume_file and args.auto_resume:
        cand = out_dir / "pra_l_latest.safetensors"
        if cand.is_file():
            resume_file = str(cand)
    if resume_file and Path(resume_file).is_file():
        sd = load_file(resume_file, device="cpu")
        raw_model.load_state_dict(sd, strict=True)
        mp = Path(resume_file).with_suffix(".json")
        if mp.is_file():
            try:
                start_step = int(json.loads(mp.read_text(encoding="utf-8")).get("step", 0))
            except Exception:
                pass
        if rank == 0:
            print(f"[init] Resumed PRA-L from {resume_file} (step={start_step})", flush=True)

    if rank == 0:
        tot_m = sum(p.numel() for p in raw_model.parameters()) / 1e6
        print(f"[model] PRA-L total params: {tot_m:.2f}M", flush=True)

    model = DDP(raw_model, device_ids=[local_rank]) if is_ddp else raw_model

    # LPIPS perceptual loss (VGG)
    lpips_fn = None
    if not args.no_lpips:
        import lpips

        lpips_fn = lpips.LPIPS(net="vgg").to(device).eval()
        lpips_fn.requires_grad_(False)

    # 3. Optimizer & EMA (Appendix D: AdamW lr=3e-4, betas=(0.9, 0.95), wd=0.05)
    decay_params = []
    no_decay_params = []
    for name, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name or "emb" in name or "pos" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": args.weight_decay}, {"params": no_decay_params, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    ema_sd = None
    if rank == 0 and args.ema_decay > 0.0:
        ema_p = out_dir / "pra_l_ema_latest.safetensors"
        if start_step > 0 and ema_p.is_file():
            ema_sd = {k: v.float().cpu() for k, v in load_file(str(ema_p), device="cpu").items()}
        else:
            ema_sd = {k: v.detach().float().cpu().clone() for k, v in raw_model.state_dict().items() if v.is_floating_point()}

    # Validation tag IDs (1 token per tag from VAL_PROMPTS)
    val_tag_rows = []
    for vp in VAL_PROMPTS[: args.val_num_prompts]:
        tids = index.encode_tag_strings([t.strip() for t in vp.split(",") if t.strip()])[: args.max_tag_len]
        row = [PAD_ID] * args.max_tag_len
        row[: len(tids)] = tids
        val_tag_rows.append(row)
    val_tag_ids = torch.tensor(val_tag_rows, dtype=torch.long)

    wandb_run = None
    if rank == 0 and args.wandb_project:
        import wandb

        wandb_run = wandb.init(project=args.wandb_project, name=args.wandb_run_name or None, config=vars(args))

    if rank == 0 and args.val_at_step0 and start_step == 0:
        run_validation(raw_model, ema_sd, val_tag_ids, args, out_dir, 0, device, amp_dtype, wandb_run)
    if is_ddp:
        dist.barrier()

    # 4. Main Training Loop
    model.train()
    data_iter = iter(
        stream_danbooru_batches(
            index=index,
            danbooru_repo=args.danbooru_repo,
            shard_paths=shard_paths,
            batch_size=args.batch_size,
            image_size=args.image_size,
            max_tag_len=args.max_tag_len,
            tag_dropout=args.tag_dropout,
            cfg_drop_prob=args.cfg_drop_prob,
            decode_workers=args.decode_workers,
            rank=rank,
            world_size=world_size,
            seed=args.seed + start_step,
            hf_token=hf_token,
        )
    )

    last_val_t = time.time()
    last_save_t = time.time()
    t_log = time.time()
    acc_metrics = {"loss": 0.0, "loss_ar": 0.0, "loss_rec": 0.0, "loss_lpips": 0.0, "loss_repr": 0.0}
    log_n = 0

    for step in range(start_step + 1, args.steps + 1):
        mult = lr_mult(step - 1, args.warmup_steps, args.steps, args.min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = args.lr * mult

        optimizer.zero_grad(set_to_none=True)
        step_m = {k: 0.0 for k in acc_metrics}

        for micro in range(args.grad_accum):
            img_u8, tag_ids = next(data_iter)
            img = img_u8.to(device=device, dtype=torch.float32, non_blocking=True).mul_(1.0 / 127.5).sub_(1.0)
            tag_ids = tag_ids.to(device=device, non_blocking=True)

            sync_ctx = model.no_sync() if (is_ddp and micro < args.grad_accum - 1) else torch.enable_grad()
            with sync_ctx:
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    loss, m = model(img, tag_ids, lpips_fn=lpips_fn)
                (loss / float(args.grad_accum)).backward()

            for k in step_m:
                step_m[k] += m[k] / float(args.grad_accum)

        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm).item())
        optimizer.step()

        if rank == 0 and ema_sd is not None and step >= args.ema_start_step:
            update_ema(ema_sd, raw_model, args.ema_decay)

        for k in acc_metrics:
            acc_metrics[k] += step_m[k]
        log_n += 1

        if rank == 0 and (step % args.log_every == 0 or step == start_step + 1):
            dt = max(1e-3, time.time() - t_log)
            sps = log_n / dt
            avgs = {k: v / log_n for k, v in acc_metrics.items()}
            peak_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
            print(
                f"[PRA-L {step:07d}/{args.steps}] loss={avgs['loss']:.4f} "
                f"(ar={avgs['loss_ar']:.4f}, rec={avgs['loss_rec']:.4f}, lpips={avgs['loss_lpips']:.4f}, repr={avgs['loss_repr']:.4f}) | "
                f"gn={gn:.2f} | lr={args.lr * mult:.2e} | {sps:.2f} st/s | peak={peak_gb:.1f}GB",
                flush=True,
            )
            if wandb_run is not None:
                wandb_run.log({f"train/{k}": v for k, v in avgs.items()} | {"train/gn": gn, "train/lr": args.lr * mult}, step=step)
            for k in acc_metrics:
                acc_metrics[k] = 0.0
            log_n = 0
            t_log = time.time()

        now = time.time()
        do_val = 1 if (rank == 0 and args.val_every_mins > 0 and (now - last_val_t) >= args.val_every_mins * 60.0) else 0
        do_save = 1 if (rank == 0 and args.save_every_mins > 0 and (now - last_save_t) >= args.save_every_mins * 60.0) else 0
        if is_ddp:
            flags = torch.tensor([do_val, do_save], device=device, dtype=torch.int32)
            dist.broadcast(flags, src=0)
            do_val, do_save = int(flags[0].item()), int(flags[1].item())

        if do_val:
            if rank == 0:
                run_validation(raw_model, ema_sd, val_tag_ids, args, out_dir, step, device, amp_dtype, wandb_run)
                last_val_t = time.time()
            if is_ddp:
                dist.barrier()
        if do_save:
            if rank == 0:
                save_checkpoint(raw_model, ema_sd, out_dir, step, save_dtype, args.keep_last_n)
                last_save_t = time.time()
            if is_ddp:
                dist.barrier()

    if rank == 0:
        save_checkpoint(raw_model, ema_sd, out_dir, args.steps, save_dtype, args.keep_last_n)
        if wandb_run is not None:
            wandb_run.finish()
    index.close()
    if is_ddp:
        dist.destroy_process_group()
    gc.collect()


if __name__ == "__main__":
    main()
