"""
v2 Resumable multi-GPU RunPod WebDataset generator for Anima-Turbo v1.1 distillation datasets.

Generates 80 shards from `data-0120.tar` to `data-0199.tar` (1,200,000 images at 15k/shard)
as an EXACT, 100%-disjoint deterministic continuation of `runpod_gen_anima_wds.py` (which
generated shards `0000..0119` with `--seed 42 --shard-size 15000`).

Key v2 improvements over `runpod_gen_anima_wds.py`:
  - `--start-shard 120 --num-shards 80` means `80` shards (`120..199` inclusive), NOT an end index!
  - Exact RNG-preserving fast skip over shards `0000..0119` using Parquet row-group metadata
    so manifests `0120..0199` have ZERO overlapping Danbooru post IDs with `0000..0119` and
    generate in seconds without downloading skipped Parquet row groups!
  - Full crash-safe resume: checks HF repo (`Shio-Koube/Anima-gen`) and skips already-uploaded tars.

Usage (default: 80 shards 0120..0199 -> Shio-Koube/Anima-gen):
    export HF_TOKEN=hf_...
    HF_XET_HIGH_PERFORMANCE=1 python3 -u scripts/runpod_gen_anima_wds_v2.py \
        --hf-repo Shio-Koube/Anima-gen \
        --start-shard 120 \
        --num-shards 80 \
        --shard-size 15000 \
        --steps 8 \
        --batch-size 64 \
        --cfg 1.0 \
        --vae-chunk 16 \
        --work-dir /data/anima_wds
"""

import argparse
import io
import json
import math
import multiprocessing as mp
import os
import random
import re
import shutil
import tarfile
import time
from collections import defaultdict
from pathlib import Path


# Shortest side = 512 (all 32-divisible for Anima + EQ-SDXL + FLUX.2 VAE + HDM)
AR_BUCKETS_512 = [
    (512, 896),  # ~9:16
    (512, 768),  # 2:3
    (512, 672),  # ~3:4
    (512, 512),  # 1:1
    (672, 512),  # ~4:3
    (768, 512),  # 3:2
    (896, 512),  # ~16:9
]

NEG_PROMPT_AESTHETIC = (
    "worst quality, low quality, artist name, blurry, jpeg artifacts, chromatic aberration, watermark"
)
NEG_PROMPT_BASE = (
    "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration, watermark"
)

COUNT_RE = re.compile(r"^([1-6]\+?(girl|boy|other)s?|multiple_(girls|boys|others)|no_humans)$")
KAOMOJI = set("^><=;:")


def _format_anima_prompt(row: dict, aesthetic_mode: bool = True, max_general_tags: int = 40) -> str:
    def clean(tag: str) -> str:
        t = tag.strip().lower()
        return t if any(ch in t for ch in KAOMOJI) else t.replace("_", " ")

    sections = []
    year = row.get("year")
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

    if aesthetic_mode:
        sections.extend(["masterpiece", "best quality", "highres"])
    else:
        sections.extend(["masterpiece", "best quality", "score_7", "highres"])

    rating_map = {"g": "safe", "s": "sensitive", "q": "nsfw", "e": "explicit"}
    if row.get("rating") in rating_map:
        sections.append(rating_map[row["rating"]])

    raw_gen = [t for t in (row.get("tag_string_general") or "").split() if t]
    counts, gens = [], []
    for t in raw_gen:
        (counts if COUNT_RE.match(t) else gens).append(clean(t))

    sections.extend(counts)
    sections.extend(clean(t) for t in (row.get("tag_string_character") or "").split() if t)
    sections.extend(clean(t) for t in (row.get("tag_string_copyright") or "").split() if t)
    sections.extend(f"@{clean(t)}" for t in (row.get("tag_string_artist") or "").split() if t)
    sections.extend(gens[:max_general_tags])
    return ", ".join(sections)


def _snap_ar(orig_w: int, orig_h: int, target_res: int = 512) -> tuple[int, int]:
    scale = target_res / 512.0
    buckets = [
        (int(round(w * scale / 16)) * 16, int(round(h * scale / 16)) * 16)
        for w, h in AR_BUCKETS_512
    ]
    if not orig_w or not orig_h:
        return (target_res, target_res)
    log_ar = math.log(orig_w / orig_h)
    return min(buckets, key=lambda bh: abs(math.log(bh[0] / bh[1]) - log_ar))


def _convert_anima_comfy_transformer_sd(raw_sd):
    stripped = {
        (k[len("model.diffusion_model."):] if k.startswith("model.diffusion_model.") else k): v
        for k, v in raw_sd.items()
    }
    from diffusers.loaders.single_file_utils import convert_cosmos_transformer_checkpoint_to_diffusers

    converted = convert_cosmos_transformer_checkpoint_to_diffusers(stripped)
    return {
        (k[len("model.diffusion_model."):] if k.startswith("model.diffusion_model.") else k): v
        for k, v in converted.items()
    }


def _advance_rng_for_shuffle(rng: random.Random, length: int) -> None:
    """
    Advance `rng` by the EXACT same `_randbelow` sequence as `rng.shuffle(seq)` of size `length`,
    so skipped row groups preserve bit-for-bit RNG parity with v1 without downloading their columns!
    """
    randbelow = rng._randbelow
    for i in range(length - 1, 0, -1):
        randbelow(i + 1)


def compute_shard_ids(start_shard: int, num_shards: int) -> list[int]:
    """Return exact list of `num_shards` shard IDs starting at `start_shard` (e.g. 120..199)."""
    assert start_shard >= 0, f"start_shard must be >= 0, got {start_shard}"
    assert num_shards > 0, f"num_shards must be > 0, got {num_shards}"
    return list(range(start_shard, start_shard + num_shards))


def prepare_and_plan(args) -> tuple[str, list[int]]:
    import fsspec
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    shard_ids = compute_shard_ids(args.start_shard, args.num_shards)
    end_shard_excl = args.start_shard + args.num_shards
    print(
        f"[v2] Target shard range: {shard_ids[0]:04d}..{shard_ids[-1]:04d} "
        f"({len(shard_ids)} shards x {args.shard_size:,} = {len(shard_ids) * args.shard_size:,} images)",
        flush=True,
    )

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    hf_repo = args.hf_repo
    if "/" not in hf_repo:
        username = api.whoami()["name"]
        hf_repo = f"{username}/{hf_repo}"
    api.create_repo(repo_id=hf_repo, repo_type="dataset", exist_ok=True, private=True)

    hf_files = set(api.list_repo_files(repo_id=hf_repo, repo_type="dataset"))
    hf_tars = {f for f in hf_files if f.startswith("shards/data-") and f.endswith(".tar")}

    work_dir = Path(args.work_dir)
    manifests_dir = work_dir / "manifests"
    shards_dir = work_dir / "shards"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)

    # Upload any leftover local shards first
    for p in sorted(shards_dir.glob("data-*.tar")):
        rel = f"shards/{p.name}"
        if rel not in hf_tars:
            print(f"[resume] Uploading leftover local shard {p.name}...", flush=True)
            api.upload_file(
                path_or_fileobj=str(p),
                path_in_repo=rel,
                repo_id=hf_repo,
                repo_type="dataset",
                commit_message=f"Add {p.name}",
            )
            hf_tars.add(rel)
        p.unlink(missing_ok=True)

    needed_manifests = [
        sid for sid in shard_ids
        if f"shards/data-{sid:04d}.tar" not in hf_tars
        and not (manifests_dir / f"shard-{sid:04d}.jsonl").exists()
    ]
    if needed_manifests:
        skip_count = args.start_shard * args.shard_size
        end_count = end_shard_excl * args.shard_size
        slice_needed = end_count - skip_count
        print(
            f"[v2] Sampling Danbooru2026 rows [{skip_count:,} .. {end_count:,}) "
            f"for {len(needed_manifests)} missing manifests in {shard_ids[0]:04d}..{shard_ids[-1]:04d} "
            f"(seed={args.seed}, exact disjoint continuation of 0000..{args.start_shard - 1:04d})...",
            flush=True,
        )
        rng = random.Random(args.seed)
        url = (
            "https://huggingface.co/datasets/nyanko-devs/danbooru2026/"
            "resolve/main/metadata/posts-snapshot.parquet"
        )
        cols = [
            "id", "created_at", "score", "rating", "image_width", "image_height",
            "tag_string_artist", "tag_string_character", "tag_string_copyright", "tag_string_general",
        ]
        fs = fsspec.filesystem("https")
        picked_slice: list[dict] = []
        seen = 0

        with fs.open(url, "rb") as f:
            pf = pq.ParquetFile(f)
            rgs = list(range(max(0, pf.num_row_groups - 90), pf.num_row_groups))
            rng.shuffle(rgs)

            def _collect_from_rgs(rg_list: list[int]):
                nonlocal seen
                for rg in rg_list:
                    if seen >= end_count:
                        break
                    rg_rows = int(pf.metadata.row_group(rg).num_rows)
                    # Fast RNG-exact skip when entire row group precedes [skip_count, end_count)
                    if seen + rg_rows <= skip_count:
                        _advance_rng_for_shuffle(rng, rg_rows)
                        seen += rg_rows
                        continue

                    tbl = pf.read_row_group(rg, columns=cols)
                    rows = tbl.to_pylist()
                    rng.shuffle(rows)
                    lo = max(0, skip_count - seen)
                    hi = min(len(rows), end_count - seen)
                    for row in rows[lo:hi]:
                        created = row.get("created_at")
                        row["year"] = created.year if (created is not None and hasattr(created, "year")) else None
                        row.pop("created_at", None)
                        picked_slice.append(row)
                    seen += len(rows)

            _collect_from_rgs(rgs)
            if seen < end_count and pf.num_row_groups > 90:
                extra_rgs = list(range(0, pf.num_row_groups - 90))
                rng.shuffle(extra_rgs)
                _collect_from_rgs(extra_rgs)

        print(
            f"[v2] Collected {len(picked_slice):,} / {slice_needed:,} disjoint prompts (global cursor={seen:,}).",
            flush=True,
        )
        written = 0
        for local_idx, sid in enumerate(shard_ids):
            mpath = manifests_dir / f"shard-{sid:04d}.jsonl"
            if mpath.exists():
                continue
            chunk = picked_slice[local_idx * args.shard_size : (local_idx + 1) * args.shard_size]
            if not chunk:
                break
            tmp_m = manifests_dir / f"shard-{sid:04d}.jsonl.tmp"
            with open(tmp_m, "w", encoding="utf-8") as mf:
                for r in chunk:
                    mf.write(json.dumps(r, ensure_ascii=False) + "\n")
            os.replace(tmp_m, mpath)
            written += 1
        print(f"[v2] Wrote {written} manifest(s) in range shard-{shard_ids[0]:04d}..shard-{shard_ids[-1]:04d}.jsonl.", flush=True)

    todo = [
        sid for sid in shard_ids
        if f"shards/data-{sid:04d}.tar" not in hf_tars
        and (manifests_dir / f"shard-{sid:04d}.jsonl").exists()
    ]
    already_in_range = sum(1 for sid in shard_ids if f"shards/data-{sid:04d}.tar" in hf_tars)
    print(f"Target HF repo: {hf_repo}", flush=True)
    if todo:
        print(
            f"[v2] Resume check: {already_in_range}/{len(shard_ids)} target shards already on HF "
            f"({len(hf_tars)} total in repo), {len(todo)} todo ({todo[0]:04d}..{todo[-1]:04d}).",
            flush=True,
        )
    else:
        print(f"[v2] All {len(shard_ids)} shards ({shard_ids[0]:04d}..{shard_ids[-1]:04d}) already on HF!", flush=True)
    return hf_repo, todo


def gpu_worker(gpu_id: int, shard_queue: mp.Queue, upload_queue: mp.Queue, args_dict: dict):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    import torch
    from diffusers import DiffusionPipeline
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    variant = args_dict["variant"]
    print(f"[GPU {gpu_id}] Loading Anima ({variant})...", flush=True)
    if variant == "turbo":
        pipe = DiffusionPipeline.from_pretrained(
            "CalamitousFelicitousness/Anima-1.0-Aesthetic-Diffusers",
            custom_pipeline="CalamitousFelicitousness/Anima-1.0-Aesthetic-Diffusers",
            trust_remote_code=True,
            dtype=torch.bfloat16,
        )
        ckpt = hf_hub_download(
            "circlestone-labs/Anima",
            "split_files/diffusion_models/anima-turbo-v1.1.safetensors",
        )
        raw_sd = load_file(ckpt, device="cpu")
        adapter_sd, trns_raw = {}, {}
        for k, v in raw_sd.items():
            clean = k[len("model.diffusion_model."):] if k.startswith("model.diffusion_model.") else k
            if clean.startswith("llm_adapter."):
                adapter_sd[clean[len("llm_adapter."):]] = v
            else:
                trns_raw[k] = v
        pipe.llm_adapter.load_state_dict(adapter_sd, strict=False)
        pipe.transformer.load_state_dict(_convert_anima_comfy_transformer_sd(trns_raw), strict=False)
        pipe.to("cuda", dtype=torch.bfloat16)
    else:
        pipe = DiffusionPipeline.from_pretrained(
            "CalamitousFelicitousness/Anima-1.0-Aesthetic-Diffusers",
            custom_pipeline="CalamitousFelicitousness/Anima-1.0-Aesthetic-Diffusers",
            trust_remote_code=True,
            dtype=torch.bfloat16,
        )
        pipe.to("cuda", dtype=torch.bfloat16)

    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)

    if hasattr(pipe.vae, "disable_slicing"):
        pipe.vae.disable_slicing()
    orig_decode = pipe.vae.decode
    vae_chunk = args_dict.get("vae_chunk", 16)

    def _chunked_decode(z, return_dict=True, **kw):
        if z.shape[0] <= vae_chunk:
            return orig_decode(z, return_dict=return_dict, **kw)
        outs = [orig_decode(z[i : i + vae_chunk], return_dict=False, **kw)[0] for i in range(0, z.shape[0], vae_chunk)]
        cat = torch.cat(outs, dim=0)
        if not return_dict:
            return (cat,)
        from diffusers.models.autoencoders.vae import DecoderOutput
        return DecoderOutput(sample=cat)

    pipe.vae.decode = _chunked_decode

    if args_dict.get("fp8", True):
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, quantize_
        quantize_(pipe.transformer, Float8DynamicActivationFloat8WeightConfig())
        print(f"[GPU {gpu_id}] Enabled FP8 dynamic quantization on transformer.", flush=True)

    for i, blk in enumerate(pipe.transformer.transformer_blocks):
        pipe.transformer.transformer_blocks[i] = torch.compile(blk, mode="default", dynamic=True)

    print(f"[GPU {gpu_id}] Ready!", flush=True)

    work_dir = Path(args_dict["work_dir"])
    batch_size = args_dict["batch_size"]
    target_res = args_dict["target_res"]
    steps = args_dict["steps"]
    cfg = args_dict["cfg"]
    seed = args_dict["seed"]
    aesthetic_mode = variant in ("aesthetic", "turbo")
    neg_prompt = NEG_PROMPT_AESTHETIC if aesthetic_mode else NEG_PROMPT_BASE

    while True:
        shard_id = shard_queue.get()
        if shard_id is None:
            break

        manifest_path = work_dir / "manifests" / f"shard-{shard_id:04d}.jsonl"
        rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]

        buckets = defaultdict(list)
        for idx, r in enumerate(rows):
            bkt = _snap_ar(r["image_width"], r["image_height"], target_res=target_res)
            buckets[bkt].append((idx, r))

        tmp_tar = work_dir / "shards" / f"data-{shard_id:04d}.tar.tmp"
        final_tar = work_dir / "shards" / f"data-{shard_id:04d}.tar"
        t0 = time.time()
        count = 0

        from concurrent.futures import ThreadPoolExecutor

        def _encode_batch(batch_items, batch_prompts, batch_imgs, bw, bh):
            encoded = []
            for (idx, r), prompt, img in zip(batch_items, batch_prompts, batch_imgs):
                key = f"{r['id']}"
                buf = io.BytesIO()
                img.save(buf, "WEBP", quality=92)
                webp_bytes = buf.getvalue()
                txt_bytes = prompt.encode("utf-8")
                meta_bytes = json.dumps(
                    {
                        "id": r["id"],
                        "width": bw,
                        "height": bh,
                        "orig_width": r["image_width"],
                        "orig_height": r["image_height"],
                        "variant": variant,
                        "steps": steps,
                        "cfg": cfg,
                        "fp8": args_dict.get("fp8", True),
                        "seed": seed + shard_id * 100000 + idx,
                        "rating": r.get("rating"),
                        "score": r.get("score"),
                        "year": r.get("year"),
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                encoded.append((key, webp_bytes, txt_bytes, meta_bytes))
            return encoded

        def _write_encoded(tf_obj, encoded_items):
            nonlocal count
            for key, webp_bytes, txt_bytes, meta_bytes in encoded_items:
                ti = tarfile.TarInfo(name=f"{key}.webp")
                ti.size = len(webp_bytes)
                tf_obj.addfile(ti, io.BytesIO(webp_bytes))

                ti = tarfile.TarInfo(name=f"{key}.txt")
                ti.size = len(txt_bytes)
                tf_obj.addfile(ti, io.BytesIO(txt_bytes))

                ti = tarfile.TarInfo(name=f"{key}.json")
                ti.size = len(meta_bytes)
                tf_obj.addfile(ti, io.BytesIO(meta_bytes))
                count += 1

        pending_futs = []
        with tarfile.open(tmp_tar, "w") as tf, ThreadPoolExecutor(max_workers=4) as pool, torch.inference_mode():
            for (w, h), items in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
                for start in range(0, len(items), batch_size):
                    batch = items[start : start + batch_size]
                    prompts = [_format_anima_prompt(r, aesthetic_mode=aesthetic_mode) for _, r in batch]
                    gens = [
                        torch.Generator(device="cuda").manual_seed(seed + shard_id * 100000 + idx)
                        for idx, _ in batch
                    ]
                    kwargs = dict(
                        prompt=prompts,
                        width=w,
                        height=h,
                        num_inference_steps=steps,
                        guidance_scale=cfg,
                        generator=gens,
                    )
                    if cfg > 1.0:
                        kwargs["negative_prompt"] = [neg_prompt] * len(prompts)
                    imgs = pipe(**kwargs).images

                    pending_futs.append(pool.submit(_encode_batch, batch, prompts, imgs, w, h))
                    while len(pending_futs) >= 2:
                        _write_encoded(tf, pending_futs.pop(0).result())
                        if count % 240 < batch_size or count == len(rows):
                            elapsed = time.time() - t0
                            print(
                                f"[GPU {gpu_id} | shard {shard_id:04d}] {count}/{len(rows)} imgs | {elapsed:.1f}s ({count/elapsed:.2f} img/s)",
                                flush=True,
                            )

            while pending_futs:
                _write_encoded(tf, pending_futs.pop(0).result())
            elapsed = time.time() - t0
            print(
                f"[GPU {gpu_id} | shard {shard_id:04d}] {count}/{len(rows)} imgs | {elapsed:.1f}s ({count/elapsed:.2f} img/s)",
                flush=True,
            )

        shutil.move(str(tmp_tar), str(final_tar))
        dt = time.time() - t0
        print(
            f"[GPU {gpu_id} | shard {shard_id:04d}] DONE {count} imgs in {dt:.1f}s ({count/dt:.2f} img/s) -> queued for HF upload",
            flush=True,
        )
        upload_queue.put((shard_id, str(final_tar)))

    print(f"[GPU {gpu_id}] Worker exiting.", flush=True)


def uploader_worker(hf_repo: str, upload_queue: mp.Queue):
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    while True:
        item = upload_queue.get()
        if item is None:
            break
        shard_id, tar_path = item
        p = Path(tar_path)
        if not p.exists():
            continue
        t0 = time.time()
        rel = f"shards/{p.name}"
        for attempt in range(5):
            try:
                size_mb = p.stat().st_size / (1024 * 1024)
                print(f"[uploader] Uploading {p.name} ({size_mb:.1f} MB) -> {hf_repo}...", flush=True)
                api.upload_file(
                    path_or_fileobj=str(p),
                    path_in_repo=rel,
                    repo_id=hf_repo,
                    repo_type="dataset",
                    commit_message=f"Add {p.name}",
                )
                p.unlink(missing_ok=True)
                print(f"[uploader] Uploaded & cleaned {p.name} in {time.time() - t0:.1f}s.", flush=True)
                break
            except Exception as e:
                print(f"[uploader] Attempt {attempt + 1} failed for {p.name}: {e}", flush=True)
                time.sleep(15 * (attempt + 1))


def main():
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    parser = argparse.ArgumentParser(
        description="v2 RunPod Anima-Turbo WDS generator (default: 80 shards 0120..0199)"
    )
    parser.add_argument("--hf-repo", type=str, default="Shio-Koube/Anima-gen")
    parser.add_argument("--start-shard", type=int, default=120, help="Inclusive start shard ID (default 120)")
    parser.add_argument("--num-shards", type=int, default=80, help="Count of shards starting at --start-shard (default 80 -> 120..199)")
    parser.add_argument("--shard-size", type=int, default=15000)
    parser.add_argument("--variant", type=str, default="turbo")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--target-res", type=int, default=512)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--cfg", type=float, default=1.0)
    parser.add_argument("--fp8", action="store_true", default=True)
    parser.add_argument("--no-fp8", dest="fp8", action="store_false")
    parser.add_argument("--vae-chunk", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work-dir", type=str, default="/data/anima_wds")
    parser.add_argument("--num-gpus", type=int, default=0, help="0 = auto-detect all GPUs")
    args = parser.parse_args()

    import torch

    num_gpus = args.num_gpus or torch.cuda.device_count()
    assert num_gpus >= 1, "No CUDA GPUs found!"
    print(f"Using {num_gpus} GPU(s).", flush=True)

    from huggingface_hub import hf_hub_download, snapshot_download

    print("Pre-caching Anima-Turbo v1.1 weights...", flush=True)
    snapshot_download("CalamitousFelicitousness/Anima-1.0-Aesthetic-Diffusers")
    if args.variant == "turbo":
        hf_hub_download(
            "circlestone-labs/Anima",
            "split_files/diffusion_models/anima-turbo-v1.1.safetensors",
        )

    hf_repo, todo = prepare_and_plan(args)
    if not todo:
        return

    mp.set_start_method("spawn", force=True)
    shard_queue: mp.Queue = mp.Queue()
    upload_queue: mp.Queue = mp.Queue()

    for sid in todo:
        shard_queue.put(sid)
    for _ in range(num_gpus):
        shard_queue.put(None)

    up_proc = mp.Process(target=uploader_worker, args=(hf_repo, upload_queue))
    up_proc.start()

    args_dict = vars(args)
    workers = [
        mp.Process(target=gpu_worker, args=(gid, shard_queue, upload_queue, args_dict))
        for gid in range(num_gpus)
    ]
    for w in workers:
        w.start()
    for w in workers:
        w.join()

    upload_queue.put(None)
    up_proc.join()
    print(
        f"ALL DONE! Uploaded shards {args.start_shard:04d}..{args.start_shard + args.num_shards - 1:04d} "
        f"to https://huggingface.co/datasets/{hf_repo}",
        flush=True,
    )


if __name__ == "__main__":
    main()
