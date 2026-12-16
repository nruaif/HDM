#!/usr/bin/env python3
"""
Background HuggingFace Bucket checkpoint + validation grid sync daemon.

Polls an output directory on a fixed interval (default: every hour / 3600s),
uploads new checkpoints as both `hdm_moe_step_XXXXXXX.safetensors` (and `.json`)
and `hdm_moe_latest.safetensors` (and `.json`), uploads new `val/val_step_*.png`
grids, and prunes older step checkpoints in the bucket to keep only the last N
checkpoints + latest.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

from huggingface_hub import HfApi

STEP_RE = re.compile(r"^hdm_moe_step_(\d+)\.safetensors$")


def parse_args():
    p = argparse.ArgumentParser(description="Background HF Bucket checkpoint sync daemon")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--bucket_id", type=str, required=True, help="e.g. username/bucket-name")
    p.add_argument("--private", action="store_true", default=False, help="Create bucket as private (default: public)")
    p.add_argument("--keep_last_n", type=int, default=5, help="Keep last N step checkpoints in bucket (+ latest)")
    p.add_argument("--poll_secs", type=int, default=3600, help="Polling interval in seconds (default: 3600 = 1 hour)")
    p.add_argument("--max_retries", type=int, default=5)
    p.add_argument("--once", action="store_true", help="Sync once and exit")
    return p.parse_args()


def load_state(state_path: Path) -> dict:
    if state_path.exists():
        try:
            return json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"last_step": -1, "uploaded_vals": []}


def save_state(state_path: Path, state: dict) -> None:
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, state_path)


def prune_bucket_checkpoints(api: HfApi, bucket_id: str, keep_last_n: int) -> list[str]:
    if keep_last_n <= 0:
        return []
    step_files: list[tuple[int, str]] = []
    all_paths: set[str] = set()
    for item in api.list_bucket_tree(bucket_id, recursive=False):
        path = getattr(item, "path", "")
        all_paths.add(path)
        m = STEP_RE.match(path)
        if m:
            step_files.append((int(m.group(1)), path))

    if len(step_files) <= keep_last_n:
        return []

    step_files.sort(key=lambda x: x[0])
    to_remove = step_files[:-keep_last_n]
    delete_paths: list[str] = []
    for _, sf_path in to_remove:
        delete_paths.append(sf_path)
        json_path = sf_path[:-len(".safetensors")] + ".json"
        if json_path in all_paths:
            delete_paths.append(json_path)

    if delete_paths:
        api.batch_bucket_files(bucket_id, delete=delete_paths)
        print(f"[hf-bucket] Pruned {len(to_remove)} old checkpoint(s) from {bucket_id}: {[p for _, p in to_remove]}", flush=True)
    return delete_paths


def sync_once(api: HfApi, out_dir: Path, bucket_id: str, keep_last_n: int, state: dict, state_path: Path, max_retries: int) -> bool:
    meta_path = out_dir / "hdm_moe_latest.json"
    if not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        step = int(meta.get("step", -1))
    except Exception:
        return False

    val_dir = out_dir / "val"
    uploaded_vals = set(state.get("uploaded_vals", []))
    new_vals = []
    if val_dir.exists():
        for vp in sorted(val_dir.glob("val_step_*.png")):
            if vp.name not in uploaded_vals:
                new_vals.append(vp)

    need_ckpt = step > int(state.get("last_step", -1))
    if not need_ckpt and not new_vals:
        print(f"[hf-bucket] Up to date at step {step}; nothing to upload.", flush=True)
        return False

    add_ops: list[tuple[str, str]] = []
    if need_ckpt:
        # Prefer the immutable step checkpoint so concurrent saves cannot race
        step_ckpt = out_dir / f"hdm_moe_step_{step:07d}.safetensors"
        ckpt_src = step_ckpt if step_ckpt.exists() else (out_dir / "hdm_moe_latest.safetensors")
        step_meta = out_dir / f"hdm_moe_step_{step:07d}.json"
        meta_src = step_meta if step_meta.exists() else meta_path
        if not ckpt_src.exists():
            return False
        step_name = f"hdm_moe_step_{step:07d}"
        add_ops.append((str(ckpt_src), f"{step_name}.safetensors"))
        add_ops.append((str(meta_src), f"{step_name}.json"))
        add_ops.append((str(ckpt_src), "hdm_moe_latest.safetensors"))
        add_ops.append((str(meta_src), "hdm_moe_latest.json"))

    if len(new_vals) > 10 and not uploaded_vals:
        for skipped in new_vals[:-5]:
            uploaded_vals.add(skipped.name)
        new_vals = new_vals[-5:]
    for vp in new_vals:
        add_ops.append((str(vp), f"val/{vp.name}"))

    if not add_ops:
        return False

    for attempt in range(1, max_retries + 1):
        t0 = time.time()
        try:
            print(f"[hf-bucket] Uploading {len(add_ops)} file(s) to bucket {bucket_id} (step {step})...", flush=True)
            api.batch_bucket_files(bucket_id, add=add_ops)
            dt = time.time() - t0
            if need_ckpt:
                state["last_step"] = step
            for vp in new_vals:
                uploaded_vals.add(vp.name)
            state["uploaded_vals"] = sorted(uploaded_vals)
            state["last_sync_time"] = time.time()
            save_state(state_path, state)
            print(f"[hf-bucket] Uploaded step {step} in {dt:.1f}s", flush=True)
            if need_ckpt:
                prune_bucket_checkpoints(api, bucket_id, keep_last_n)
            return True
        except Exception as exc:
            wait = min(60, 5 * (2 ** (attempt - 1)))
            print(f"[hf-bucket] Attempt {attempt}/{max_retries} failed: {exc!r}; retrying in {wait}s", flush=True)
            time.sleep(wait)
    return False


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    state_path = out_dir / ".hf_bucket_sync_state.json"

    api = HfApi()
    api.create_bucket(args.bucket_id, private=args.private, exist_ok=True)
    api.update_bucket_settings(args.bucket_id, private=args.private)
    vis = "private" if args.private else "public"
    print(
        f"[hf-bucket] Watching {out_dir} -> https://huggingface.co/buckets/{args.bucket_id} "
        f"({vis}, poll={args.poll_secs}s, keep_last_n={args.keep_last_n})",
        flush=True,
    )

    state = load_state(state_path)
    while True:
        try:
            sync_once(api, out_dir, args.bucket_id, args.keep_last_n, state, state_path, args.max_retries)
        except Exception as exc:
            print(f"[hf-bucket] Unexpected error: {exc!r}", flush=True)
        if args.once:
            break
        time.sleep(args.poll_secs)


if __name__ == "__main__":
    main()
