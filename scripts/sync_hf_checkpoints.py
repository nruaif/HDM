#!/usr/bin/env python3
"""
Background HuggingFace checkpoint + validation grid sync daemon.

Watches an output directory for updates to `hdm_moe_latest.json`, then atomically
uploads the immutable `hdm_moe_step_XXXXXXX.safetensors` (as `hdm_moe_latest.safetensors`),
`hdm_moe_latest.json`, and any new `val/val_step_*.png` grids to a HuggingFace model repo.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi


def parse_args():
    p = argparse.ArgumentParser(description="Background HF checkpoint sync daemon")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--repo_id", type=str, required=True)
    p.add_argument("--private", action="store_true", default=True)
    p.add_argument("--poll_secs", type=int, default=30)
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


def sync_once(api: HfApi, out_dir: Path, repo_id: str, state: dict, state_path: Path, max_retries: int) -> bool:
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
        return False

    ops = []
    if need_ckpt:
        # Prefer the immutable step checkpoint so concurrent saves cannot race
        step_ckpt = out_dir / f"hdm_moe_step_{step:07d}.safetensors"
        ckpt_src = step_ckpt if step_ckpt.exists() else (out_dir / "hdm_moe_latest.safetensors")
        step_meta = out_dir / f"hdm_moe_step_{step:07d}.json"
        meta_src = step_meta if step_meta.exists() else meta_path
        if not ckpt_src.exists():
            return False
        ops.append(CommitOperationAdd(path_in_repo="hdm_moe_latest.safetensors", path_or_fileobj=str(ckpt_src)))
        ops.append(CommitOperationAdd(path_in_repo="hdm_moe_latest.json", path_or_fileobj=str(meta_src)))

    # Upload up to the latest 10 un-uploaded val grids per commit to avoid huge commits on first sync
    if len(new_vals) > 10 and not uploaded_vals:
        # On first sync, upload only the most recent 5 val grids + skip older ones to stay fast
        for skipped in new_vals[:-5]:
            uploaded_vals.add(skipped.name)
        new_vals = new_vals[-5:]
    for vp in new_vals:
        ops.append(CommitOperationAdd(path_in_repo=f"val/{vp.name}", path_or_fileobj=str(vp)))

    if not ops:
        return False

    msg = f"Sync checkpoint step {step}" if need_ckpt else f"Sync {len(new_vals)} val grids (step {step})"
    for attempt in range(1, max_retries + 1):
        t0 = time.time()
        try:
            print(f"[hf-sync] Uploading {len(ops)} file(s) to {repo_id} ({msg})...", flush=True)
            api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                operations=ops,
                commit_message=msg,
            )
            dt = time.time() - t0
            if need_ckpt:
                state["last_step"] = step
            for vp in new_vals:
                uploaded_vals.add(vp.name)
            state["uploaded_vals"] = sorted(uploaded_vals)
            state["last_sync_time"] = time.time()
            save_state(state_path, state)
            print(f"[hf-sync] Synced step {step} in {dt:.1f}s", flush=True)
            return True
        except Exception as exc:
            wait = min(60, 5 * (2 ** (attempt - 1)))
            print(f"[hf-sync] Attempt {attempt}/{max_retries} failed: {exc!r}; retrying in {wait}s", flush=True)
            time.sleep(wait)
    return False


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    state_path = out_dir / ".hf_sync_state.json"

    api = HfApi()
    api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    print(f"[hf-sync] Watching {out_dir} -> https://huggingface.co/{args.repo_id} (poll={args.poll_secs}s)", flush=True)

    state = load_state(state_path)
    while True:
        try:
            sync_once(api, out_dir, args.repo_id, state, state_path, args.max_retries)
        except Exception as exc:
            print(f"[hf-sync] Unexpected error: {exc!r}", flush=True)
        if args.once:
            break
        time.sleep(args.poll_secs)


if __name__ == "__main__":
    main()
