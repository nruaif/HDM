"""
Any-OPD (arXiv:2608.03316v1): Heterogeneous On-Policy Distillation for Flow-Matching Models
via Representation-Space Bridging — Exact Replication for Anima (16ch Wan) -> HDM-340M (4ch EQ-SDXL).

Exact 2-Stage Paper Pipeline:
  - Student: HDM-340M (`hdm-xut-340M-512px-note.safetensors`, EQ-SDXL 4ch VAE, deterministic Euler
    N_S=20, CFG=4.5) with trainable LoRA adapters (`rank=32, alpha=64`) on transformer Linear layers;
    all base weights, VAEs, DINOv2-Base, and Anima teacher stay frozen.
  - Stage 1 — Offline Anchoring / Warm Start (Sec. 3.3, Eq. 4-5, `--anchor_steps 400`):
      Streams Anima teacher images (`Shio-Koube/Anima-gen`), encodes via HDM's own EQ-SDXL VAE (`z*`),
      samples uniformly from M=10 discrete noise levels on the student schedule, and minimizes
      `||v_theta(z_m, sigma_m^S, c) - (eps - z*)||^2` (lr=1e-4, bs=4).
  - Stage 2 — Heterogeneous On-Policy Distillation (Sec. 3.4, Eq. 6-12, `--opd_steps 800`):
      1. Draw teacher projection radius `r ~ U{r_min..r_max}` (paper best High: `15..20` on `N_T=20`),
         giving teacher start index `k = N_T - r` and noise level `sigma_k^T`.
      2. Noise-level matching (Eq. 10): `j = max{i : sigma_i^S >= sigma_k^T}`.
      3. Deterministic Euler student rollout (`no_grad`, eta=0, Eq. 7) from `z_0 ~ N(0, I)`,
         caching ONLY the single matched state `z_j^S`, and decoding `x_S = D_S(z_{N_S}^S)`.
      4. Black-box Anima teacher refinement (`no_grad`, Eq. 8-9): encode `x_S` with Wan 16ch VAE,
         re-noise to `sigma_k^T`, integrate Anima `k -> N_T`, decode `x_ref = D_T(z_{N_T}^T)`.
      5. Differentiable student replay from cached `z_j^S -> N_S` (Eq. 11, individually checkpointed
         per Euler step) + checkpointed EQ-SDXL decode -> `x_hat_S`.
      6. Frozen `DINOv2-Base` CLS cosine loss (Eq. 12):
           `L_OPD = 1 - cos(DINOv2_CLS(x_hat_S), sg(DINOv2_CLS(x_ref)))`.
"""

from __future__ import annotations

import argparse
import copy
import gc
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
for p_dir in (SRC_DIR, SCRIPTS_DIR):
    if str(p_dir) not in sys.path:
        sys.path.insert(0, str(p_dir))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import get_token
from PIL import Image, ImageDraw
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint
from transformers import AutoModel, AutoTokenizer, Qwen3Model

import xut.env
xut.env.TORCH_COMPILE = False
from xut.modules.axial_rope import make_axial_pos_no_cache
from xut.train_helpers import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    VAL_NEG_PROMPT,
    MultiLayerTextEncoder,
    atomic_save_safetensors,
    build_mup_optimizer,
    cast_state_dict_floating,
    cleanup_cached_tar,
    composite_rgb,
    decode_eq_sdxl,
    download_tar_xet,
    encode_eq_sdxl_u8,
    get_eq_sdxl_stats,
    list_anima_shards,
    load_hdm_eqsdxl,
    load_val_prompts,
    normalize_anima_caption,
    parse_te_layers,
    prune_old_checkpoints,
    shifted_square_crop_pil,
)
from xut.xut import XUDiT
from train_hdm_opd import (
    NEG_PROMPT_ANIMA_AESTHETIC,
    AnimaTeacherRefiner,
    DanbooruPromptARIndex,
    decode_eq_sdxl_to_m11,
    encode_hdm_text,
    get_ar_buckets,
    m11_to_pil,
    save_pair_comparison,
)

IMAGE_EXTS = (".webp", ".jpg", ".jpeg", ".png")


# ---------------------------------------------------------------------------
# 1. Student LoRA Adapters (rank=32, alpha=64) with Clean Merge-and-Save
# ---------------------------------------------------------------------------
class _StudentLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 32, alpha: float = 64.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((rank, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        delta = (self.lora_B @ self.lora_A) * self.scale
        return (self.base.weight.float() + delta.float()).to(self.base.weight.dtype)


def inject_student_lora(model: XUDiT, rank: int = 32, alpha: float = 64.0) -> list[nn.Parameter]:
    """Freeze all base HDM weights and wrap transformer block `nn.Linear` layers with LoRA (r=32, alpha=64)."""
    model.requires_grad_(False)
    lora_params: list[nn.Parameter] = []
    n_wrapped = 0

    def _wrap_recursive(module: nn.Module):
        nonlocal n_wrapped
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                wrapped = _StudentLoRALinear(child, rank=rank, alpha=alpha)
                setattr(module, child_name, wrapped)
                lora_params.extend([wrapped.lora_A, wrapped.lora_B])
                n_wrapped += 1
            else:
                _wrap_recursive(child)

    for attr in ("backbone", "prev_tread_trns", "post_tread_trns"):
        sub = getattr(model, attr, None)
        if sub is not None:
            _wrap_recursive(sub)

    print(
        f"[lora] Injected Student LoRA (rank={rank}, alpha={alpha}) into {n_wrapped} HDM Linear layers "
        f"({sum(p.numel() for p in lora_params)/1e6:.2f}M trainable params).",
        flush=True,
    )
    return lora_params


def extract_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if ".lora_A" in k or ".lora_B" in k}


def load_lora_state_dict(model: nn.Module, sd: dict[str, torch.Tensor]):
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [k for k in unexpected if ".lora_" not in k]
    assert not bad, f"Unexpected keys in LoRA checkpoint: {bad}"


def export_merged_xudit_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Export standard drop-in `XUDiT` state_dict with LoRA weights folded into base Linear weights."""
    merged: dict[str, torch.Tensor] = {}
    handled: set[str] = set()
    for mod_name, mod in model.named_modules():
        if isinstance(mod, _StudentLoRALinear):
            pfx = f"{mod_name}." if mod_name else ""
            merged[f"{pfx}weight"] = mod.merged_weight().detach().cpu()
            handled.add(f"{pfx}base.weight")
            handled.add(f"{pfx}lora_A")
            handled.add(f"{pfx}lora_B")
            if mod.base.bias is not None:
                merged[f"{pfx}bias"] = mod.base.bias.detach().cpu()
                handled.add(f"{pfx}base.bias")
    for k, v in model.state_dict().items():
        if k not in handled:
            merged[k] = v.detach().cpu()
    return merged


# ---------------------------------------------------------------------------
# 2. Frozen DINOv2-Base CLS Representation Extractor (Eq. 12)
# ---------------------------------------------------------------------------
class FrozenDINOv2CLS(nn.Module):
    """Frozen `facebook/dinov2-base` returning differentiable 768-dim CLS token from `[-1, 1]` RGB."""

    def __init__(self, repo_id: str = "facebook/dinov2-base", img_size: int = 224, hf_token: str | None = None):
        super().__init__()
        self.img_size = int(img_size)
        self.dino = AutoModel.from_pretrained(repo_id, token=hf_token)
        self.dino.eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, rgb_m11: torch.Tensor) -> torch.Tensor:
        x = (rgb_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0)
        if x.shape[-2] != self.img_size or x.shape[-1] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bicubic", align_corners=False, antialias=True)
        x = (x - self.mean.to(x.device, x.dtype)) / self.std.to(x.device, x.dtype)
        out = self.dino(pixel_values=x.to(self.dino.dtype), return_dict=True)
        return out.last_hidden_state[:, 0].float()


# ---------------------------------------------------------------------------
# 3. Stage 1 Offline Anchoring Streamer (`Shio-Koube/Anima-gen`)
# ---------------------------------------------------------------------------
class AnimaGenAnchorStream:
    """Zero-disk WebDataset streamer yielding `(u8_crop, pos_map, log_ar, caption)` from teacher images."""

    def __init__(
        self,
        hf_repo: str,
        start_shard: int,
        num_shards: int,
        crop_size: int,
        batch_size: int,
        decode_workers: int,
        cfg_drop: float,
        seed: int,
        hf_token: str | None,
    ):
        self.hf_repo = hf_repo
        self.crop_size = int(crop_size)
        self.batch_size = int(batch_size)
        self.decode_workers = int(decode_workers)
        self.cfg_drop = float(cfg_drop)
        self.seed = int(seed)
        self.hf_token = hf_token
        _, self.shards = list_anima_shards(hf_repo, start_shard=start_shard, num_shards=num_shards, hf_token=hf_token)
        print(f"[anchor-stream] Ready: {len(self.shards)} shards from {hf_repo}", flush=True)

    def _decode_one(self, img_bytes: bytes, raw_cap: str):
        try:
            img = composite_rgb(Image.open(io.BytesIO(img_bytes)))
            u8, pos_map, log_ar = shifted_square_crop_pil(img, crop_size=self.crop_size)
            cap = "" if random.random() < self.cfg_drop else normalize_anima_caption(
                raw_cap, tag_shuffle=True, tag_dropout=0.1
            )
            return (u8, pos_map, log_ar, cap)
        except Exception:
            return None

    def batches(self, stop_evt: threading.Event):
        out_q: queue.Queue = queue.Queue(maxsize=max(32, self.batch_size * 4))

        def _worker():
            rng = random.Random(self.seed + 17)
            pool = ThreadPoolExecutor(max_workers=self.decode_workers)
            try:
                while not stop_evt.is_set():
                    order = list(self.shards)
                    rng.shuffle(order)
                    for rel in order:
                        if stop_evt.is_set():
                            break
                        local_tar = None
                        try:
                            local_tar = download_tar_xet(self.hf_repo, rel, self.hf_token)
                            by_stem: dict[str, dict[str, bytes]] = {}
                            pending = []
                            with tarfile.open(local_tar, "r:*") as tf:
                                for m in tf:
                                    if stop_evt.is_set():
                                        break
                                    if not m.isfile():
                                        continue
                                    stem, ext = os.path.splitext(os.path.basename(m.name))
                                    ext_l = ext.lower()
                                    if ext_l not in IMAGE_EXTS and ext_l != ".txt":
                                        continue
                                    fobj = tf.extractfile(m)
                                    if fobj is None:
                                        continue
                                    slot = by_stem.setdefault(stem, {})
                                    if ext_l == ".txt":
                                        slot["txt"] = fobj.read()
                                    else:
                                        slot["img"] = fobj.read()
                                    if "img" in slot and "txt" in slot:
                                        pair = by_stem.pop(stem)
                                        cap = pair["txt"].decode("utf-8", errors="ignore").strip()
                                        pending.append(pool.submit(self._decode_one, pair["img"], cap))
                                    while len(pending) >= self.decode_workers * 3:
                                        res = pending.pop(0).result()
                                        if res is not None:
                                            while not stop_evt.is_set():
                                                try:
                                                    out_q.put(res, timeout=0.25)
                                                    break
                                                except queue.Full:
                                                    continue
                            for fut in pending:
                                if stop_evt.is_set():
                                    break
                                res = fut.result()
                                if res is not None:
                                    while not stop_evt.is_set():
                                        try:
                                            out_q.put(res, timeout=0.25)
                                            break
                                        except queue.Full:
                                            continue
                        except Exception as exc:
                            print(f"[anchor-stream] Shard {rel} error: {exc}", flush=True)
                        finally:
                            if local_tar is not None:
                                cleanup_cached_tar(local_tar)
            finally:
                pool.shutdown(wait=False)

        threading.Thread(target=_worker, daemon=True).start()
        buf = []
        rng = random.Random(self.seed + 53)
        while not stop_evt.is_set():
            try:
                buf.append(out_q.get(timeout=0.5))
            except queue.Empty:
                continue
            if len(buf) >= max(64, self.batch_size * 2):
                items = [buf.pop(rng.randrange(len(buf))) for _ in range(self.batch_size)]
                u8 = torch.stack([b[0] for b in items], dim=0).pin_memory()
                pm = torch.stack([b[1] for b in items], dim=0).pin_memory()
                ar = torch.tensor([b[2] for b in items], dtype=torch.float32).pin_memory()
                caps = [b[3] for b in items]
                yield u8, pm, ar, caps


# ---------------------------------------------------------------------------
# 4. Exact Any-OPD Student Rollout, Noise-Level Matching & Checkpointed Replay
# ---------------------------------------------------------------------------
def build_student_sigmas(num_steps: int) -> list[float]:
    """HDM linear unshifted Euler noise levels: 1.0 > ... > 0.0 (length N_S + 1)."""
    return [1.0 - float(i) / float(num_steps) for i in range(num_steps + 1)]


def match_student_step_by_noise(student_sigmas: list[float], teacher_sigma_k: float) -> int:
    """Eq. (10): `j = max{i in 0..N_S-1 : sigma_i^S >= sigma_k^T}`."""
    j = 0
    for i in range(len(student_sigmas) - 1):
        if student_sigmas[i] >= teacher_sigma_k:
            j = i
    return j


def _student_cfg_velocity(
    model: XUDiT,
    z: torch.Tensor,
    sigma: float,
    pos_emb: torch.Tensor,
    neg_emb: torch.Tensor,
    pos_map: torch.Tensor,
    log_ar: torch.Tensor,
    cfg_scale: float,
    amp_dtype: torch.dtype,
    detach_uncond: bool = False,
) -> torch.Tensor:
    b = z.shape[0]
    t = torch.full((b,), float(sigma), device=z.device, dtype=amp_dtype)
    with torch.amp.autocast(z.device.type, dtype=amp_dtype, enabled=(z.device.type == "cuda")):
        cond = model(z.to(amp_dtype), t, ctx=pos_emb, pos_map=pos_map, addon_info=log_ar, tread_rate=0.0).float()
        if cfg_scale != 1.0:
            if detach_uncond:
                with torch.no_grad():
                    uncond = model(z.detach().to(amp_dtype), t, ctx=neg_emb, pos_map=pos_map, addon_info=log_ar, tread_rate=0.0).float()
            else:
                uncond = model(z.to(amp_dtype), t, ctx=neg_emb, pos_map=pos_map, addon_info=log_ar, tread_rate=0.0).float()
            return uncond + cfg_scale * (cond - uncond)
        return cond


@torch.no_grad()
def student_rollout_cache_zj(
    model: XUDiT,
    z0: torch.Tensor,
    pos_emb: torch.Tensor,
    neg_emb: torch.Tensor,
    pos_map: torch.Tensor,
    log_ar: torch.Tensor,
    student_sigmas: list[float],
    cache_idx_j: int,
    cfg_scale: float,
    amp_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Eq. (7): Deterministic Euler rollout (`eta=0`, `no_grad`) storing ONLY the single matched
    intermediate latent `z_j^S` and returning `(z_clean, z_j)`.
    """
    z = z0.float().clone()
    z_j = z.clone()
    n_s = len(student_sigmas) - 1
    for i in range(n_s):
        if i == cache_idx_j:
            z_j = z.clone()
        vel = _student_cfg_velocity(model, z, student_sigmas[i], pos_emb, neg_emb, pos_map, log_ar, cfg_scale, amp_dtype)
        z = z + (student_sigmas[i + 1] - student_sigmas[i]) * vel
    return z, z_j


def student_replay_from_zj(
    model: XUDiT,
    z_j: torch.Tensor,
    pos_emb: torch.Tensor,
    neg_emb: torch.Tensor,
    pos_map: torch.Tensor,
    log_ar: torch.Tensor,
    student_sigmas: list[float],
    start_idx_j: int,
    cfg_scale: float,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    """
    Eq. (11): Differentiable replay from cached constant `z_j^S` through steps `j .. N_S - 1`,
    each Euler step individually gradient-checkpointed so VRAM stays low on 48GB!
    """
    z = z_j.detach().float()
    n_s = len(student_sigmas) - 1
    for i in range(start_idx_j, n_s):
        sig_i = float(student_sigmas[i])
        dsigma = float(student_sigmas[i + 1] - student_sigmas[i])

        def _step_fn(z_in: torch.Tensor, _s=sig_i, _ds=dsigma) -> torch.Tensor:
            v = _student_cfg_velocity(
                model, z_in, _s, pos_emb, neg_emb, pos_map, log_ar, cfg_scale, amp_dtype, detach_uncond=True
            )
            return z_in + _ds * v

        z = checkpoint(_step_fn, z, use_reentrant=False)
    return z


def decode_eq_sdxl_checkpointed(
    eq_vae: AutoencoderKL,
    z_norm: torch.Tensor,
    eq_mean: torch.Tensor,
    eq_std: torch.Tensor,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    """Differentiable grad-checkpointed EQ-SDXL decode `z_norm -> [-1, 1]` RGB."""
    def _dec(z_in: torch.Tensor) -> torch.Tensor:
        z_raw = (z_in.float() * eq_std.float() + eq_mean.float()).to(eq_vae.dtype)
        with torch.amp.autocast(z_in.device.type, dtype=amp_dtype, enabled=(z_in.device.type == "cuda")):
            return eq_vae.decode(z_raw).sample.float()

    return checkpoint(_dec, z_norm, use_reentrant=False)


@torch.no_grad()
def run_validation(
    model: XUDiT,
    text_encoder: nn.Module,
    tokenizer,
    eq_vae: AutoencoderKL,
    eq_mean: torch.Tensor,
    eq_std: torch.Tensor,
    out_dir: Path,
    step: int,
    tag: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    prompts: list[str],
    student_sigmas: list[float],
    resolution: int = 512,
    cfg_scale: float = 4.5,
    seed: int = 42,
) -> Path:
    was_training = model.training
    model.eval()
    n = len(prompts)
    pos_emb = encode_hdm_text(text_encoder, tokenizer, prompts, device, amp_dtype)
    neg_emb = encode_hdm_text(text_encoder, tokenizer, [VAL_NEG_PROMPT] * n, device, amp_dtype)

    g = torch.Generator(device=device).manual_seed(seed)
    z0 = torch.randn((n, 4, resolution // 8, resolution // 8), generator=g, device=device, dtype=torch.float32)
    pos_sq = make_axial_pos_no_cache(resolution // 16, resolution // 16, device=device, dtype=amp_dtype)[None].expand(n, -1, -1)
    ar_sq = torch.zeros((n,), device=device, dtype=amp_dtype)

    imgs: list[Image.Image] = []
    chunk = 4 if resolution <= 512 else 2
    for i in range(0, n, chunk):
        z_clean, _ = student_rollout_cache_zj(
            model, z0[i : i + chunk], pos_emb[i : i + chunk], neg_emb[i : i + chunk],
            pos_sq[i : i + chunk], ar_sq[i : i + chunk],
            student_sigmas=student_sigmas, cache_idx_j=0, cfg_scale=cfg_scale, amp_dtype=amp_dtype,
        )
        imgs.extend(decode_eq_sdxl(eq_vae, z_clean, eq_mean, eq_std))

    cols = 4 if n >= 4 else n
    rows = (n + cols - 1) // cols
    grid = Image.new("RGB", (cols * resolution, rows * resolution), (16, 16, 20))
    for idx, im in enumerate(imgs):
        r, c = divmod(idx, cols)
        grid.paste(im, (c * resolution, r * resolution))

    grid_path = out_dir / f"val_{tag}_step_{step:06d}.jpg"
    grid.save(grid_path, "JPEG", quality=88, optimize=True)
    if was_training:
        model.train()
    return grid_path


# ---------------------------------------------------------------------------
# 5. Main Any-OPD 2-Stage Pipeline
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Any-OPD (arXiv:2608.03316v1): Anima -> HDM-340M")
    # Student HDM (full fine-tuning by default; pass --use_lora for paper LoRA r=32)
    p.add_argument("--hdm_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime")
    p.add_argument("--init_ckpt_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime")
    p.add_argument("--init_ckpt_file", type=str, default="hdm-xut-340M-512px-note.safetensors")
    p.add_argument("--init_ckpt_local", type=str, default="")
    p.add_argument("--resume", type=str, default="", help="Full XUDiT safetensors checkpoint to resume")
    p.add_argument("--use_lora", action="store_true", help="Train LoRA adapters instead of full fine-tuning")
    p.add_argument("--resume_lora", type=str, default="", help="Optional LoRA checkpoint to resume (when --use_lora)")
    p.add_argument("--start_stage", type=int, default=1, choices=[1, 2])
    p.add_argument("--start_step", type=int, default=0)
    p.add_argument("--lora_rank", type=int, default=32)
    p.add_argument("--lora_alpha", type=float, default=64.0)
    p.add_argument("--student_steps", type=int, default=20, help="N_S (paper: 20)")
    p.add_argument("--student_cfg", type=float, default=4.5, help="Student CFG (paper: 4.5)")

    # Stage 1 Anchoring (paper: 400 steps, M=10 noise levels, lr=1e-4, bs=4)
    p.add_argument("--anchor_steps", type=int, default=400, help="Stage 1 anchoring steps (0 to skip)")
    p.add_argument("--anchor_num_levels", type=int, default=10, help="M discrete noise levels for Stage 1 (paper: 10)")
    p.add_argument("--anchor_hf_repo", type=str, default="Shio-Koube/Anima-gen")
    p.add_argument("--anchor_start_shard", type=int, default=120)
    p.add_argument("--anchor_num_shards", type=int, default=80)
    p.add_argument("--anchor_batch_size", type=int, default=8)
    p.add_argument("--anchor_grad_accum", type=int, default=2)
    p.add_argument("--decode_workers", type=int, default=6)

    # Stage 2 Any-OPD (paper: 800 steps, N_T=20, r in [15, 20], DINOv2-Base CLS, lr=1e-4, bs=4)
    p.add_argument("--opd_steps", type=int, default=800, help="Stage 2 Any-OPD steps (paper: 800)")
    p.add_argument("--teacher_variant", type=str, default="aesthetic", choices=["aesthetic", "turbo"])
    p.add_argument("--teacher_steps", type=int, default=20, help="N_T (paper: 20 for sharp targets, 8 for turbo)")
    p.add_argument("--teacher_cfg", type=float, default=5.0, help="Teacher CFG (5.0 for aesthetic, 1.0 for turbo)")
    p.add_argument("--r_min", type=int, default=12, help="Min teacher refinement steps r on N_T=20")
    p.add_argument("--r_max", type=int, default=18, help="Max teacher refinement steps r on N_T=20")
    p.add_argument("--max_replay_steps", type=int, default=8, help="Cap differentiable replay depth (DRaFT-K) to prevent BPTT Jacobian explosion")
    p.add_argument("--no_teacher_fp8", action="store_true")
    p.add_argument("--dinov2_repo", type=str, default="facebook/dinov2-base")
    p.add_argument("--batch_size", type=int, default=2, help="Microbatch size for Stage 2 replay (fits 48GB cleanly)")
    p.add_argument("--grad_accum", type=int, default=2, help="Grad accum for Stage 2 (eff bs = batch_size * grad_accum = 4)")
    p.add_argument("--lr", type=float, default=0.05, help="Stage 1 Anchoring muP base LR (or AdamW LR when --use_lora)")
    p.add_argument("--opd_lr", type=float, default=0.005, help="Stage 2 Any-OPD BPTT muP base LR (10x gentler than Stage 1 for multi-step BPTT; use 1e-4 with --use_lora)")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=0.5)
    p.add_argument("--target_res", type=int, default=512)
    p.add_argument("--multi_ar", action="store_true", help="Sample Danbooru AR buckets in Stage 2")

    # Prompts for Stage 2
    p.add_argument("--danbooru_repo", type=str, default="nyanko-devs/danbooru2026")
    p.add_argument("--prompt_index_dir", type=str, default="/tmp/danbooru2026_opd_prompt_ar_index")
    p.add_argument("--danbooru_min_score", type=int, default=10)
    p.add_argument("--danbooru_min_year", type=int, default=2018)

    # Logging, validation, checkpointing
    p.add_argument("--out_dir", type=str, default="/data/outputs/hdm_any_opd_512")
    p.add_argument("--val_prompts_file", type=str, default="")
    p.add_argument("--val_num_prompts", type=int, default=12)
    p.add_argument("--val_step0", action="store_true")
    p.add_argument("--val_every_steps", type=int, default=200)
    p.add_argument("--pair_log_every_steps", type=int, default=100)
    p.add_argument("--save_every_steps", type=int, default=200)
    p.add_argument("--keep_last_n", type=int, default=3)
    p.add_argument("--save_dtype", type=str, default="bf16", choices=["fp32", "bf16", "fp16"])
    p.add_argument("--wandb_project", type=str, default="")
    p.add_argument("--wandb_run_name", type=str, default="")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    hf_token = get_token()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    student_sigmas = build_student_sigmas(args.student_steps)

    # 1. Load Student Qwen3 TE + EQ-SDXL-VAE + HDM-340M (with LoRA rank=32, alpha=64)
    print(f"[student] Loading Qwen3 TE, EQ-SDXL-VAE & HDM-340M from {args.hdm_repo}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.hdm_repo, subfolder="tokenizer", token=hf_token)
    qwen_raw = Qwen3Model.from_pretrained(args.hdm_repo, subfolder="text_encoder", dtype=amp_dtype, token=hf_token).to(device)
    qwen_raw.eval().requires_grad_(False)
    te_layers = parse_te_layers("28", int(qwen_raw.config.num_hidden_layers))
    text_encoder = MultiLayerTextEncoder(qwen_raw, te_layers).to(device).eval()

    eq_vae = AutoencoderKL.from_pretrained(args.hdm_repo, subfolder="vae", dtype=amp_dtype, token=hf_token).to(device)
    eq_vae.eval().requires_grad_(False)
    eq_mean, eq_std = get_eq_sdxl_stats(eq_vae, device, amp_dtype)

    init_local = args.init_ckpt_local
    if not args.resume and not init_local and args.init_ckpt_repo and args.init_ckpt_file:
        init_local = hf_hub_download(args.init_ckpt_repo, args.init_ckpt_file, token=hf_token)
    model = load_hdm_eqsdxl(
        hdm_repo=args.hdm_repo,
        device=device,
        grad_ckpt=False,  # Per-step replay checkpointing handles activations cleanly in Stage 2
        resume_path=args.resume if not args.use_lora else "",
        init_ckpt_local=init_local,
        hf_token=hf_token,
        mmdit_layers=0,
        te_layers=te_layers,
        te_num_hidden_layers=int(qwen_raw.config.num_hidden_layers),
        tread_rate=0.0,
    )
    if args.use_lora:
        train_params = inject_student_lora(model, rank=args.lora_rank, alpha=args.lora_alpha)
        if args.resume_lora and Path(args.resume_lora).is_file():
            load_lora_state_dict(model, load_file(args.resume_lora, device="cpu"))
            print(f"[lora] Resumed Student LoRA from {args.resume_lora}", flush=True)
    else:
        model.requires_grad_(True)
        train_params = [p for p in model.parameters() if p.requires_grad]
        print(f"[student] Full fine-tuning enabled ({sum(p.numel() for p in train_params)/1e6:.2f}M trainable params, muP lr={args.lr}).", flush=True)

    def _make_optim(lr_val: float) -> torch.optim.Optimizer:
        if args.use_lora:
            return torch.optim.AdamW(
                train_params, lr=lr_val, betas=(0.9, 0.99), weight_decay=args.weight_decay, fused=(device.type == "cuda")
            )
        return build_mup_optimizer(
            model, base_lr=lr_val, weight_decay=args.weight_decay, use_cuda=(device.type == "cuda")
        )

    wandb_run = None
    if args.wandb_project:
        try:
            import wandb

            wandb_run = wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name or None,
                config=vars(args),
                resume="allow",
            )
        except Exception as exc:
            print(f"[wandb] Disabled ({exc})", flush=True)

    val_prompts = load_val_prompts(args.val_prompts_file, num_prompts=args.val_num_prompts)
    save_dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.save_dtype]

    def _save_ckpt(stage_i: int, step_i: int, tag: str):
        if args.use_lora:
            lora_sd = extract_lora_state_dict(model)
            atomic_save_safetensors(lora_sd, out_dir / "lora_latest.safetensors")
            full_sd = export_merged_xudit_state_dict(model)
            atomic_save_safetensors(cast_state_dict_floating(full_sd, save_dtype), out_dir / "hdm_any_opd_latest.safetensors")
        else:
            full_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            atomic_save_safetensors(full_sd, out_dir / "hdm_any_opd_latest.safetensors")
        tagged = out_dir / f"hdm_any_opd_{tag}.safetensors"
        atomic_save_safetensors(cast_state_dict_floating(full_sd, save_dtype), tagged)
        removed = prune_old_checkpoints(out_dir, args.keep_last_n, prefix="hdm_any_opd_")
        (out_dir / "train_state.json").write_text(
            json.dumps({"stage": stage_i, "step": step_i, "tag": tag, "time": time.time()}, indent=2),
            encoding="utf-8",
        )
        print(f"[ckpt] Saved {tagged.name} + hdm_any_opd_latest.safetensors (pruned={len(removed)})", flush=True)

    if args.val_step0:
        gp = run_validation(
            model, text_encoder, tokenizer, eq_vae, eq_mean, eq_std, out_dir, 0, "base",
            device, amp_dtype, val_prompts, student_sigmas, resolution=args.target_res, cfg_scale=args.student_cfg, seed=args.seed,
        )
        print(f"[val] Baseline grid -> {gp}", flush=True)
        if wandb_run is not None:
            import wandb
            wandb_run.log({"val/grid": wandb.Image(str(gp))}, step=0)

    # ======================================================================
    # STAGE 1: Offline Anchoring / Warm Start (Sec. 3.3, Eq. 4-5)
    # ======================================================================
    if args.start_stage == 1 and args.anchor_steps > 0:
        print(f"\n=== Stage 1: Offline Anchoring ({args.anchor_steps} steps, M={args.anchor_num_levels} levels, lr={args.lr}) ===", flush=True)
        model.set_grad_ckpt(True)
        anchor_sigmas = [float(i) / float(args.anchor_num_levels) for i in range(1, args.anchor_num_levels + 1)]
        opt1 = _make_optim(args.lr)

        anchor_stream = AnimaGenAnchorStream(
            hf_repo=args.anchor_hf_repo,
            start_shard=args.anchor_start_shard,
            num_shards=args.anchor_num_shards,
            crop_size=args.target_res,
            batch_size=args.anchor_batch_size,
            decode_workers=args.decode_workers,
            cfg_drop=0.1,
            seed=args.seed,
            hf_token=hf_token,
        )
        stop_evt = threading.Event()
        model.train()
        opt1.zero_grad(set_to_none=True)
        s1_step = int(args.start_step) if args.start_stage == 1 else 0
        acc = 0
        acc_losses = []
        t0 = time.time()

        try:
            for u8_cpu, pm_cpu, ar_cpu, caps in anchor_stream.batches(stop_evt):
                u8 = u8_cpu.to(device, non_blocking=True)
                z_star = encode_eq_sdxl_u8(eq_vae, u8, eq_mean, eq_std, amp_dtype, sample_mode="mode")
                bsz = z_star.shape[0]
                ctx = encode_hdm_text(text_encoder, tokenizer, caps, device, amp_dtype)
                pm = pm_cpu.to(device=device, dtype=amp_dtype, non_blocking=True)
                ar = ar_cpu.to(device=device, dtype=amp_dtype, non_blocking=True)

                # Eq. (4)-(5): Uniformly draw from M discrete noise levels
                sig_m = torch.tensor(
                    [anchor_sigmas[rng.randrange(len(anchor_sigmas))] for _ in range(bsz)],
                    device=device,
                    dtype=torch.float32,
                )
                eps = torch.randn_like(z_star)
                s_4d = sig_m.view(bsz, 1, 1, 1)
                z_m = (1.0 - s_4d) * z_star + s_4d * eps
                v_tgt = eps - z_star

                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    v_pred = model(z_m.to(amp_dtype), sig_m.to(amp_dtype), ctx=ctx, pos_map=pm, addon_info=ar, tread_rate=0.0)
                loss = F.mse_loss(v_pred.float(), v_tgt)
                (loss / float(args.anchor_grad_accum)).backward()
                acc_losses.append(float(loss.detach().item()))
                acc += 1

                if acc >= args.anchor_grad_accum:
                    gn = torch.nn.utils.clip_grad_norm_(train_params, args.grad_clip)
                    opt1.step()
                    opt1.zero_grad(set_to_none=True)
                    s1_step += 1
                    ml = float(np.mean(acc_losses))
                    gn_v = float(gn.item()) if torch.is_tensor(gn) else float(gn)
                    acc_losses.clear()
                    acc = 0

                    if s1_step % 10 == 0 or s1_step == 1 or s1_step == args.anchor_steps:
                        dt = (time.time() - t0) / (10.0 if s1_step > 1 else 1.0)
                        t0 = time.time()
                        print(f"[Anchor {s1_step:04d}/{args.anchor_steps}] loss={ml:.4f} | gn={gn_v:.2f} | {dt:.2f}s/step", flush=True)
                        if wandb_run is not None:
                            wandb_run.log({"anchor/loss": ml, "anchor/grad_norm": gn_v}, step=s1_step)

                    if s1_step >= args.anchor_steps:
                        break
        finally:
            stop_evt.set()

        _save_ckpt(stage_i=2, step_i=0, tag=f"anchor_{s1_step:04d}")
        gp = run_validation(
            model, text_encoder, tokenizer, eq_vae, eq_mean, eq_std, out_dir, s1_step, "anchor",
            device, amp_dtype, val_prompts, student_sigmas, resolution=args.target_res, cfg_scale=args.student_cfg, seed=args.seed,
        )
        print(f"[val] Post-Anchoring grid -> {gp}", flush=True)
        if wandb_run is not None:
            import wandb
            wandb_run.log({"val/grid": wandb.Image(str(gp))}, step=s1_step)

        del opt1
        gc.collect()
        torch.cuda.empty_cache()

    # ======================================================================
    # STAGE 2: Heterogeneous On-Policy Distillation (Sec. 3.4, Eq. 6-12)
    # ======================================================================
    print(f"\n=== Stage 2: Any-OPD ({args.opd_steps} steps, N_S={args.student_steps}, N_T={args.teacher_steps}, r=[{args.r_min}..{args.r_max}]) ===", flush=True)
    model.set_grad_ckpt(False)  # Individual per-step replay checkpointing handles activations

    # Load Frozen DINOv2-Base CLS Extractor + Anima Teacher + Prompt Index
    print(f"[dinov2] Loading frozen {args.dinov2_repo}...", flush=True)
    dinov2 = FrozenDINOv2CLS(args.dinov2_repo, img_size=224, hf_token=hf_token).to(device=device, dtype=amp_dtype)
    dinov2.eval().requires_grad_(False)

    teacher = AnimaTeacherRefiner(
        variant=args.teacher_variant,
        device=device,
        dtype=amp_dtype,
        use_fp8=(not args.no_teacher_fp8),
        compile_blocks=False,
        offload_to_cpu=False,
        hf_token=hf_token,
    )
    # Pre-read teacher's exact discrete sigma schedule for noise-level matching (Eq. 10)
    teacher.pipe.scheduler.set_timesteps(args.teacher_steps, device=device)
    teacher_sigmas = teacher.pipe.scheduler.sigmas.detach().cpu().tolist()
    print(f"[schedule] Student N_S={args.student_steps} sigmas: {[round(s, 3) for s in student_sigmas[:5]]}...0.0", flush=True)
    print(f"[schedule] Teacher N_T={args.teacher_steps} sigmas: {[round(s, 3) for s in teacher_sigmas[:5]]}...0.0", flush=True)

    prompt_index = DanbooruPromptARIndex.load_or_build(
        index_dir=Path(args.prompt_index_dir),
        danbooru_repo=args.danbooru_repo,
        min_score=args.danbooru_min_score,
        min_year=args.danbooru_min_year,
        hf_token=hf_token,
    )
    buckets = get_ar_buckets(args.target_res) if args.multi_ar else [(args.target_res, args.target_res)]

    opt2 = _make_optim(args.opd_lr)

    if device.type == "cuda":
        print(f"[vram] Stage 2 static resident VRAM (HDM+LoRA + EQ-VAE + DINOv2 + Anima): {torch.cuda.memory_allocated(device)/(1024**3):.2f} GB", flush=True)

    pos_cache: dict[tuple[int, int], torch.Tensor] = {}

    def _get_pos(w: int, h: int) -> torch.Tensor:
        if (w, h) not in pos_cache:
            pos_cache[(w, h)] = make_axial_pos_no_cache(h // 16, w // 16, device=device, dtype=amp_dtype)[None]
        return pos_cache[(w, h)]

    s2_step = int(args.start_step) if args.start_stage == 2 else 0
    step_offset = args.anchor_steps if args.anchor_steps > 0 else 0
    t_log = time.time()

    while s2_step < args.opd_steps:
        opt2.zero_grad(set_to_none=True)
        step_losses: list[float] = []
        step_cos: list[float] = []
        step_sig_t: list[float] = []
        step_replay_len: list[int] = []

        for acc_i in range(args.grad_accum):
            bw, bh = rng.choice(buckets)
            raw_p = [prompt_index.get_row(rng.randrange(len(prompt_index)))[0] for _ in range(args.batch_size)]
            hdm_p = [normalize_anima_caption(p, tag_shuffle=False, tag_dropout=0.0) for p in raw_p]
            bsz = len(raw_p)

            # 1) Draw projection radius r ~ U{r_min..r_max}, compute teacher sigma_k^T & matched student j (Eq. 10)
            r_lo = max(1, min(args.r_min, args.teacher_steps))
            r_hi = max(r_lo, min(args.r_max, args.teacher_steps))
            r_val = rng.randint(r_lo, r_hi)
            k_idx = max(0, min(args.teacher_steps - 1, args.teacher_steps - r_val))
            sigma_k_t = float(teacher_sigmas[k_idx])
            j_idx = match_student_step_by_noise(student_sigmas, sigma_k_t)
            if args.max_replay_steps > 0:
                j_idx = max(j_idx, args.student_steps - int(args.max_replay_steps))
            step_sig_t.append(sigma_k_t)
            step_replay_len.append(args.student_steps - j_idx)

            pm = _get_pos(bw, bh).expand(bsz, -1, -1)
            log_ar = torch.full((bsz,), math.log(float(bw) / float(bh)), device=device, dtype=amp_dtype)

            # 2) Deterministic Student Rollout (no_grad, Eq. 7) + Teacher Refinement (no_grad, Eq. 8-9)
            model.eval()
            with torch.no_grad():
                pos_emb = encode_hdm_text(text_encoder, tokenizer, hdm_p, device, amp_dtype)
                neg_emb = encode_hdm_text(text_encoder, tokenizer, [VAL_NEG_PROMPT] * bsz, device, amp_dtype)
                z0 = torch.randn((bsz, 4, bh // 8, bw // 8), device=device, dtype=torch.float32)

                z_stu_clean, z_j = student_rollout_cache_zj(
                    model, z0, pos_emb, neg_emb, pm, log_ar,
                    student_sigmas=student_sigmas, cache_idx_j=j_idx, cfg_scale=args.student_cfg, amp_dtype=amp_dtype,
                )
                x_s_m11 = decode_eq_sdxl_to_m11(eq_vae, z_stu_clean, eq_mean, eq_std, chunk=bsz)

                x_ref_m11, actual_sig = teacher.refine_batch(
                    x_s_m11,
                    prompts=raw_p,
                    strength=sigma_k_t,
                    num_steps=args.teacher_steps,
                    cfg_scale=args.teacher_cfg,
                    neg_prompt=NEG_PROMPT_ANIMA_AESTHETIC,
                    vae_chunk=bsz,
                )
                f_ref = dinov2(x_ref_m11).detach()

                # Periodic diagnostic Student vs Teacher pair image
                if acc_i == 0 and args.pair_log_every_steps > 0 and (s2_step == 0 or (s2_step + 1) % args.pair_log_every_steps == 0):
                    pair_p = out_dir / f"any_opd_pair_step_{s2_step + 1:05d}.jpg"
                    save_pair_comparison(m11_to_pil(x_s_m11), m11_to_pil(x_ref_m11), actual_sig, pair_p, max_pairs=min(4, bsz))
                    if wandb_run is not None:
                        import wandb
                        wandb_run.log({"opd/student_vs_teacher": wandb.Image(str(pair_p))}, step=step_offset + s2_step + 1)

            # 3) Differentiable Student Replay z_j -> N_S (Eq. 11) + Frozen DINOv2 CLS Loss (Eq. 12)
            model.train()
            z_hat = student_replay_from_zj(
                model, z_j, pos_emb, neg_emb, pm, log_ar,
                student_sigmas=student_sigmas, start_idx_j=j_idx, cfg_scale=args.student_cfg, amp_dtype=amp_dtype,
            )
            x_hat_s = decode_eq_sdxl_checkpointed(eq_vae, z_hat, eq_mean, eq_std, amp_dtype)
            f_s = dinov2(x_hat_s)

            cos_sim = F.cosine_similarity(f_s, f_ref, dim=-1)
            loss_opd = (1.0 - cos_sim).mean()
            (loss_opd / float(args.grad_accum)).backward()

            step_losses.append(float(loss_opd.detach().item()))
            step_cos.append(float(cos_sim.detach().mean().item()))

        gn = torch.nn.utils.clip_grad_norm_(train_params, args.grad_clip)
        gn_v = float(gn.item()) if torch.is_tensor(gn) else float(gn)
        if math.isfinite(gn_v):
            opt2.step()
        else:
            print(f"[Any-OPD] WARNING: non-finite grad_norm={gn_v}, skipping optimizer step.", flush=True)
        opt2.zero_grad(set_to_none=True)
        s2_step += 1
        wb_step = step_offset + s2_step

        ml = float(np.mean(step_losses))
        mc = float(np.mean(step_cos))
        ms = float(np.mean(step_sig_t))
        mr = float(np.mean(step_replay_len))
        dt = time.time() - t_log
        t_log = time.time()
        peak_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
        print(
            f"[Any-OPD {s2_step:04d}/{args.opd_steps}] loss={ml:.4f} | dino_cos={mc:.4f} | "
            f"sig_T={ms:.2f} | replay={mr:.1f}st | gn={gn_v:.2f} | {dt:.1f}s/step | peak={peak_gb:.1f}GB",
            flush=True,
        )
        if wandb_run is not None:
            wandb_run.log(
                {
                    "opd/loss": ml,
                    "opd/dino_cos": mc,
                    "opd/teacher_sigma": ms,
                    "opd/replay_steps": mr,
                    "opd/grad_norm": gn_v,
                },
                step=wb_step,
            )

        if args.val_every_steps > 0 and (s2_step % args.val_every_steps == 0 or s2_step == args.opd_steps):
            gp = run_validation(
                model, text_encoder, tokenizer, eq_vae, eq_mean, eq_std, out_dir, s2_step, "opd",
                device, amp_dtype, val_prompts, student_sigmas, resolution=args.target_res, cfg_scale=args.student_cfg, seed=args.seed,
            )
            print(f"[val] Any-OPD step {s2_step} grid -> {gp}", flush=True)
            if wandb_run is not None:
                import wandb
                wandb_run.log({"val/grid": wandb.Image(str(gp))}, step=wb_step)

        if args.save_every_steps > 0 and (s2_step % args.save_every_steps == 0 or s2_step == args.opd_steps):
            _save_ckpt(stage_i=2, step_i=s2_step, tag=f"opd_step_{s2_step:05d}")

    prompt_index.close()
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
