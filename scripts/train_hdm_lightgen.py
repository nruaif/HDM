#!/usr/bin/env python3
"""
LightGen / MAR Training Script adapting HDM-xut-340M-anime to FLUX.2 128ch VAE at 256x256.

Combines:
  - LightGen (arXiv:2503.08619) / MAR Masked Autoregressive Encoder-Decoder + Tiny `DiffMLP`
  - Pretrained `KBlueLeaf/HDM-xut-340M-anime` backbone with **MMDiT** (`mmdit_layers=4`)
  - **3-scale Qwen3-0.6B** text embeddings (`te_layers="10,19,28"`)
  - **FLUX.2 VAE** 128ch `p=1` BN-normalized latents (`[B, 128, 16, 16]` = 256 tokens at 256px)
  - On-the-fly latent **HDM Shifted Square Crop** (`pos_map` + `log_ar`) over precached 3M Danbooru2026 shards
  - Periodic 64-step MAR CFG validation grid + W&B logging + atomic checkpointing & auto-resume.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from diffusers import AutoencoderKLFlux2
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from xut.modules.axial_rope import make_axial_pos  # noqa: E402
from xut.modules.lightgen_mar import LightGenXUDiT  # noqa: E402
from xut.optim import CautiousAdamW  # noqa: E402
from xut.train_helpers import (  # noqa: E402
    VAL_NEG_PROMPT,
    MultiLayerTextEncoder,
    _adapt_ctx_proj_weight,
    _is_mmdit_txt_key,
    atomic_save_safetensors,
    cast_state_dict_floating,
    clean_state_dict,
    load_val_prompts,
    normalize_anima_caption,
    parse_te_layers,
    prune_old_checkpoints,
    shifted_square_crop_latent,
)
from xut.xut import XUDiT  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Train LightGen-HDM (MAR + DiffMLP) on FLUX.2 256px precached Danbooru2026.")
    p.add_argument("--cache_dir", type=str, required=True, help="Directory containing shard_XXXXX.safetensors + .meta.json")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--hdm_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime")
    p.add_argument("--flux2_repo", type=str, default="black-forest-labs/FLUX.2-dev")
    p.add_argument("--te_repo", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--te_layers", type=str, default="10,19,28")
    p.add_argument("--max_txt_len", type=int, default=128)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--auto_resume", action="store_true", help="Auto-resume from output_dir/lightgen_hdm_latest.safetensors")
    p.add_argument("--hf_token", type=str, default=None)

    # Architecture
    p.add_argument("--mmdit_layers", type=int, default=4)
    p.add_argument("--mmdit_separate_attn", action="store_true", default=True)
    p.add_argument("--num_buffer_tokens", type=int, default=16)
    p.add_argument("--diff_hidden_dim", type=int, default=1024)
    p.add_argument("--diff_depth", type=int, default=4)

    # MAR / LightGen loss
    p.add_argument("--mask_ratio_min", type=float, default=0.7)
    p.add_argument("--mask_ratio_max", type=float, default=1.0)
    p.add_argument("--mask_ratio_std", type=float, default=0.25)
    p.add_argument("--diff_batch_mul", type=int, default=4)
    p.add_argument("--logit_normal_std", type=float, default=1.0)
    p.add_argument("--cfg_drop_prob", type=float, default=0.1)
    p.add_argument("--tag_dropout", type=float, default=0.1)

    # Optimization
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.05, help="muP base_lr (default 0.05 -> ~5e-5 on dim=1024) or raw AdamW lr if --no_mup")
    p.add_argument("--no_mup", action="store_true", help="Use standard LightGen AdamW lr (e.g. 1e-4) instead of muP scaling")
    p.add_argument("--fresh_lr_mult", type=float, default=3.0, help="LR multiplier for fresh in_patch/mask_token/diff_mlp")
    p.add_argument("--weight_decay", type=float, default=0.02)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--lr_schedule", type=str, default="constant", choices=["constant", "cosine"])
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--cautious_wd", action="store_true", default=True)
    p.add_argument("--ema_decay", type=float, default=0.9999)
    p.add_argument("--ema_start_step", type=int, default=500)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)

    # Performance
    p.add_argument("--grad_ckpt", type=str, default="false", choices=["false", "true", "half"])
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile_mode", type=str, default="default")

    # Validation & Checkpointing
    p.add_argument("--val_every_mins", type=float, default=30.0)
    p.add_argument("--save_every_mins", type=float, default=30.0)
    p.add_argument("--val_every_steps", type=int, default=0)
    p.add_argument("--save_every_steps", type=int, default=0)
    p.add_argument("--val_prompts_file", type=str, default="")
    p.add_argument("--val_num_prompts", type=int, default=12)
    p.add_argument("--mar_steps", type=int, default=64)
    p.add_argument("--diff_steps", type=int, default=20)
    p.add_argument("--val_cfg", type=float, default=4.0)
    p.add_argument("--cfg_schedule", type=str, default="linear", choices=["linear", "constant"])
    p.add_argument("--val_temp", type=float, default=1.0)
    p.add_argument("--val_at_step0", action="store_true")
    p.add_argument("--keep_last_n", type=int, default=3)
    p.add_argument("--save_dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--log_every", type=int, default=20)

    # W&B
    p.add_argument("--wandb_project", type=str, default="")
    p.add_argument("--wandb_run_name", type=str, default="")
    return p.parse_args()


# ---------------------------------------------------------------------------
# 1. FLUX.2 Unpatchify + Decode (used ONLY during validation)
# ---------------------------------------------------------------------------
def unpatchify_flux2_latents(z128: torch.Tensor) -> torch.Tensor:
    """[B, 128, H/16, W/16] -> [B, 32, H/8, W/8]."""
    b, c, h, w = z128.shape
    return z128.view(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)


@torch.no_grad()
def decode_flux2_latents(
    vae: AutoencoderKLFlux2,
    z128_norm: torch.Tensor,
    bn_mean: torch.Tensor,
    bn_std: torch.Tensor,
    amp_dtype: torch.dtype,
) -> list[Image.Image]:
    z128 = z128_norm.float() * bn_std + bn_mean
    z32 = unpatchify_flux2_latents(z128).to(amp_dtype)
    imgs = []
    for i in range(z32.size(0)):
        dec = vae.decode(z32[i : i + 1]).sample.float()
        dec = (dec / 2.0 + 0.5).clamp(0.0, 1.0)
        arr = (dec[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype("uint8")
        imgs.append(Image.fromarray(arr))
    return imgs


def make_image_grid(imgs: list[Image.Image], cols: int = 4) -> Image.Image:
    if not imgs:
        raise ValueError("Empty image list")
    w, h = imgs[0].size
    rows = math.ceil(len(imgs) / cols)
    grid = Image.new("RGB", (cols * w, rows * h), (0, 0, 0))
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        grid.paste(im, (c * w, r * h))
    return grid


# ---------------------------------------------------------------------------
# 2. RAM-Safe Precached FLUX.2 Shard Stream with On-the-Fly Shifted Square Crop
# ---------------------------------------------------------------------------
class PrecachedFlux2Dataset(IterableDataset):
    """
    Streams bucketed `shard_XXXXX.safetensors` + `.meta.json` produced by
    `precache_danbooru_flux2_256.py`, applying exact HDM Shifted Square Crop
    (`crop_lat_size=16, patch_size=1`) directly in 128ch latent space!
    """

    def __init__(
        self,
        cache_dir: str | Path,
        tag_dropout: float = 0.1,
        cfg_drop_prob: float = 0.1,
        seed: int = 42,
    ):
        super().__init__()
        self.cache_dir = Path(cache_dir)
        self.tag_dropout = float(tag_dropout)
        self.cfg_drop_prob = float(cfg_drop_prob)
        self.seed = int(seed)
        self.shards = sorted(self.cache_dir.glob("shard_*.safetensors"))
        if not self.shards:
            raise FileNotFoundError(f"No shard_*.safetensors found in {self.cache_dir}!")

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        wid = worker_info.id if worker_info is not None else 0
        n_workers = worker_info.num_workers if worker_info is not None else 1
        rng = random.Random(self.seed + wid * 10007)

        epoch = 0
        while True:
            shard_list = list(self.shards)
            rng.shuffle(shard_list)
            my_shards = shard_list[wid::n_workers] if len(shard_list) >= n_workers else shard_list
            for st_path in my_shards:
                meta_path = st_path.with_suffix(".meta.json")
                if not meta_path.is_file():
                    continue
                try:
                    tensors = load_file(str(st_path), device="cpu")
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception as e:
                    print(f"[data] Skipping unreadable shard {st_path.name}: {e}", flush=True)
                    continue

                buckets = meta.get("buckets", {})
                index_pairs: list[tuple[str, int]] = []
                for b_key, caps in buckets.items():
                    t_key = f"lat_{b_key}"
                    if t_key not in tensors:
                        continue
                    n_b = min(len(caps), int(tensors[t_key].size(0)))
                    for i in range(n_b):
                        index_pairs.append((b_key, i))
                rng.shuffle(index_pairs)

                for b_key, idx in index_pairs:
                    z_full = tensors[f"lat_{b_key}"][idx].float()  # [128, H/16, W/16]
                    z_crop, pos_map, log_ar = shifted_square_crop_latent(
                        z_full, crop_lat_size=16, patch_size=1
                    )
                    if rng.random() < self.cfg_drop_prob:
                        cap = ""
                    else:
                        cap = normalize_anima_caption(
                            buckets[b_key][idx],
                            tag_shuffle=True,
                            tag_dropout=self.tag_dropout,
                        )
                    yield z_crop, pos_map, float(log_ar), cap

                del tensors, meta
            epoch += 1


def collate_lightgen(batch):
    zs, pms, ars, caps = zip(*batch)
    return (
        torch.stack(zs, dim=0),
        torch.stack(pms, dim=0),
        torch.tensor(ars, dtype=torch.float32),
        list(caps),
    )


# ---------------------------------------------------------------------------
# 3. Text Encoding (3-Scale Qwen3-0.6B, Empty-Batch Safe)
# ---------------------------------------------------------------------------
@torch.no_grad()
def encode_hdm_text(
    tokenizer,
    te: MultiLayerTextEncoder,
    texts: list[str],
    device: torch.device,
    amp_dtype: torch.dtype,
    max_len: int = 128,
    out_dim: int = 3072,
) -> torch.Tensor:
    toks = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    if toks["input_ids"].size(1) == 0:
        return torch.zeros((len(texts), 8, out_dim), device=device, dtype=amp_dtype)
    input_ids = toks["input_ids"].to(device, non_blocking=True)
    attn_mask = toks["attention_mask"].to(device, non_blocking=True)
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        emb = te(input_ids, attn_mask)
    return emb.to(amp_dtype)


# ---------------------------------------------------------------------------
# 4. Build / Load LightGenXUDiT from Pretrained HDM-340M
# ---------------------------------------------------------------------------
def build_lightgen_hdm(
    args,
    te_layers: list[int],
    te_num_hidden_layers: int,
    device: torch.device,
    hf_token: str | None,
) -> tuple[LightGenXUDiT, int]:
    cfg_path = hf_hub_download(args.hdm_repo, "transformer/config.json", token=hf_token)
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    for k in list(cfg.keys()):
        if k.startswith("_"):
            cfg.pop(k)

    base_ctx_dim = int(cfg["ctx_dim"])
    cfg["patch_size"] = 1
    cfg["input_dim"] = 128
    cfg["ctx_dim"] = base_ctx_dim * len(te_layers)
    cfg["addon_info_embs_dim"] = 1
    if args.mmdit_layers > 0:
        cfg["mmdit_layers"] = int(args.mmdit_layers)
        cfg["mmdit_separate_attn"] = bool(args.mmdit_separate_attn)

    xudit = XUDiT(**cfg)
    model = LightGenXUDiT(
        xudit=xudit,
        token_channels=128,
        num_buffer_tokens=args.num_buffer_tokens,
        diff_hidden_dim=args.diff_hidden_dim,
        diff_depth=args.diff_depth,
    )

    resume_step = 0
    resume_file = args.resume
    if not resume_file and args.auto_resume:
        cand = Path(args.output_dir) / "lightgen_hdm_latest.safetensors"
        if cand.is_file():
            resume_file = str(cand)

    if resume_file and Path(resume_file).is_file():
        sd = load_file(resume_file, device="cpu")
        sd = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in sd.items()}
        if any(k.startswith("diff_mlp.") or k.startswith("xudit.") for k in sd):
            model.load_state_dict(sd, strict=True)
            meta_p = Path(resume_file).with_suffix(".json")
            if meta_p.is_file():
                try:
                    resume_step = int(json.loads(meta_p.read_text(encoding="utf-8")).get("step", 0))
                except Exception:
                    pass
            print(f"[init] Resumed LightGenXUDiT from {resume_file} (step={resume_step})", flush=True)
            return model.to(device), resume_step

    # Otherwise adapt pretrained base HDM-340M transformer weights into `model.xudit`
    src_path = hf_hub_download(args.hdm_repo, "transformer/diffusion_pytorch_model.safetensors", token=hf_token)
    sd = clean_state_dict(load_file(src_path, device="cpu"))
    ctx_msg = _adapt_ctx_proj_weight(sd, model.xudit, te_layers, te_num_hidden_layers, base_ctx_dim)

    # Drop 4ch p=2 patch projections (fresh 128ch p=1 `in_patch` is initialized for FLUX.2)
    sd = {
        k: v
        for k, v in sd.items()
        if not k.startswith(("in_patch.", "out_patch.", "tag_ple.", "d_emb.", "w_emb.", "lfq_cond.", "reg_cls_"))
    }
    has_mmdit = any(_is_mmdit_txt_key(k) for k in sd)
    missing, unexpected = model.xudit.load_state_dict(sd, strict=False)
    bad_missing = [
        k
        for k in missing
        if not k.startswith(("in_patch.", "out_patch.", "addon_info_embs_proj."))
        and not (args.mmdit_layers > 0 and not has_mmdit and _is_mmdit_txt_key(k))
    ]
    assert not bad_missing and not unexpected, f"HDM base load mismatch: missing={bad_missing}, unexpected={unexpected}"
    if args.mmdit_layers > 0 and not has_mmdit:
        n_cloned = model.xudit.clone_mmdit_txt_from_img()
        print(f"[init] Cloned {n_cloned} MMDiT block(s) 1:1 from pretrained image stream.", flush=True)
    if ctx_msg:
        print(f"[init] {ctx_msg}", flush=True)

    tot_m = sum(p.numel() for p in model.parameters()) / 1e6
    diff_m = sum(p.numel() for p in model.diff_mlp.parameters()) / 1e6
    print(
        f"[init] Built LightGenXUDiT from {args.hdm_repo} "
        f"(total={tot_m:.2f}M, DiffMLP={diff_m:.2f}M, MMDiT={args.mmdit_layers}, TE={te_layers})",
        flush=True,
    )
    return model.to(device), resume_step


def build_optimizer(model: LightGenXUDiT, args, use_cuda: bool):
    fresh_prefixes = ("xudit.in_patch.", "buffer_tokens", "mask_token", "dec_out_norm.", "diff_mlp.")
    grouped: dict[tuple[float, float], list[nn.Parameter]] = defaultdict(list)

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_fresh = name.startswith(fresh_prefixes)
        no_wd = (p.ndim < 2) or ("norm" in name) or ("buffer_tokens" in name) or ("mask_token" in name)
        wd = 0.0 if no_wd else float(args.weight_decay)

        if args.no_mup:
            eff_lr = float(args.lr) * (float(args.fresh_lr_mult) if is_fresh else 1.0)
        else:
            if p.ndim < 2:
                fan_in = p.numel()
            elif p.ndim > 2:
                fan_in = math.prod(p.shape[1:])
            else:
                fan_in = p.shape[1]
            eff_lr = (float(args.lr) / float(fan_in)) * (float(args.fresh_lr_mult) if is_fresh else 1.0)
        grouped[(eff_lr, wd)].append(p)

    param_groups = [{"params": ps, "lr": lr_v, "weight_decay": wd_v} for (lr_v, wd_v), ps in grouped.items()]
    betas = (0.9, 0.99)  # Exact LightGen Sec. 4.1 betas
    if args.cautious_wd:
        return CautiousAdamW(param_groups, lr=args.lr, betas=betas, foreach=use_cuda)
    return torch.optim.AdamW(param_groups, lr=args.lr, betas=betas, fused=use_cuda)


def lr_multiplier(step: int, warmup_steps: int, total_steps: int, schedule: str) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if schedule == "cosine":
        prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    return 1.0


@torch.no_grad()
def update_ema(ema_sd: dict[str, torch.Tensor], model: nn.Module, decay: float):
    for k, v in model.state_dict().items():
        nk = k.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
        if nk in ema_sd and v.is_floating_point():
            ema_sd[nk].mul_(decay).add_(v.detach().float().cpu(), alpha=1.0 - decay)


@torch.no_grad()
def run_validation(
    model: LightGenXUDiT,
    ema_sd: dict[str, torch.Tensor] | None,
    te: MultiLayerTextEncoder,
    tokenizer,
    val_prompts: list[str],
    args,
    out_dir: Path,
    step: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    out_dim: int,
    hf_token: str | None,
    wandb_run=None,
):
    model.eval()
    backup_sd = None
    if ema_sd is not None and step >= args.ema_start_step:
        backup_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        load_sd = {k: v.to(device=device) for k, v in ema_sd.items()}
        model.load_state_dict(load_sd, strict=False)

    print(
        f"[val] Step {step}: generating {len(val_prompts)} images @ 256x256 "
        f"(MAR={args.mar_steps}st, DiffMLP={args.diff_steps}st, CFG={args.val_cfg} [{args.cfg_schedule}])...",
        flush=True,
    )
    t0 = time.time()

    pos_emb = encode_hdm_text(tokenizer, te, val_prompts, device, amp_dtype, max_len=args.max_txt_len, out_dim=out_dim)
    neg_emb = encode_hdm_text(
        tokenizer, te, [VAL_NEG_PROMPT] * len(val_prompts), device, amp_dtype, max_len=args.max_txt_len, out_dim=out_dim
    )
    pos_map = make_axial_pos(16, 16, dtype=amp_dtype, device=device).unsqueeze(0).expand(len(val_prompts), -1, -1)
    log_ar = torch.zeros((len(val_prompts), 1), device=device, dtype=amp_dtype)

    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        z128 = model.sample_mar(
            batch_size=len(val_prompts),
            lat_h=16,
            lat_w=16,
            pos_emb=pos_emb,
            neg_emb=neg_emb,
            pos_map=pos_map,
            addon_info=log_ar,
            mar_steps=args.mar_steps,
            diff_steps=args.diff_steps,
            cfg_scale=args.val_cfg,
            cfg_schedule=args.cfg_schedule,
            temperature=args.val_temp,
            seed=args.seed,
        )

    if backup_sd is not None:
        model.load_state_dict(backup_sd, strict=False)
        del backup_sd

    # Load FLUX.2 VAE briefly on GPU for decoding, then free
    vae = AutoencoderKLFlux2.from_pretrained(
        args.flux2_repo, subfolder="vae", torch_dtype=amp_dtype, token=hf_token
    ).to(device).eval()
    bn_mean = vae.bn.running_mean.to(device=device, dtype=torch.float32).view(1, 128, 1, 1)
    bn_std = torch.sqrt(
        vae.bn.running_var.to(device=device, dtype=torch.float32).view(1, 128, 1, 1)
        + float(vae.config.batch_norm_eps)
    )
    imgs = decode_flux2_latents(vae, z128, bn_mean, bn_std, amp_dtype)
    del vae, bn_mean, bn_std, z128
    if device.type == "cuda":
        torch.cuda.empty_cache()

    grid = make_image_grid(imgs, cols=4)
    val_dir = out_dir / "val"
    val_dir.mkdir(parents=True, exist_ok=True)
    grid_path = val_dir / f"val_step_{step:07d}.png"
    grid.save(grid_path)
    print(f"[val] Saved {grid_path} in {time.time() - t0:.1f}s", flush=True)

    if wandb_run is not None:
        import wandb

        wandb_run.log({"val/grid": wandb.Image(grid, caption=f"step {step}")}, step=step)

    model.train()


def save_checkpoint(
    model: LightGenXUDiT,
    ema_sd: dict[str, torch.Tensor] | None,
    out_dir: Path,
    step: int,
    save_dtype: torch.dtype | None,
    keep_last_n: int,
):
    raw_sd = {
        k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v.detach().cpu()
        for k, v in model.state_dict().items()
    }
    raw_sd = cast_state_dict_floating(raw_sd, save_dtype)

    step_path = out_dir / f"lightgen_hdm_step_{step:07d}.safetensors"
    latest_path = out_dir / "lightgen_hdm_latest.safetensors"
    atomic_save_safetensors(raw_sd, step_path)
    atomic_save_safetensors(raw_sd, latest_path)

    meta_json = json.dumps({"step": int(step), "time": time.time()}, indent=2)
    step_path.with_suffix(".json").write_text(meta_json, encoding="utf-8")
    latest_path.with_suffix(".json").write_text(meta_json, encoding="utf-8")

    if ema_sd is not None:
        ema_save = cast_state_dict_floating(ema_sd, save_dtype)
        atomic_save_safetensors(ema_save, out_dir / "lightgen_hdm_ema_latest.safetensors")

    removed = prune_old_checkpoints(out_dir, keep_last_n=keep_last_n, prefix="lightgen_hdm_step_")
    for rp in removed:
        (out_dir / rp).with_suffix(".json").unlink(missing_ok=True)
    print(f"[ckpt] Saved {step_path.name} (pruned {len(removed)} old)", flush=True)


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = args.hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    save_dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    save_dtype = save_dtype_map[args.save_dtype]

    # 1. Load 3-scale Qwen3-0.6B Text Encoder
    print(f"[te] Loading {args.te_repo} (layers={args.te_layers})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.te_repo, token=hf_token)
    qwen = AutoModel.from_pretrained(args.te_repo, torch_dtype=amp_dtype, token=hf_token).to(device).eval()
    qwen.requires_grad_(False)
    te_num_layers = int(qwen.config.num_hidden_layers)
    te_layers = parse_te_layers(args.te_layers, te_num_layers)
    te = MultiLayerTextEncoder(qwen, te_layers).to(device).eval()
    ctx_out_dim = int(qwen.config.hidden_size) * len(te_layers)

    # 2. Build LightGenXUDiT
    model, start_step = build_lightgen_hdm(args, te_layers, te_num_layers, device, hf_token)

    gc_mode = False if args.grad_ckpt == "false" else (True if args.grad_ckpt == "true" else "half")
    if args.compile and gc_mode:
        print("[perf] Disabling manual grad_ckpt because --compile is enabled.", flush=True)
        gc_mode = False
    model.set_grad_ckpt(gc_mode)
    if args.compile and device.type == "cuda":
        model.compile_blocks(mode=args.compile_mode, dynamic=True)
        print(f"[perf] Compiled LightGenXUDiT blocks (mode={args.compile_mode}, dynamic=True)", flush=True)

    # 3. Optimizer + CPU EMA shadow
    optimizer = build_optimizer(model, args, use_cuda=(device.type == "cuda"))
    base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    ema_sd: dict[str, torch.Tensor] | None = None
    if args.ema_decay > 0.0:
        ema_path = out_dir / "lightgen_hdm_ema_latest.safetensors"
        if start_step > 0 and ema_path.is_file():
            ema_sd = {k: v.float().cpu() for k, v in load_file(str(ema_path), device="cpu").items()}
            print(f"[ema] Resumed EMA weights from {ema_path.name}", flush=True)
        else:
            ema_sd = {
                k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v.detach().float().cpu().clone()
                for k, v in model.state_dict().items()
                if v.is_floating_point()
            }

    # 4. Dataset + DataLoader
    dataset = PrecachedFlux2Dataset(
        args.cache_dir,
        tag_dropout=args.tag_dropout,
        cfg_drop_prob=args.cfg_drop_prob,
        seed=args.seed + start_step,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=collate_lightgen,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    data_iter = iter(loader)

    val_prompts = load_val_prompts(args.val_prompts_file, num_prompts=args.val_num_prompts)

    wandb_run = None
    if args.wandb_project:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or None,
            config=vars(args),
        )

    if args.val_at_step0 and start_step == 0:
        run_validation(
            model, ema_sd, te, tokenizer, val_prompts, args, out_dir, 0, device, amp_dtype, ctx_out_dim, hf_token, wandb_run
        )

    # 5. Main Training Loop
    model.train()
    last_val_t = time.time()
    last_save_t = time.time()
    t_log = time.time()
    loss_acc = 0.0
    mr_acc = 0.0
    log_n = 0

    for step in range(start_step + 1, args.steps + 1):
        mult = lr_multiplier(step - 1, args.warmup_steps, args.steps, args.lr_schedule)
        for pg, blr in zip(optimizer.param_groups, base_lrs):
            pg["lr"] = blr * mult

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_mr = 0.0

        for _ in range(args.grad_accum):
            z0, pos_map, log_ar, caps = next(data_iter)
            z0 = z0.to(device, non_blocking=True)
            pos_map = pos_map.to(device, non_blocking=True)
            log_ar = log_ar.to(device, non_blocking=True)
            ctx = encode_hdm_text(tokenizer, te, caps, device, amp_dtype, max_len=args.max_txt_len, out_dim=ctx_out_dim)

            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                loss, info = model.forward_loss(
                    z0,
                    ctx=ctx,
                    pos_map=pos_map,
                    addon_info=log_ar,
                    mask_ratio_min=args.mask_ratio_min,
                    mask_ratio_max=args.mask_ratio_max,
                    mask_ratio_std=args.mask_ratio_std,
                    diff_batch_mul=args.diff_batch_mul,
                    logit_normal_std=args.logit_normal_std,
                )
            (loss / float(args.grad_accum)).backward()
            step_loss += float(loss.detach().item()) / float(args.grad_accum)
            step_mr += float(info["mask_ratio"]) / float(args.grad_accum)

        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm).item())
        optimizer.step()

        if ema_sd is not None and step >= args.ema_start_step:
            update_ema(ema_sd, model, args.ema_decay)

        loss_acc += step_loss
        mr_acc += step_mr
        log_n += 1

        if step % args.log_every == 0 or step == start_step + 1:
            dt = max(1e-3, time.time() - t_log)
            sps = log_n / dt
            avg_loss = loss_acc / log_n
            avg_mr = mr_acc / log_n
            peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
            print(
                f"[LightGen {step:07d}/{args.steps}] loss={avg_loss:.4f} | mr={avg_mr:.2f} | "
                f"gn={gn:.2f} | lr_m={mult:.3f} | {sps:.2f} st/s | peak={peak_gb:.1f}GB",
                flush=True,
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "train/loss": avg_loss,
                        "train/mask_ratio": avg_mr,
                        "train/grad_norm": gn,
                        "train/lr_mult": mult,
                        "train/steps_per_sec": sps,
                    },
                    step=step,
                )
            loss_acc = 0.0
            mr_acc = 0.0
            log_n = 0
            t_log = time.time()

        now = time.time()
        do_val = (args.val_every_steps > 0 and step % args.val_every_steps == 0) or (
            args.val_every_mins > 0 and (now - last_val_t) >= args.val_every_mins * 60.0
        )
        do_save = (args.save_every_steps > 0 and step % args.save_every_steps == 0) or (
            args.save_every_mins > 0 and (now - last_save_t) >= args.save_every_mins * 60.0
        )

        if do_val:
            run_validation(
                model, ema_sd, te, tokenizer, val_prompts, args, out_dir, step, device, amp_dtype, ctx_out_dim, hf_token, wandb_run
            )
            last_val_t = time.time()
        if do_save:
            save_checkpoint(model, ema_sd, out_dir, step, save_dtype, args.keep_last_n)
            last_save_t = time.time()

    save_checkpoint(model, ema_sd, out_dir, args.steps, save_dtype, args.keep_last_n)
    if wandb_run is not None:
        wandb_run.finish()
    gc.collect()
    print("[DONE] LightGen-HDM training complete!", flush=True)


if __name__ == "__main__":
    main()
