"""
Stage 2 (Cross-Space Distillation, arXiv:2606.32020 + DMD2):
Distill Base Anima Aesthetic (16ch Wan VAE) -> 4-Step CFG=1 HDM-340M (4ch EQ-SDXL VAE)
using the frozen Stage 1 `EQSDXLToAnimaBridge`.

Fits comfortably on 48GB VRAM (~15 GB static) by sharing ONE frozen Base Anima 2B backbone
for both the real teacher (LoRA off, CFG=5.5) and the online fake-score critic (LoRA on, CFG=1.0):
  1. Student HDM-340M runs 4-step DMD2 backward simulation (`t = [1.0, 0.75, 0.50, 0.25]`, CFG=1.0):
       - Steps `0 .. k-1` under `no_grad()`, step `k` with grad -> clean 4ch prediction `z0_stu`.
  2. Frozen `EQSDXLToAnimaBridge` (`forward_with_vae(..., grad_ckpt=True)`) maps `z0_stu -> z0_wan`
     (differentiable back into HDM-340M!).
  3. Critic update (`--critic_steps 4` per G step): trains lightweight LoRA (`rank=32`) on Anima
     transformer with Flow-Matching MSE on detached `z0_wan` so `v_fake` tracks the student distribution.
  4. Generator update (1 step): computes score-centered DMD2 gradient in Wan 16ch space:
       `g = (x0_fake - x0_real) / max(mean(|z0_wan - x0_real|), 1e-4)`
     and backprops `0.5 * ||z0_wan - sg(z0_wan - g)||^2` through frozen Bridge into HDM-340M!
  5. Inference & Validation: 4-step CFG=1 generation with HDM's fast native 4ch EQ-SDXL VAE
     (Bridge is NOT needed at inference!).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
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
from diffusers import AutoencoderKL, DiffusionPipeline
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import get_token
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoTokenizer, Qwen3Model

import xut.env
xut.env.TORCH_COMPILE = False
from xut.modules.axial_rope import make_axial_pos_no_cache
from xut.modules.csd_bridge import EQSDXLToAnimaBridge
from xut.train_helpers import (
    MultiLayerTextEncoder,
    atomic_save_safetensors,
    build_mup_optimizer,
    cast_state_dict_floating,
    decode_eq_sdxl,
    get_eq_sdxl_stats,
    load_hdm_eqsdxl,
    load_val_prompts,
    normalize_anima_caption,
    parse_te_layers,
    prune_old_checkpoints,
)
from xut.xut import XUDiT
from train_hdm_opd import (
    NEG_PROMPT_ANIMA_AESTHETIC,
    DanbooruPromptARIndex,
    encode_hdm_text,
    get_ar_buckets,
)


# ---------------------------------------------------------------------------
# 1. Zero-Dependency In-Place LoRA Wrapper for Shared-Backbone Fake-Score Critic
# ---------------------------------------------------------------------------
class _LoRALinear(nn.Module):
    """Wraps a frozen `nn.Linear` with toggleable low-rank LoRA adapters (real vs fake toggle)."""

    def __init__(self, base: nn.Linear, rank: int = 32, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.enabled = True

        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((rank, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def inject_anima_fake_lora(transformer: nn.Module, rank: int = 32, alpha: float = 32.0) -> list[nn.Parameter]:
    """Attach toggleable LoRA adapters to attention projections in `transformer.transformer_blocks`."""
    lora_params: list[nn.Parameter] = []
    targets = ("to_q", "to_k", "to_v", "to_out")
    n_wrapped = 0
    for blk in transformer.transformer_blocks:
        for attn_name in ("attn1", "attn2"):
            attn = getattr(blk, attn_name, None)
            if attn is None:
                continue
            for proj_name in targets:
                mod = getattr(attn, proj_name, None)
                if isinstance(mod, nn.Linear):
                    wrapped = _LoRALinear(mod, rank=rank, alpha=alpha)
                    setattr(attn, proj_name, wrapped)
                    lora_params.extend([wrapped.lora_A, wrapped.lora_B])
                    n_wrapped += 1
                elif isinstance(mod, nn.ModuleList) and len(mod) > 0 and isinstance(mod[0], nn.Linear):
                    wrapped = _LoRALinear(mod[0], rank=rank, alpha=alpha)
                    mod[0] = wrapped
                    lora_params.extend([wrapped.lora_A, wrapped.lora_B])
                    n_wrapped += 1
    print(
        f"[critic] Injected Fake-Score LoRA (rank={rank}) into {n_wrapped} Anima attn projections "
        f"({sum(p.numel() for p in lora_params)/1e6:.2f}M trainable params).",
        flush=True,
    )
    return lora_params


def set_lora_enabled(transformer: nn.Module, enabled: bool):
    for m in transformer.modules():
        if isinstance(m, _LoRALinear):
            m.enabled = enabled


# ---------------------------------------------------------------------------
# 2. 4-Step CFG=1 DMD2 Student Rollout & Validation
# ---------------------------------------------------------------------------
def student_4step_dmd2_rollout(
    model: XUDiT,
    z_noise: torch.Tensor,
    ctx: torch.Tensor,
    pos_map: torch.Tensor,
    log_ar: torch.Tensor,
    t_steps: list[float],
    grad_step_idx: int,
    amp_dtype: torch.dtype,
    tread_rate: float = 0.0,
) -> torch.Tensor:
    """
    DMD2 4-step CFG=1 backward simulation:
      - Steps `0 .. grad_step_idx - 1` run under `torch.no_grad()` (predict clean `x0`, re-noise to `t_{i+1}`).
      - Step `grad_step_idx` runs WITH gradients and returns the clean 4ch prediction `z0_stu = z_t - t * v_pred`.
    """
    device = z_noise.device
    b = z_noise.shape[0]
    z = z_noise.float()

    with torch.no_grad():
        for i in range(grad_step_idx):
            ti = float(t_steps[i])
            t_next = float(t_steps[i + 1])
            t_in = torch.full((b,), ti, device=device, dtype=amp_dtype)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                v = model(z.to(amp_dtype), t_in, ctx=ctx, pos_map=pos_map, addon_info=log_ar, tread_rate=0.0).float()
            x0_hat = z - ti * v
            z = (1.0 - t_next) * x0_hat + t_next * torch.randn_like(z)

    tk = float(t_steps[grad_step_idx])
    t_in = torch.full((b,), tk, device=device, dtype=amp_dtype)
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        v_grad = model(z.to(amp_dtype), t_in, ctx=ctx, pos_map=pos_map, addon_info=log_ar, tread_rate=tread_rate).float()
    return z - tk * v_grad


@torch.no_grad()
def student_4step_sample_eval(
    model: XUDiT,
    z_noise: torch.Tensor,
    ctx: torch.Tensor,
    pos_map: torch.Tensor,
    log_ar: torch.Tensor,
    t_steps: list[float],
    amp_dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Exact 4-step CFG=1 DMD2 inference matching training rollout."""
    device = z_noise.device
    b = z_noise.shape[0]
    z = z_noise.float().clone()
    n_steps = len(t_steps)
    for i, ti in enumerate(t_steps):
        t_in = torch.full((b,), float(ti), device=device, dtype=amp_dtype)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            v = model(z.to(amp_dtype), t_in, ctx=ctx, pos_map=pos_map, addon_info=log_ar, tread_rate=0.0).float()
        x0_hat = z - float(ti) * v
        if i < n_steps - 1:
            t_next = float(t_steps[i + 1])
            eps = torch.randn(z.shape, generator=generator, device=device, dtype=torch.float32)
            z = (1.0 - t_next) * x0_hat + t_next * eps
        else:
            z = x0_hat
    return z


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
    device: torch.device,
    amp_dtype: torch.dtype,
    prompts: list[str],
    t_steps: list[float],
    resolution: int = 512,
    seed: int = 42,
) -> Path:
    was_training = model.training
    model.eval()
    n = len(prompts)
    pos_emb = encode_hdm_text(text_encoder, tokenizer, prompts, device, amp_dtype)
    g = torch.Generator(device=device).manual_seed(seed)
    z = torch.randn((n, 4, resolution // 8, resolution // 8), generator=g, device=device, dtype=torch.float32)
    pos_sq = make_axial_pos_no_cache(resolution // 16, resolution // 16, device=device, dtype=amp_dtype)[None].expand(n, -1, -1)
    ar_sq = torch.zeros((n,), device=device, dtype=amp_dtype)

    imgs: list[Image.Image] = []
    chunk = 4 if resolution <= 512 else 2
    for i in range(0, n, chunk):
        z_gen = student_4step_sample_eval(
            model, z[i : i + chunk], pos_emb[i : i + chunk], pos_sq[i : i + chunk], ar_sq[i : i + chunk],
            t_steps=t_steps, amp_dtype=amp_dtype, generator=g,
        )
        imgs.extend(decode_eq_sdxl(eq_vae, z_gen, eq_mean, eq_std))

    cols = 4 if n >= 4 else n
    rows = (n + cols - 1) // cols
    grid = Image.new("RGB", (cols * resolution, rows * resolution), (16, 16, 20))
    for idx, im in enumerate(imgs):
        r, c = divmod(idx, cols)
        grid.paste(im, (c * resolution, r * resolution))

    grid_path = out_dir / f"val_4step_cfg1_step_{step:06d}.jpg"
    grid.save(grid_path, "JPEG", quality=88, optimize=True)
    if was_training:
        model.train()
    return grid_path


# ---------------------------------------------------------------------------
# 3. Main Stage 2 Cross-Space DMD2 Loop
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Stage 2 Cross-Space DMD2: Base Anima -> 4-step CFG=1 HDM-340M")
    # Student HDM & Stage 1 Bridge
    p.add_argument("--hdm_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime")
    p.add_argument("--init_ckpt_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime")
    p.add_argument("--init_ckpt_file", type=str, default="hdm-xut-340M-512px-note.safetensors")
    p.add_argument("--init_ckpt_local", type=str, default="")
    p.add_argument("--bridge_ckpt", type=str, required=True, help="Path to trained Stage 1 csd_bridge_latest.safetensors")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--start_step", type=int, default=0)
    p.add_argument("--mmdit_layers", type=int, default=0)
    p.add_argument("--te_layers", type=str, default="28")

    # Teacher Base Anima Aesthetic (NOT Turbo — DMD2 needs a true CFG score field!)
    p.add_argument("--anima_repo", type=str, default="CalamitousFelicitousness/Anima-1.0-Aesthetic-Diffusers")
    p.add_argument("--teacher_cfg", type=float, default=5.5, help="Real teacher CFG scale")
    p.add_argument("--lora_rank", type=int, default=32)
    p.add_argument("--lora_alpha", type=float, default=32.0)

    # Prompts & AR
    p.add_argument("--danbooru_repo", type=str, default="nyanko-devs/danbooru2026")
    p.add_argument("--prompt_index_dir", type=str, default="/tmp/danbooru2026_opd_prompt_ar_index")
    p.add_argument("--danbooru_min_score", type=int, default=10)
    p.add_argument("--danbooru_min_year", type=int, default=2018)
    p.add_argument("--target_res", type=int, default=512)
    p.add_argument("--multi_ar", action="store_true", help="Sample Danbooru AR buckets (default: 512x512 square for max speed)")

    # 4-step DMD2 schedule & optimization
    p.add_argument("--student_steps", type=int, default=4, help="Number of student inference steps (default 4)")
    p.add_argument("--batch_size", type=int, default=4, help="Microbatch size per DMD2 step")
    p.add_argument("--grad_accum", type=int, default=4, help="Generator gradient accumulation")
    p.add_argument("--critic_steps", type=int, default=4, help="Fake-score LoRA critic steps per generator update")
    p.add_argument("--dmd_tmin", type=float, default=0.15)
    p.add_argument("--dmd_tmax", type=float, default=0.95)
    p.add_argument("--t_shift", type=float, default=3.0, help="Flow-matching time shift for Anima critic/DMD2 timesteps (3.0 matches Anima)")
    p.add_argument("--norm_floor", type=float, default=0.25, help="Floor on DMD2 denominator mean(|z0 - x0_real|) to prevent low-t speckle amplification")
    p.add_argument("--lr", type=float, default=0.02, help="Student muP base LR (lower for DMD2 stability)")
    p.add_argument("--critic_lr", type=float, default=2e-4, help="Fake-score LoRA AdamW LR")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--tread_rate", type=float, default=0.0, help="Keep 0.0 for clean 4-step DMD2 gradients")
    p.add_argument("--max_steps", type=int, default=30000)

    # Logging, validation, checkpointing
    p.add_argument("--out_dir", type=str, default="/data/outputs/hdm_csd_dmd2_4step")
    p.add_argument("--val_prompts_file", type=str, default="")
    p.add_argument("--val_num_prompts", type=int, default=12)
    p.add_argument("--val_every_minutes", type=float, default=30.0)
    p.add_argument("--val_step0", action="store_true")
    p.add_argument("--save_every_minutes", type=float, default=60.0)
    p.add_argument("--keep_last_n", type=int, default=3)
    p.add_argument("--save_dtype", type=str, default="bf16", choices=["fp32", "bf16", "fp16"])
    p.add_argument("--log_every", type=int, default=1)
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

    t_steps = [1.0 - float(i) / float(args.student_steps) for i in range(args.student_steps)]
    print(f"[dmd2] {args.student_steps}-step CFG=1 schedule: {t_steps}", flush=True)

    # 1. Load Danbooru2026 prompt + AR index
    prompt_index = DanbooruPromptARIndex.load_or_build(
        index_dir=Path(args.prompt_index_dir),
        danbooru_repo=args.danbooru_repo,
        min_score=args.danbooru_min_score,
        min_year=args.danbooru_min_year,
        hf_token=hf_token,
    )
    buckets = get_ar_buckets(args.target_res) if args.multi_ar else [(args.target_res, args.target_res)]

    # 2. Load HDM Qwen3 TE + EQ-SDXL-VAE + Student HDM-340M
    print(f"[student] Loading Qwen3 TE, EQ-SDXL-VAE & HDM-340M from {args.hdm_repo}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.hdm_repo, subfolder="tokenizer", token=hf_token)
    qwen_raw = Qwen3Model.from_pretrained(args.hdm_repo, subfolder="text_encoder", dtype=amp_dtype, token=hf_token).to(device)
    qwen_raw.eval().requires_grad_(False)
    te_layers = parse_te_layers(args.te_layers, int(qwen_raw.config.num_hidden_layers))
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
        grad_ckpt=True,
        resume_path=args.resume,
        init_ckpt_local=init_local,
        hf_token=hf_token,
        mmdit_layers=args.mmdit_layers,
        te_layers=te_layers,
        te_num_hidden_layers=int(qwen_raw.config.num_hidden_layers),
        tread_rate=args.tread_rate,
    )
    g_optim = build_mup_optimizer(model, base_lr=args.lr, weight_decay=args.weight_decay, use_cuda=(device.type == "cuda"))

    # 3. Load frozen Stage 1 Bridge
    bridge = EQSDXLToAnimaBridge(in_latent_ch=4, out_latent_ch=16).to(device)
    bridge.load_state_dict(load_file(args.bridge_ckpt, device="cpu"), strict=True)
    bridge.to(device=device, dtype=amp_dtype).eval().requires_grad_(False)
    print(f"[bridge] Loaded frozen Stage 1 Bridge from {args.bridge_ckpt}", flush=True)

    # 4. Load Base Anima Aesthetic (shared backbone for real teacher + Fake-Score LoRA critic)
    print(f"[teacher] Loading Base Anima Aesthetic from {args.anima_repo} (dropping Wan VAE to save VRAM)...", flush=True)
    anima_pipe = DiffusionPipeline.from_pretrained(
        args.anima_repo,
        custom_pipeline=args.anima_repo,
        trust_remote_code=True,
        dtype=amp_dtype,
        token=hf_token,
    )
    # Free Anima's Wan VAE (not needed — Bridge maps directly into normalized Wan 16ch latent space!)
    anima_pipe.vae = None
    gc.collect()
    anima_pipe.transformer.to(device, dtype=amp_dtype).eval().requires_grad_(False)
    anima_pipe.text_encoder.to(device, dtype=amp_dtype).eval().requires_grad_(False)
    anima_pipe.llm_adapter.to(device, dtype=amp_dtype).eval().requires_grad_(False)
    if hasattr(anima_pipe.transformer, "enable_gradient_checkpointing"):
        anima_pipe.transformer.enable_gradient_checkpointing()

    lora_params = inject_anima_fake_lora(anima_pipe.transformer, rank=args.lora_rank, alpha=args.lora_alpha)
    c_optim = torch.optim.AdamW(lora_params, lr=args.critic_lr, betas=(0.9, 0.99), weight_decay=0.0, fused=(device.type == "cuda"))

    if device.type == "cuda":
        print(f"[vram] Static resident VRAM (Student + Bridge + Shared Anima + LoRA): {torch.cuda.memory_allocated(device)/(1024**3):.2f} GB", flush=True)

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
    global_step = int(args.start_step)

    def _save_ckpt(tag: str):
        sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        atomic_save_safetensors(sd_cpu, out_dir / "hdm_csd_dmd2_latest.safetensors")
        tagged = out_dir / f"hdm_csd_dmd2_{tag}.safetensors"
        atomic_save_safetensors(cast_state_dict_floating(sd_cpu, save_dtype), tagged)
        removed = prune_old_checkpoints(out_dir, args.keep_last_n, prefix="hdm_csd_dmd2_")
        (out_dir / "train_state.json").write_text(
            json.dumps({"step": global_step, "tag": tag, "t_steps": t_steps, "time": time.time()}, indent=2),
            encoding="utf-8",
        )
        print(f"[ckpt] Saved {tagged.name} + hdm_csd_dmd2_latest.safetensors (pruned={len(removed)})", flush=True)

    if args.val_step0:
        gp = run_validation(
            model, text_encoder, tokenizer, eq_vae, eq_mean, eq_std, out_dir, global_step,
            device, amp_dtype, val_prompts, t_steps=t_steps, resolution=args.target_res, seed=args.seed,
        )
        print(f"[val] Step 0 4-step CFG=1 grid -> {gp}", flush=True)
        if wandb_run is not None:
            import wandb
            wandb_run.log({"val/grid_4step_cfg1": wandb.Image(str(gp))}, step=global_step)

    pos_cache: dict[tuple[int, int], torch.Tensor] = {}

    def _get_pos(w: int, h: int) -> torch.Tensor:
        if (w, h) not in pos_cache:
            pos_cache[(w, h)] = make_axial_pos_no_cache(h // 16, w // 16, device=device, dtype=amp_dtype)[None]
        return pos_cache[(w, h)]

    def _sample_prompt_batch() -> tuple[int, int, list[str], list[str]]:
        bw, bh = rng.choice(buckets)
        raw = [prompt_index.get_row(rng.randrange(len(prompt_index)))[0] for _ in range(args.batch_size)]
        hdm = [normalize_anima_caption(p, tag_shuffle=False, tag_dropout=0.0) for p in raw]
        return bw, bh, raw, hdm

    @torch.no_grad()
    def _anima_vel(z_5d: torch.Tensor, t_1d: torch.Tensor, pos_e: torch.Tensor, neg_e: torch.Tensor | None, pad_m: torch.Tensor, cfg: float) -> torch.Tensor:
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            v_c = anima_pipe.transformer(
                hidden_states=z_5d.to(amp_dtype),
                timestep=t_1d.to(amp_dtype),
                encoder_hidden_states=pos_e,
                padding_mask=pad_m,
                return_dict=False,
            )[0].float()
            if cfg > 1.0 and neg_e is not None:
                v_u = anima_pipe.transformer(
                    hidden_states=z_5d.to(amp_dtype),
                    timestep=t_1d.to(amp_dtype),
                    encoder_hidden_states=neg_e,
                    padding_mask=pad_m,
                    return_dict=False,
                )[0].float()
                return v_u + cfg * (v_c - v_u)
            return v_c

    def _sample_shifted_t(bsz: int) -> torch.Tensor:
        u = torch.empty((bsz,), device=device, dtype=torch.float32).uniform_(args.dmd_tmin, args.dmd_tmax)
        if args.t_shift > 1.0:
            s = float(args.t_shift)
            return (s * u) / (1.0 + (s - 1.0) * u)
        return u

    last_val_t = time.time()
    last_save_t = time.time()
    t_log = time.time()
    print(f"[dmd2] Starting Stage 2 Cross-Space DMD2 loop at step={global_step}...", flush=True)

    while global_step < args.max_steps:
        # ------------------------------------------------------------------
        # Phase 1: Train Fake-Score LoRA Critic (`--critic_steps` steps)
        # ------------------------------------------------------------------
        model.eval()
        set_lora_enabled(anima_pipe.transformer, True)
        critic_losses: list[float] = []

        for _ in range(args.critic_steps):
            bw, bh, raw_p, hdm_p = _sample_prompt_batch()
            bsz = len(raw_p)
            pm = _get_pos(bw, bh).expand(bsz, -1, -1)
            log_ar = torch.full((bsz,), math.log(float(bw) / float(bh)), device=device, dtype=amp_dtype)
            pad_m = torch.zeros((1, 1, bh, bw), device=device, dtype=amp_dtype)

            with torch.no_grad():
                hdm_ctx = encode_hdm_text(text_encoder, tokenizer, hdm_p, device, amp_dtype)
                z_noise = torch.randn((bsz, 4, bh // 8, bw // 8), device=device, dtype=torch.float32)
                k_idx = rng.randrange(args.student_steps)
                z0_stu = student_4step_dmd2_rollout(
                    model, z_noise, hdm_ctx, pm, log_ar, t_steps, grad_step_idx=k_idx, amp_dtype=amp_dtype, tread_rate=0.0
                )
                z0_wan = bridge.forward_with_vae(z0_stu.to(amp_dtype), eq_vae, grad_ckpt=False).float()
                anima_pos, _ = anima_pipe.encode_prompt(
                    prompt=raw_p, do_classifier_free_guidance=False, device=device, dtype=amp_dtype
                )

            t_c = _sample_shifted_t(bsz)
            eps_c = torch.randn_like(z0_wan)
            zt_c = ((1.0 - t_c.view(bsz, 1, 1, 1)) * z0_wan + t_c.view(bsz, 1, 1, 1) * eps_c).unsqueeze(2)
            v_tgt = (eps_c - z0_wan).unsqueeze(2)

            c_optim.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                v_fake = anima_pipe.transformer(
                    hidden_states=zt_c.to(amp_dtype),
                    timestep=t_c.to(amp_dtype),
                    encoder_hidden_states=anima_pos,
                    padding_mask=pad_m,
                    return_dict=False,
                )[0].float()
            c_loss = F.mse_loss(v_fake, v_tgt)
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, args.grad_clip)
            c_optim.step()
            critic_losses.append(float(c_loss.detach().item()))

        # ------------------------------------------------------------------
        # Phase 2: Generator Update (Score-Centered Cross-Space DMD2)
        # ------------------------------------------------------------------
        model.train()
        g_optim.zero_grad(set_to_none=True)
        g_losses: list[float] = []
        g_grad_mags: list[float] = []

        for _ in range(args.grad_accum):
            bw, bh, raw_p, hdm_p = _sample_prompt_batch()
            bsz = len(raw_p)
            pm = _get_pos(bw, bh).expand(bsz, -1, -1)
            log_ar = torch.full((bsz,), math.log(float(bw) / float(bh)), device=device, dtype=amp_dtype)
            pad_m = torch.zeros((1, 1, bh, bw), device=device, dtype=amp_dtype)

            with torch.no_grad():
                hdm_ctx = encode_hdm_text(text_encoder, tokenizer, hdm_p, device, amp_dtype)
                anima_pos, anima_neg = anima_pipe.encode_prompt(
                    prompt=raw_p,
                    negative_prompt=[NEG_PROMPT_ANIMA_AESTHETIC] * bsz,
                    do_classifier_free_guidance=(args.teacher_cfg > 1.0),
                    device=device,
                    dtype=amp_dtype,
                )

            # Student 4-step CFG=1 rollout (grad on random step k)
            z_noise = torch.randn((bsz, 4, bh // 8, bw // 8), device=device, dtype=torch.float32)
            k_idx = rng.randrange(args.student_steps)
            z0_stu = student_4step_dmd2_rollout(
                model, z_noise, hdm_ctx, pm, log_ar, t_steps,
                grad_step_idx=k_idx, amp_dtype=amp_dtype, tread_rate=args.tread_rate,
            )

            # Differentiable cross-space bridge (grad-checkpointed EQ-SDXL decoder -> projector)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                z0_wan = bridge.forward_with_vae(z0_stu.to(amp_dtype), eq_vae, grad_ckpt=True).float()

            # Compute score-centered DMD2 gradient in Anima Wan 16ch space (no grad through teacher/critic)
            with torch.no_grad():
                t_g = _sample_shifted_t(bsz)
                eps_g = torch.randn_like(z0_wan)
                t_4d = t_g.view(bsz, 1, 1, 1)
                zt_wan = ((1.0 - t_4d) * z0_wan.detach() + t_4d * eps_g).unsqueeze(2)

                # Real teacher (LoRA OFF, CFG ON)
                set_lora_enabled(anima_pipe.transformer, False)
                v_real = _anima_vel(zt_wan, t_g, anima_pos, anima_neg, pad_m, cfg=args.teacher_cfg)[:, :, 0]
                x0_real = zt_wan[:, :, 0] - t_4d * v_real

                # Fake critic (LoRA ON, CFG OFF)
                set_lora_enabled(anima_pipe.transformer, True)
                v_fake = _anima_vel(zt_wan, t_g, anima_pos, None, pad_m, cfg=1.0)[:, :, 0]
                x0_fake = zt_wan[:, :, 0] - t_4d * v_fake

                # Exact DMD2 normalized score-centered gradient with safe floor (prevents low-t speckle blowup)
                norm_factor = (z0_wan.detach() - x0_real).abs().mean(dim=(1, 2, 3), keepdim=True).clamp(min=args.norm_floor)
                dmd_grad = ((x0_fake - x0_real) / norm_factor).clamp(-5.0, 5.0)
                target_z0 = (z0_wan.detach() - dmd_grad).detach()
                g_grad_mags.append(float(dmd_grad.abs().mean().item()))

            # Backprop DMD2 gradient through frozen Bridge -> HDM-340M
            g_loss = 0.5 * F.mse_loss(z0_wan, target_z0)
            (g_loss / float(args.grad_accum)).backward()
            g_losses.append(float(g_loss.detach().item()))

        g_gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        g_optim.step()
        g_optim.zero_grad(set_to_none=True)
        global_step += 1

        if global_step % args.log_every == 0 or global_step == 1:
            dt = (time.time() - t_log) / float(args.log_every if global_step > 1 else 1)
            t_log = time.time()
            m_g = float(np.mean(g_losses))
            m_c = float(np.mean(critic_losses))
            m_gm = float(np.mean(g_grad_mags))
            gn_v = float(g_gn.item()) if torch.is_tensor(g_gn) else float(g_gn)
            peak_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
            print(
                f"[step {global_step:06d}] g_loss={m_g:.4f} | c_loss={m_c:.4f} | "
                f"dmd_grad={m_gm:.3f} | g_gn={gn_v:.2f} | {dt:.2f}s/step | peak={peak_gb:.1f}GB",
                flush=True,
            )
            if wandb_run is not None:
                wandb_run.log(
                    {"train/g_loss": m_g, "train/c_loss": m_c, "train/dmd_grad": m_gm, "train/g_grad_norm": gn_v},
                    step=global_step,
                )

        now = time.time()
        if args.val_every_minutes > 0 and (now - last_val_t) >= args.val_every_minutes * 60.0:
            gp = run_validation(
                model, text_encoder, tokenizer, eq_vae, eq_mean, eq_std, out_dir, global_step,
                device, amp_dtype, val_prompts, t_steps=t_steps, resolution=args.target_res, seed=args.seed,
            )
            print(f"[val] Step {global_step} 4-step CFG=1 grid -> {gp}", flush=True)
            if wandb_run is not None:
                import wandb
                wandb_run.log({"val/grid_4step_cfg1": wandb.Image(str(gp))}, step=global_step)
            last_val_t = time.time()

        if args.save_every_minutes > 0 and (now - last_save_t) >= args.save_every_minutes * 60.0:
            _save_ckpt(f"step_{global_step:06d}")
            last_save_t = time.time()

    _save_ckpt(f"final_step_{global_step:06d}")
    prompt_index.close()
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
