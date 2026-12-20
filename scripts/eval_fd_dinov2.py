#!/usr/bin/env python3
"""
Head-to-head FD-DINOv2 (ViT-L/14) benchmark:
  - Our LatentMoE-HDM (3B total / 349M active, 256px FLUX.2 128ch)
  - Official KBlueLeaf/HDM-xut-340M-anime (340M dense, 512px -> bicubic 256px)

Evaluates both models on the exact same N real Danbooru2026 images & captions
across 2 GPUs via torchrun, computing:
  1. FD-DINOv2 (facebook/dinov2-large, 1024-dim CLS, FP64 exact PSD Fréchet Distance)
  2. Paired DINOv2 Cosine Similarity (generated vs ground-truth real image for same caption)
  3. Side-by-side 12-prompt VAL_PROMPTS visual grids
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

import torch
import torch.distributed as dist
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from hdm.pipeline import HDMXUTPipeline  # noqa: E402
from xut.modules.axial_rope import make_axial_pos  # noqa: E402
from xut.modules.latent_moe_hdm import LatentMoEConfig, LatentMoEHDM  # noqa: E402
from xut.train_helpers import (  # noqa: E402
    VAL_PROMPTS,
    MultiLayerTextEncoder,
    normalize_anima_caption,
    parse_te_layers,
    shifted_square_crop_latent,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def parse_args():
    p = argparse.ArgumentParser(description="Distributed FD-DINOv2 eval: LatentMoE-HDM vs HDM-xut-340M-anime.")
    p.add_argument("--cache_dir", type=str, default="/root/cache/danbooru_flux2_256_int8")
    p.add_argument("--moe_ckpt", type=str, default="/root/outputs/hdm_latent_moe_3b/hdm_moe_latest.safetensors")
    p.add_argument("--hdm_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime")
    p.add_argument("--hdm_ckpt_file", type=str, default="hdm-xut-340M-512px-note.safetensors")
    p.add_argument("--flux2_repo", type=str, default="black-forest-labs/FLUX.2-dev")
    p.add_argument("--te_repo", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--te_layers", type=str, default="10,19,28")
    p.add_argument("--dino_repo", type=str, default="facebook/dinov2-large")
    p.add_argument("--num_samples", type=int, default=5000)
    p.add_argument("--moe_batch_size", type=int, default=128)
    p.add_argument("--hdm_batch_size", type=int, default=64)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--moe_cfgs", type=str, default="4.0,3.0", help="Comma-separated CFG scales to evaluate for LatentMoE-HDM")
    p.add_argument("--hdm_cfg", type=float, default=3.0)
    p.add_argument("--hdm_res", type=int, default=512)
    p.add_argument("--val_shift", type=float, default=1.0)
    p.add_argument("--max_txt_len", type=int, default=128)
    p.add_argument("--real_cache_path", type=str, default="/root/outputs/fd_dinov2_real_5k.pt")
    p.add_argument("--out_dir", type=str, default="/root/outputs/fd_dinov2_eval")
    p.add_argument("--seed", type=int, default=12345)
    return p.parse_args()


def unpatchify_flux2_latents(z128: torch.Tensor) -> torch.Tensor:
    b, c, h, w = z128.shape
    return z128.view(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)


def frechet_distance(feats_a: torch.Tensor, feats_b: torch.Tensor) -> float:
    fa = feats_a.to(torch.float64)
    fb = feats_b.to(torch.float64)
    mu_a, mu_b = fa.mean(dim=0), fb.mean(dim=0)
    da, db = fa - mu_a, fb - mu_b
    cov_a = (da.T @ da) / float(fa.size(0) - 1)
    cov_b = (db.T @ db) / float(fb.size(0) - 1)
    diff = mu_a - mu_b
    evals_a, evecs_a = torch.linalg.eigh(0.5 * (cov_a + cov_a.T))
    sqrt_a = (evecs_a * evals_a.clamp_min(0.0).sqrt()) @ evecs_a.T
    mid = sqrt_a @ cov_b @ sqrt_a
    mid = 0.5 * (mid + mid.T)
    tr_covmean = torch.linalg.eigvalsh(mid).clamp_min(0.0).sqrt().sum()
    fd = diff.dot(diff) + torch.trace(cov_a) + torch.trace(cov_b) - 2.0 * tr_covmean
    return float(fd.item())


def paired_cosine(feats_real: torch.Tensor, feats_gen: torch.Tensor) -> float:
    a = F.normalize(feats_real.float(), dim=-1)
    b = F.normalize(feats_gen.float(), dim=-1)
    return float((a * b).sum(dim=-1).mean().item())


class DinoV2Extractor:
    def __init__(self, repo: str, device: torch.device, dtype: torch.dtype):
        self.device = device
        self.dtype = dtype
        self.model = AutoModel.from_pretrained(repo, dtype=dtype).to(device).eval()
        self.model.requires_grad_(False)
        self.mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract(self, imgs_01: torch.Tensor) -> torch.Tensor:
        """imgs_01: [B, 3, H, W] float in [0, 1] -> [B, 1024] float32 CLS features."""
        x = imgs_01.to(device=self.device, dtype=torch.float32)
        if x.shape[-2] != 256 or x.shape[-1] != 256:
            x = F.interpolate(x, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        x = ((x - self.mean) / self.std).to(self.dtype)
        out = self.model(pixel_values=x)
        return out.last_hidden_state[:, 0, :].float().cpu()


def sample_real_subset(cache_dir: str, num_samples: int, seed: int):
    shards = sorted(Path(cache_dir).rglob("shard_*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No shards in {cache_dir}")
    rng = random.Random(seed)
    # Sample evenly across 25 diverse shards (avoiding single-shard bias)
    picked_shards = rng.sample(shards, k=min(25, len(shards)))
    per_shard = math.ceil(num_samples / len(picked_shards))

    zs, caps = [], []
    for st_path in picked_shards:
        meta_path = st_path.with_suffix(".meta.json")
        if not meta_path.is_file():
            continue
        tensors = load_file(str(st_path), device="cpu")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        pairs = []
        for bk, c_list in meta.get("buckets", {}).items():
            tk = f"lat_{bk}"
            if tk in tensors:
                n_b = min(len(c_list), int(tensors[tk].size(0)))
                for i in range(n_b):
                    pairs.append((bk, i))
        rng.shuffle(pairs)
        for bk, idx in pairs[:per_shard]:
            z = tensors[f"lat_{bk}"][idx].float()
            sc_k = f"scale_{bk}"
            if sc_k in tensors:
                z = z * tensors[sc_k][idx].float()
            zc, _, _ = shifted_square_crop_latent(z, crop_lat_size=16, patch_size=1)
            cap = normalize_anima_caption(meta["buckets"][bk][idx], tag_shuffle=False, tag_dropout=0.0)
            zs.append(zc.to(torch.bfloat16))
            caps.append(cap)
            if len(zs) >= num_samples:
                break
        del tensors, meta
        if len(zs) >= num_samples:
            break
    return torch.stack(zs[:num_samples], dim=0), caps[:num_samples]


def save_grid(imgs_01: torch.Tensor, dst: Path, cols: int = 4):
    # imgs_01: [N, 3, H, W] in [0, 1]
    n = imgs_01.size(0)
    pils = []
    for i in range(n):
        arr = (imgs_01[i].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype("uint8")
        pils.append(Image.fromarray(arr))
    w, h = pils[0].size
    rows = math.ceil(n / cols)
    grid = Image.new("RGB", (cols * w, rows * h))
    for i, im in enumerate(pils):
        r, c = divmod(i, cols)
        grid.paste(im, (c * w, r * h))
    dst.parent.mkdir(parents=True, exist_ok=True)
    grid.save(dst)


def gather_features(local_feats: torch.Tensor, world_size: int, device: torch.device) -> torch.Tensor:
    if world_size == 1:
        return local_feats
    t_loc = local_feats.to(device)
    gathered = [torch.empty_like(t_loc) for _ in range(world_size)]
    dist.all_gather(gathered, t_loc)
    return torch.cat([g.cpu() for g in gathered], dim=0)


def main():
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_ddp = world_size > 1
    if is_ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}")
    amp_dtype = torch.bfloat16
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Make num_samples divisible by world_size
    n_total = (args.num_samples // world_size) * world_size
    n_local = n_total // world_size
    i0, i1 = rank * n_local, (rank + 1) * n_local

    # 1. Load or compute real Danbooru2026 DINOv2-Large features + captions
    dino = DinoV2Extractor(args.dino_repo, device=device, dtype=amp_dtype)
    real_cache = Path(args.real_cache_path)

    if real_cache.is_file():
        if rank == 0:
            print(f"[real] Loading cached real DINOv2 stats from {real_cache}", flush=True)
        blob = torch.load(str(real_cache), map_location="cpu", weights_only=False)
        real_feats = blob["feats"][:n_total]
        all_caps = blob["caps"][:n_total]
    else:
        t0 = time.time()
        if rank == 0:
            print(f"[real] Sampling {n_total} real Danbooru2026 latents & decoding with FLUX.2 VAE...", flush=True)
        z_all, all_caps = sample_real_subset(args.cache_dir, n_total, args.seed)
        z_loc = z_all[i0:i1]

        vae = AutoencoderKLFlux2.from_pretrained(args.flux2_repo, subfolder="vae", dtype=amp_dtype).to(device).eval()
        bn_mean = vae.bn.running_mean.to(device=device, dtype=torch.float32).view(1, 128, 1, 1)
        bn_std = torch.sqrt(vae.bn.running_var.to(device=device, dtype=torch.float32).view(1, 128, 1, 1) + float(vae.config.batch_norm_eps))

        loc_feats = []
        bs_dec = 64
        with torch.no_grad():
            for s in range(0, n_local, bs_dec):
                zb = z_loc[s : s + bs_dec].to(device=device, dtype=torch.float32)
                z32 = unpatchify_flux2_latents(zb * bn_std + bn_mean).to(amp_dtype)
                dec = (vae.decode(z32).sample.float() / 2.0 + 0.5).clamp(0.0, 1.0)
                loc_feats.append(dino.extract(dec))
        del vae, bn_mean, bn_std, z_all, z_loc
        torch.cuda.empty_cache()

        real_feats = gather_features(torch.cat(loc_feats, dim=0), world_size, device)
        if rank == 0:
            torch.save({"feats": real_feats, "caps": all_caps}, str(real_cache))
            print(f"[real] Cached {real_feats.shape} real DINOv2 features in {time.time() - t0:.1f}s", flush=True)

    my_caps = all_caps[i0:i1]
    if is_ddp:
        dist.barrier()

    moe_cfgs_list = [float(x.strip()) for x in args.moe_cfgs.split(",") if x.strip()]
    moe_results = []
    if moe_cfgs_list:
        t0 = time.time()
        moe_step = 0
        mp = Path(args.moe_ckpt).with_suffix(".json")
        if mp.is_file():
            moe_step = int(json.loads(mp.read_text(encoding="utf-8")).get("step", 0))

        tokenizer = AutoTokenizer.from_pretrained(args.te_repo)
        qwen = AutoModel.from_pretrained(args.te_repo, dtype=amp_dtype).to(device).eval()
        qwen.requires_grad_(False)
        te_layers = parse_te_layers(args.te_layers, int(qwen.config.num_hidden_layers))
        te = MultiLayerTextEncoder(qwen, te_layers).to(device).eval()
        ctx_dim = int(qwen.config.hidden_size) * len(te_layers)

        cfg = LatentMoEConfig(
            text_in_dim=ctx_dim, vae_channels=128, patch_size=1, top_k=8, tread_rate=0.0, use_logit_qb=True
        )
        moe_model = LatentMoEHDM(cfg).to(device).eval()
        sd = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in load_file(args.moe_ckpt, device="cpu").items()}
        moe_model.load_state_dict(sd, strict=True)
        moe_model.cast_experts_dtype(amp_dtype)
        del sd

        vae = AutoencoderKLFlux2.from_pretrained(args.flux2_repo, subfolder="vae", dtype=amp_dtype).to(device).eval()
        bn_mean = vae.bn.running_mean.to(device=device, dtype=torch.float32).view(1, 128, 1, 1)
        bn_std = torch.sqrt(vae.bn.running_var.to(device=device, dtype=torch.float32).view(1, 128, 1, 1) + float(vae.config.batch_norm_eps))

        pos_16 = make_axial_pos(16, 16, dtype=amp_dtype, device=device).unsqueeze(0)
        u_grid = torch.linspace(1.0, 0.0, args.steps + 1, device=device, dtype=torch.float32)
        s_val = float(args.val_shift)
        sigmas = (s_val * u_grid) / (1.0 + (s_val - 1.0) * u_grid) if s_val != 1.0 else u_grid

        @torch.no_grad()
        def sample_moe_batch(caps_b: list[str], cfg_scale: float, batch_seed: int) -> torch.Tensor:
            n = len(caps_b)
            toks = tokenizer(caps_b + [""] * n, padding=True, truncation=True, max_length=args.max_txt_len, return_tensors="pt")
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                ctx_both = te(toks["input_ids"].to(device), toks["attention_mask"].to(device)).to(amp_dtype)
            gen = torch.Generator(device=device).manual_seed(batch_seed)
            z = torch.randn((n, 128, 16, 16), device=device, dtype=torch.float32, generator=gen)
            pm = pos_16.expand(2 * n, -1, -1)
            lar = torch.zeros((2 * n, 1), device=device, dtype=torch.float32)
            for i in range(args.steps):
                t_val = float(sigmas[i].item())
                dt = float((sigmas[i] - sigmas[i + 1]).item())
                t_vec = torch.full((2 * n,), t_val, device=device, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    v_both = moe_model(z.to(amp_dtype).repeat(2, 1, 1, 1), t_vec, ctx=ctx_both, pos_map=pm, addon_info=lar).float()
                v_pos, v_neg = v_both.chunk(2, dim=0)
                z = z - dt * (v_neg + cfg_scale * (v_pos - v_neg))
            z32 = unpatchify_flux2_latents(z * bn_std + bn_mean).to(amp_dtype)
            outs = []
            for k in range(0, n, 32):
                outs.append((vae.decode(z32[k : k + 32]).sample.float() / 2.0 + 0.5).clamp(0.0, 1.0))
            return torch.cat(outs, dim=0)

        for cfg_s in moe_cfgs_list:
            t_c = time.time()
            loc_feats = []
            for s in range(0, n_local, args.moe_batch_size):
                imgs = sample_moe_batch(my_caps[s : s + args.moe_batch_size], cfg_s, args.seed + i0 + s)
                loc_feats.append(dino.extract(imgs))
            all_moe_feats = gather_features(torch.cat(loc_feats, dim=0), world_size, device)
            if rank == 0:
                fd = frechet_distance(real_feats, all_moe_feats)
                cos = paired_cosine(real_feats, all_moe_feats)
                moe_results.append((cfg_s, fd, cos, time.time() - t_c))
                print(f"[LatentMoE-HDM step={moe_step} | 256px | CFG={cfg_s:.1f} | {args.steps}st] FD-DINOv2 = {fd:7.2f} | PairedCos = {cos:.4f} ({time.time() - t_c:.1f}s)", flush=True)
                val_imgs = sample_moe_batch(VAL_PROMPTS, cfg_s, args.seed)
                save_grid(val_imgs, out_dir / f"grid_moe_step{moe_step}_cfg{cfg_s:.1f}.png")

        del moe_model, te, qwen, tokenizer, vae, bn_mean, bn_std
        gc.collect()
        torch.cuda.empty_cache()
        if is_ddp:
            dist.barrier()

    # 3. Evaluate Official KBlueLeaf/HDM-xut-340M-anime (512px ckpt -> bicubic 256px)
    t_h = time.time()
    pipe = HDMXUTPipeline.from_pretrained(args.hdm_repo, trust_remote_code=True).to(device).to(amp_dtype)
    pipe.set_progress_bar_config(disable=True)
    if args.hdm_ckpt_file:
        p512 = hf_hub_download(args.hdm_repo, args.hdm_ckpt_file)
        sd512 = load_file(p512, device="cpu")
        tf_keys = set(pipe.transformer.state_dict().keys())
        tf_sd = {k[5:]: v for k, v in sd512.items() if k.startswith("unet.") and k[5:] in tf_keys}
        pipe.transformer.load_state_dict(tf_sd, strict=False)
        if hasattr(pipe.transformer.model, "addon_info_embs_proj") and pipe.transformer.model.addon_info_embs_proj is not None:
            for p_a in pipe.transformer.model.addon_info_embs_proj.parameters():
                p_a.data.zero_()
        vae_keys = set(pipe.vae.state_dict().keys())
        vae_sd = {k[4:]: v for k, v in sd512.items() if k.startswith("vae.") and k[4:] in vae_keys}
        if len(vae_sd) == len(vae_keys):
            pipe.vae.load_state_dict(vae_sd, strict=True)
        if "vae_mean" in sd512 and "vae_std" in sd512:
            pipe.vae_mean = sd512["vae_mean"].view(1, 4, 1, 1)
            pipe.vae_std = sd512["vae_std"].view(1, 4, 1, 1)
        pipe = pipe.to(device).to(amp_dtype)
        del sd512, tf_sd, vae_sd
        if rank == 0:
            print(f"[hdm] Loaded official 512px weights + VAE from {args.hdm_ckpt_file}", flush=True)

    @torch.no_grad()
    def sample_hdm_batch(caps_b: list[str], cfg_scale: float, batch_seed: int) -> torch.Tensor:
        gen = torch.Generator(device="cpu").manual_seed(batch_seed)
        out = pipe(
            [c if c.strip() else " " for c in caps_b],
            ["worst quality, low quality"] * len(caps_b),
            width=args.hdm_res,
            height=args.hdm_res,
            cfg_scale=cfg_scale,
            num_inference_steps=args.steps,
            tread_gamma1=0.0,
            tread_gamma2=0.0,
            generator=gen,
            output_type="pt",
            return_dict=True,
        ).images
        if isinstance(out, list):
            out = torch.stack([torch.as_tensor(x) for x in out], dim=0)
        else:
            out = torch.as_tensor(out)
        # Ensure [B, 3, H, W] float in [0, 1] and resize 512 -> 256 bicubic
        if out.ndim == 4 and out.shape[-1] == 3:
            out = out.permute(0, 3, 1, 2)
        out = out.float()
        if out.max() > 1.5:
            out = out / 255.0
        elif out.min() < -0.1:
            out = (out / 2.0 + 0.5)
        out = out.clamp(0.0, 1.0)
        if out.shape[-2] != 256 or out.shape[-1] != 256:
            out = F.interpolate(out.to(device), size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        return out

    loc_hdm_feats = []
    for s in range(0, n_local, args.hdm_batch_size):
        imgs = sample_hdm_batch(my_caps[s : s + args.hdm_batch_size], args.hdm_cfg, args.seed + i0 + s)
        loc_hdm_feats.append(dino.extract(imgs))
    all_hdm_feats = gather_features(torch.cat(loc_hdm_feats, dim=0), world_size, device)

    if rank == 0:
        fd_hdm = frechet_distance(real_feats, all_hdm_feats)
        cos_hdm = paired_cosine(real_feats, all_hdm_feats)
        print(f"[HDM-xut-340M-anime | {args.hdm_res}px->256px | CFG={args.hdm_cfg:.1f} | {args.steps}st] FD-DINOv2 = {fd_hdm:7.2f} | PairedCos = {cos_hdm:.4f} ({time.time() - t_h:.1f}s)", flush=True)
        val_hdm = sample_hdm_batch(VAL_PROMPTS, args.hdm_cfg, args.seed)
        save_grid(val_hdm, out_dir / f"grid_hdm340m_{args.hdm_res}to256_cfg{args.hdm_cfg:.1f}.png")

        print("\n=== FINAL HEAD-TO-HEAD SUMMARY (N={}, DINOv2-Large ViT-L/14, 256px) ===".format(n_total), flush=True)
        for cfg_s, fd, cos, dt_s in moe_results:
            print(f"  LatentMoE-HDM (step {moe_step}, 256px, CFG={cfg_s:.1f}) : FD-DINOv2 = {fd:7.2f} | PairedCos = {cos:.4f}", flush=True)
        print(f"  HDM-xut-340M-anime ({args.hdm_res}->256px, CFG={args.hdm_cfg:.1f}) : FD-DINOv2 = {fd_hdm:7.2f} | PairedCos = {cos_hdm:.4f}", flush=True)

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
