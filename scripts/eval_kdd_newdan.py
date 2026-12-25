#!/usr/bin/env python3
"""
100% Unbiased Held-Out Raw-Pixel KDD & FDD Benchmark on `Shio-Koube/new-dan` (newly scraped Danbooru):
  - Real reference: Original raw RGB pixels from `Shio-Koube/new-dan` (center-cropped square -> 256px bicubic, ZERO VAE roundtrip)
  - Our LatentMoE-HDM (3B total / 349M active, 256px native, FLUX.2 VAE)
  - Official KBlueLeaf/HDM-xut-340M-anime (`hdm-xut-340M-512px-note.safetensors`, 512px -> 256px bicubic)

Computes on `facebook/dinov2-large` (ViT-L/14, 1024-dim CLS):
  1. KDD (Kernel DINOv2 Distance: unbiased polynomial degree-3 MMD^2 over 100x1000 subsets, mean +/- std)
  2. FDD (Fréchet DINOv2 Distance: exact FP64 PSD eigendecomposition)
  3. PairedCos (per-caption DINOv2 cosine similarity vs ground-truth held-out real image)
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import random
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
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
    MultiLayerTextEncoder,
    composite_rgb,
    format_danbooru_as_anima_prompt,
    parse_te_layers,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def parse_args():
    p = argparse.ArgumentParser(description="Held-out raw-pixel KDD & FDD eval on Shio-Koube/new-dan.")
    p.add_argument("--new_dan_repo", type=str, default="Shio-Koube/new-dan")
    p.add_argument("--shard_name", type=str, default="shard-00000.tar,shard-00001.tar")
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
    p.add_argument("--moe_cfg", type=float, default=4.0)
    p.add_argument("--hdm_cfg", type=float, default=3.0)
    p.add_argument("--hdm_res", type=int, default=512)
    p.add_argument("--moe_lat_size", type=int, default=16, help="16 for 256px, 32 for 512px")
    p.add_argument("--moe_top_k", type=int, default=8, help="Active routed experts at normal/low noise")
    p.add_argument("--moe_top_k_high", type=int, default=0, help="Optional heavy-noise active routed experts for t >= --dual_t_split (e.g. 16)")
    p.add_argument("--dual_t_split", type=float, default=0.8146, help="Timestep threshold t >= dual_t_split for --moe_top_k_high")
    p.add_argument("--vae_decode_chunk", type=int, default=16)
    p.add_argument("--val_shift", type=float, default=1.0)
    p.add_argument("--max_txt_len", type=int, default=128)
    p.add_argument("--real_cache_path", type=str, default="/root/outputs/newdan_real_dinov2_5k.pt")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--skip_hdm", action="store_true", help="Only evaluate LatentMoE-HDM (skip HDM-xut-340M-512px)")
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


def kernel_distance_kdd(
    feats_real: torch.Tensor,
    feats_gen: torch.Tensor,
    n_subsets: int = 100,
    subset_size: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Unbiased polynomial degree-3 MMD^2 (Stein et al. / dgm-eval KDD)."""
    fr = feats_real.to(torch.float64)
    fg = feats_gen.to(torch.float64)
    n, d = fr.shape
    m = min(subset_size, n)
    rng = torch.Generator().manual_seed(seed)
    vals = []
    for _ in range(n_subsets):
        ir = torch.randperm(n, generator=rng)[:m]
        ig = torch.randperm(n, generator=rng)[:m]
        x = fr[ir]
        y = fg[ig]
        k_xx = ((x @ x.T) / float(d) + 1.0).pow(3)
        k_yy = ((y @ y.T) / float(d) + 1.0).pow(3)
        k_xy = ((x @ y.T) / float(d) + 1.0).pow(3)
        sum_xx = (k_xx.sum() - k_xx.diagonal().sum()) / float(m * (m - 1))
        sum_yy = (k_yy.sum() - k_yy.diagonal().sum()) / float(m * (m - 1))
        sum_xy = k_xy.mean()
        vals.append(float((sum_xx + sum_yy - 2.0 * sum_xy).item()))
    t = torch.tensor(vals, dtype=torch.float64)
    return float(t.mean().item()), float(t.std().item())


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
        x = imgs_01.to(device=self.device, dtype=torch.float32)
        if x.shape[-2] != 256 or x.shape[-1] != 256:
            x = F.interpolate(x, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        x = ((x - self.mean) / self.std).to(self.dtype)
        return self.model(pixel_values=x).last_hidden_state[:, 0, :].float().cpu()


def center_crop_resize_256(img: Image.Image) -> torch.Tensor:
    im = composite_rgb(img)
    w, h = im.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    im = im.crop((left, top, left + side, top + side)).resize((256, 256), Image.Resampling.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)  # [3, 256, 256]


def load_newdan_samples(repo: str, shard_name: str, num_samples: int, seed: int):
    imgs, anima_caps, raw_caps = [], [], []
    rng = random.Random(seed)
    for sname in [s.strip() for s in shard_name.split(",") if s.strip()]:
        if len(imgs) >= num_samples:
            break
        tar_path = hf_hub_download(repo, sname, repo_type="model")
        grouped: dict[str, dict[str, bytes]] = {}
        with tarfile.open(tar_path, "r") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                stem, ext = os.path.splitext(m.name)
                ext = ext.lower()
                if ext in (".webp", ".jpg", ".jpeg", ".png", ".txt", ".json"):
                    d = grouped.setdefault(stem, {})
                    d[ext] = tf.extractfile(m).read()

        keys = sorted(k for k, v in grouped.items() if (".webp" in v or ".jpg" in v or ".png" in v) and (".txt" in v or ".json" in v))
        rng.shuffle(keys)

        for k in keys:
            if len(imgs) >= num_samples:
                break
            v = grouped[k]
            img_bytes = v.get(".webp") or v.get(".jpg") or v.get(".png")
            try:
                with Image.open(io.BytesIO(img_bytes)) as im:
                    im.load()
                    t_im = center_crop_resize_256(im)
            except Exception:
                continue

            raw_txt = v.get(".txt", b"").decode("utf-8", errors="replace").strip()
            raw_clean = ", ".join(t.strip().replace("_", " ") for t in raw_txt.split(",") if t.strip())

            # Format Anima prompt from structured Danbooru JSON if present, else clean raw_txt
            anima_p = raw_clean
            if ".json" in v and len(v[".json"]) > 30:
                try:
                    j = json.loads(v[".json"].decode("utf-8", errors="replace"))
                    cats = j.get("categories", {})
                    if cats:
                        anima_p = format_danbooru_as_anima_prompt(
                            char_s=" ".join(cats.get("character", [])),
                            copy_s=" ".join(cats.get("copyright", [])),
                            art_s=" ".join(cats.get("artist", [])),
                            gen_s=" ".join(cats.get("general", [])),
                            rating=j.get("rating_code", "g"),
                            score=15,
                            year=2025,
                        )
                except Exception:
                    pass

            if not anima_p or not raw_clean:
                continue
            imgs.append(t_im)
            anima_caps.append(anima_p)
            raw_caps.append(raw_clean)

    return torch.stack(imgs, dim=0), anima_caps, raw_caps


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
    n_total = (args.num_samples // world_size) * world_size
    n_local = n_total // world_size
    i0, i1 = rank * n_local, (rank + 1) * n_local

    dino = DinoV2Extractor(args.dino_repo, device=device, dtype=amp_dtype)
    real_cache = Path(args.real_cache_path)

    if real_cache.is_file():
        if rank == 0:
            print(f"[real] Loading cached Shio-Koube/new-dan raw-pixel DINOv2 features from {real_cache}", flush=True)
        blob = torch.load(str(real_cache), map_location="cpu", weights_only=False)
        real_feats = blob["feats"][:n_total]
        anima_caps = blob["anima_caps"][:n_total]
        raw_caps = blob["raw_caps"][:n_total]
    else:
        t0 = time.time()
        if rank == 0:
            print(f"[real] Extracting {n_total} held-out RAW RGB images from {args.new_dan_repo}/{args.shard_name}...", flush=True)
        imgs_all, anima_caps, raw_caps = load_newdan_samples(args.new_dan_repo, args.shard_name, n_total, args.seed)
        imgs_loc = imgs_all[i0:i1]
        loc_feats = []
        for s in range(0, n_local, 128):
            loc_feats.append(dino.extract(imgs_loc[s : s + 128]))
        del imgs_all, imgs_loc
        real_feats = gather_features(torch.cat(loc_feats, dim=0), world_size, device)
        if rank == 0:
            torch.save({"feats": real_feats, "anima_caps": anima_caps, "raw_caps": raw_caps}, str(real_cache))
            print(f"[real] Cached {real_feats.shape} raw-pixel DINOv2 features in {time.time() - t0:.1f}s", flush=True)

    my_anima_caps = anima_caps[i0:i1]
    my_raw_caps = raw_caps[i0:i1]
    if is_ddp:
        dist.barrier()

    # 1. Our LatentMoE-HDM (256px native)
    moe_step = 0
    mp = Path(args.moe_ckpt).with_suffix(".json")
    if mp.is_file():
        moe_step = int(json.loads(mp.read_text(encoding="utf-8")).get("step", 0))

    t_m = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.te_repo)
    qwen = AutoModel.from_pretrained(args.te_repo, dtype=amp_dtype).to(device).eval()
    qwen.requires_grad_(False)
    te_layers = parse_te_layers(args.te_layers, int(qwen.config.num_hidden_layers))
    te = MultiLayerTextEncoder(qwen, te_layers).to(device).eval()
    ctx_dim = int(qwen.config.hidden_size) * len(te_layers)

    sd = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in load_file(args.moe_ckpt, device="cpu").items()}
    use_res_cnn = any(k.startswith("res_cnn.") for k in sd)
    res_cnn_dim = int(sd["res_cnn.conv_in.weight"].shape[0]) if use_res_cnn else 256
    cfg = LatentMoEConfig(
        text_in_dim=ctx_dim, vae_channels=128, patch_size=1, top_k=8, tread_rate=0.0, use_logit_qb=True,
        use_res_cnn=use_res_cnn, res_cnn_dim=res_cnn_dim,
    )
    moe_model = LatentMoEHDM(cfg).to(device).eval()
    moe_model.load_state_dict(sd, strict=True)
    moe_model.cast_experts_dtype(amp_dtype)
    del sd

    vae = AutoencoderKLFlux2.from_pretrained(args.flux2_repo, subfolder="vae", dtype=amp_dtype).to(device).eval()
    bn_mean = vae.bn.running_mean.to(device=device, dtype=torch.float32).view(1, 128, 1, 1)
    bn_std = torch.sqrt(vae.bn.running_var.to(device=device, dtype=torch.float32).view(1, 128, 1, 1) + float(vae.config.batch_norm_eps))

    lat_s = int(args.moe_lat_size)
    moe_px = lat_s * 16
    pos_lat = make_axial_pos(lat_s, lat_s, dtype=amp_dtype, device=device).unsqueeze(0)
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
        z = torch.randn((n, 128, lat_s, lat_s), device=device, dtype=torch.float32, generator=gen)
        pm = pos_lat.expand(2 * n, -1, -1)
        lar = torch.zeros((2 * n, 1), device=device, dtype=torch.float32)
        for i in range(args.steps):
            t_val = float(sigmas[i].item())
            dt = float((sigmas[i] - sigmas[i + 1]).item())
            step_k = int(args.moe_top_k_high) if (args.moe_top_k_high > 0 and t_val >= args.dual_t_split) else int(args.moe_top_k)
            t_vec = torch.full((2 * n,), t_val, device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                v_both = moe_model(z.to(amp_dtype).repeat(2, 1, 1, 1), t_vec, ctx=ctx_both, pos_map=pm, addon_info=lar, top_k=step_k).float()
            v_pos, v_neg = v_both.chunk(2, dim=0)
            z = z - dt * (v_neg + cfg_scale * (v_pos - v_neg))
        z_unp = unpatchify_flux2_latents(z * bn_std + bn_mean).to(amp_dtype)
        outs = []
        dec_bs = max(1, int(args.vae_decode_chunk))
        for k in range(0, n, dec_bs):
            img_b = (vae.decode(z_unp[k : k + dec_bs]).sample.float() / 2.0 + 0.5).clamp(0.0, 1.0)
            if img_b.shape[-2] != 256 or img_b.shape[-1] != 256:
                img_b = F.interpolate(img_b, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
            outs.append(img_b.cpu())
        return torch.cat(outs, dim=0)

    loc_moe_feats = []
    for s in range(0, n_local, args.moe_batch_size):
        imgs = sample_moe_batch(my_anima_caps[s : s + args.moe_batch_size], args.moe_cfg, args.seed + i0 + s)
        loc_moe_feats.append(dino.extract(imgs))
    all_moe_feats = gather_features(torch.cat(loc_moe_feats, dim=0), world_size, device)

    if rank == 0:
        fdd_moe = frechet_distance(real_feats, all_moe_feats)
        kdd_moe, kdd_moe_std = kernel_distance_kdd(real_feats, all_moe_feats)
        cos_moe = paired_cosine(real_feats, all_moe_feats)
        print(f"[LatentMoE-HDM step={moe_step} | {moe_px}px | shift={args.val_shift:.1f} | CFG={args.moe_cfg:.1f}] KDD = {kdd_moe:.4f} +/- {kdd_moe_std:.4f} | FDD = {fdd_moe:7.2f} | PairedCos = {cos_moe:.4f} ({time.time() - t_m:.1f}s)", flush=True)

    del moe_model, te, qwen, tokenizer, vae, bn_mean, bn_std
    gc.collect()
    torch.cuda.empty_cache()
    if is_ddp:
        dist.barrier()

    if args.skip_hdm:
        if is_ddp:
            dist.destroy_process_group()
        return

    # 2. Official KBlueLeaf/HDM-xut-340M-anime (512px ckpt -> bicubic 256px)
    t_h = time.time()
    pipe = HDMXUTPipeline.from_pretrained(args.hdm_repo, trust_remote_code=True).to(device).to(amp_dtype)
    pipe.set_progress_bar_config(disable=True)
    p512 = hf_hub_download(args.hdm_repo, args.hdm_ckpt_file)
    sd512 = load_file(p512, device="cpu")
    tf_keys = set(pipe.transformer.state_dict().keys())
    pipe.transformer.load_state_dict({k[5:]: v for k, v in sd512.items() if k.startswith("unet.") and k[5:] in tf_keys}, strict=False)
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
    del sd512, vae_sd

    loc_hdm_feats = []
    with torch.no_grad():
        for s in range(0, n_local, args.hdm_batch_size):
            caps_b = my_raw_caps[s : s + args.hdm_batch_size]
            gen = torch.Generator(device="cpu").manual_seed(args.seed + i0 + s)
            out = pipe(
                [c if c.strip() else " " for c in caps_b],
                ["worst quality, low quality"] * len(caps_b),
                width=args.hdm_res,
                height=args.hdm_res,
                cfg_scale=args.hdm_cfg,
                num_inference_steps=args.steps,
                tread_gamma1=0.0,
                tread_gamma2=0.0,
                generator=gen,
                output_type="pt",
                return_dict=True,
            ).images
            out = torch.as_tensor(out)
            if out.ndim == 4 and out.shape[-1] == 3:
                out = out.permute(0, 3, 1, 2)
            out = out.float().clamp(0.0, 1.0)
            if out.shape[-2] != 256 or out.shape[-1] != 256:
                out = F.interpolate(out.to(device), size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
            loc_hdm_feats.append(dino.extract(out))
    all_hdm_feats = gather_features(torch.cat(loc_hdm_feats, dim=0), world_size, device)

    if rank == 0:
        fdd_hdm = frechet_distance(real_feats, all_hdm_feats)
        kdd_hdm, kdd_hdm_std = kernel_distance_kdd(real_feats, all_hdm_feats)
        cos_hdm = paired_cosine(real_feats, all_hdm_feats)
        print(f"[HDM-xut-340M-512px | 512->256px | CFG={args.hdm_cfg:.1f}] KDD = {kdd_hdm:.4f} +/- {kdd_hdm_std:.4f} | FDD = {fdd_hdm:7.2f} | PairedCos = {cos_hdm:.4f} ({time.time() - t_h:.1f}s)", flush=True)
        print(f"\n=== HELD-OUT RAW-PIXEL SUMMARY (Shio-Koube/new-dan, N={n_total}, DINOv2-Large, 256px) ===", flush=True)
        print(f"  LatentMoE-HDM (step {moe_step}, 256px, CFG={args.moe_cfg:.1f}) : KDD = {kdd_moe:.4f} (+/-{kdd_moe_std:.4f}) | FDD = {fdd_moe:7.2f} | PairedCos = {cos_moe:.4f}", flush=True)
        print(f"  HDM-xut-340M-512px (512->256px, CFG={args.hdm_cfg:.1f}) : KDD = {kdd_hdm:.4f} (+/-{kdd_hdm_std:.4f}) | FDD = {fdd_hdm:7.2f} | PairedCos = {cos_hdm:.4f}", flush=True)

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
