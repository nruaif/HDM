#!/usr/bin/env python3
"""
50,000-Image Paired Real/Fake DINOv2-Giant Linear Classifier + Haruka-Tagger-Large Reward Experiment.

Pipeline (2x GPU DDP):
  1. Stream 50,000 real images + exact Anima captions from `nyanko-devs/danbooru2026` (25,000/GPU)
     and extract:
       - `facebook/dinov2-giant` (ViT-g/14, 1536-d CLS)
       - `KaraKaraWitch/haruka-tagger-large` (EVA02-Large-448, 18-query Slot-Sigmoid MHAttnPool, 1152-d L2-norm)
  2. Generate 50,000 512x512 fake images from LatentMoE-HDM (`FastLatentMoEInference` exact BF16)
     using those exact 50,000 paired prompts, and extract DINOv2-Giant + Haruka-Tagger-Large embeddings on the fly.
     Saves 500 held-out val fake thumbnails (256x256 JPEG) for visual top-25 vs bottom-25 reward inspection.
  3. Train a regularized linear real/fake classifier (`1536 -> 1`) on 45,000 train pairs (90,000 images),
     evaluate on 5,000 strictly prompt-disjoint val pairs (10,000 images), and analyze the combined
     (DINOv2 realness logit + Haruka-Tagger-Large cosine similarity) reward signal.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import random
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw
from safetensors.torch import load_file, save_file
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from xut.modules.axial_rope import make_axial_pos  # noqa: E402
from xut.modules.latent_moe_hdm import LatentMoEConfig, LatentMoEHDM  # noqa: E402
from xut.modules.triton_infer_megakernel import FastLatentMoEInference  # noqa: E402
from xut.train_helpers import (  # noqa: E402
    CompactDanbooruIndex,
    MultiLayerTextEncoder,
    cleanup_cached_tar,
    composite_rgb,
    download_tar_xet,
    list_danbooru_shards,
    parse_te_layers,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def parse_args():
    p = argparse.ArgumentParser(description="50k Real/Fake DINOv2-Giant Linear Probe + Haruka-Tagger-Large Reward Exp")
    p.add_argument("--ckpt", type=str, default="/root/outputs/hdm_latent_moe_3b_512/hdm_moe_step_0232950.safetensors")
    p.add_argument("--out_dir", type=str, default="/root/outputs/exp_reward_50k")
    p.add_argument("--danbooru_repo", type=str, default="nyanko-devs/danbooru2026")
    p.add_argument("--danbooru_index_dir", type=str, default="/root/cache/danbooru2026_anima_index")
    p.add_argument("--flux2_repo", type=str, default="black-forest-labs/FLUX.2-dev")
    p.add_argument("--te_repo", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--te_layers", type=str, default="10,19,28")
    p.add_argument("--dino_repo", type=str, default="facebook/dinov2-giant")
    p.add_argument("--haruka_repo", type=str, default="KaraKaraWitch/haruka-tagger-large")
    p.add_argument("--num_samples", type=int, default=50000)
    p.add_argument("--val_samples", type=int, default=5000)
    p.add_argument("--gen_batch_size", type=int, default=128)
    p.add_argument("--vae_decode_chunk", type=int, default=32)
    p.add_argument("--extract_batch_size", type=int, default=128)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--cfg", type=float, default=4.0)
    p.add_argument("--shift", type=float, default=3.0)
    p.add_argument("--max_txt_len", type=int, default=256)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


def unpatchify_flux2_latents(z128: torch.Tensor) -> torch.Tensor:
    b, c, h, w = z128.shape
    return z128.view(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)


# ---------------------------------------------------------------------------
# Exact Haruka-Tagger-Large Embedding Extractor (EVA02-Large-448 + 18-Query Slot-Sigmoid Tree)
# ---------------------------------------------------------------------------
class _HarukaMHAttnPool(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16, num_queries: int = 18, leaf_dim: int = 64, pool_mode: str = "slot_sigmoid"):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_queries = num_queries
        self.leaf_dim = leaf_dim
        self.pool_mode = pool_mode
        self.num_coarse = min(6, num_queries)
        self.branches = num_queries // self.num_coarse
        self.out_dim = num_queries * leaf_dim
        self.norm = nn.LayerNorm(dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.q_coarse = nn.Parameter(torch.zeros(1, self.num_coarse, dim))
        self.trunk_norm = nn.LayerNorm(dim)
        self.q_child = nn.Parameter(torch.zeros(1, self.num_coarse, self.branches, dim))
        self.child_q_norm = nn.LayerNorm(dim)
        self.leaf_norm = nn.LayerNorm(dim)
        if pool_mode == "slot_sigmoid":
            self.q_coarse_bias = nn.Parameter(torch.full((1, 1, self.num_coarse, 1), -2.0))
            self.q_child_bias = nn.Parameter(torch.full((1, 1, num_queries, 1), -2.0))
        self.leaf_proj_weight = nn.Parameter(torch.empty(num_queries, dim, leaf_dim))
        self.leaf_proj_bias = nn.Parameter(torch.zeros(num_queries, leaf_dim))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        b, n, d = feats.shape
        norm_x = self.norm(feats)
        k, v = self.kv(norm_x).chunk(2, dim=-1)
        k = k.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        scale = self.head_dim ** -0.5

        q_c = self.q_coarse.expand(b, self.num_coarse, d).view(b, self.num_coarse, self.num_heads, self.head_dim).transpose(1, 2)
        logits_c = (q_c @ k.transpose(-2, -1)) * scale
        if self.pool_mode == "slot_sigmoid":
            attn_c = torch.softmax(logits_c, dim=-2) * torch.sigmoid(logits_c + self.q_coarse_bias)
        else:
            attn_c = torch.softmax(logits_c, dim=-1)
        z_c = self.trunk_norm((attn_c @ v).transpose(1, 2).contiguous().view(b, self.num_coarse, d))

        q_leaf = self.child_q_norm((z_c.unsqueeze(2) + self.q_child).view(b, self.num_queries, d))
        q_l = q_leaf.view(b, self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)
        logits_l = (q_l @ k.transpose(-2, -1)) * scale
        if self.pool_mode == "slot_sigmoid":
            attn_l = torch.softmax(logits_l, dim=-2) * torch.sigmoid(logits_l + self.q_child_bias)
        else:
            attn_l = torch.softmax(logits_l, dim=-1)
        z_child = (attn_l @ v).transpose(1, 2).contiguous().view(b, self.num_coarse, self.branches, d)

        z_tree = self.leaf_norm((z_c.unsqueeze(2) + z_child).view(b, self.num_queries, d))
        if self.pool_mode == "slot_sigmoid":
            mass_q = attn_l.sum(dim=-1).mean(dim=1).unsqueeze(-1)
            z_tree = z_tree * (mass_q / (mass_q + 4.0))
        leaf_vecs = torch.einsum("bqd,qdf->bqf", z_tree, self.leaf_proj_weight) + self.leaf_proj_bias
        return leaf_vecs.reshape(b, self.out_dim)


class HarukaEmbeddingExtractor(nn.Module):
    def __init__(self, repo_id: str, device: torch.device, dtype: torch.dtype):
        super().__init__()
        meta_path = hf_hub_download(repo_id, "haruka-tagger_metadata.json")
        wt_path = hf_hub_download(repo_id, "haruka-tagger.safetensors")
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        self.img_size = int(meta["img_size"])
        self.backbone = timm.create_model(meta["backbone"], pretrained=False, num_classes=0, global_pool="")
        dim = self.backbone.num_features
        num_heads = next(h for h in (16, 12, 8, 4, 2, 1) if dim % h == 0)
        self.head_pool = _HarukaMHAttnPool(
            dim=dim, num_heads=num_heads, num_queries=int(meta["num_queries"]), pool_mode=meta["pool_mode"]
        )
        sd = load_file(wt_path, device="cpu")
        # Load backbone + head_pool weights (skip 98.8k tag classifier head to save VRAM & compute)
        sub_sd = {k: v for k, v in sd.items() if k.startswith("backbone.") or k.startswith("head_pool.")}
        missing, unexpected = self.load_state_dict(sub_sd, strict=True)
        assert not missing and not unexpected, f"Haruka load mismatch: {missing=} {unexpected=}"
        self.to(device=device, dtype=dtype).eval()
        self.requires_grad_(False)
        self.device = device
        self.dtype = dtype
        self.mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract(self, imgs_01: torch.Tensor) -> torch.Tensor:
        x = imgs_01.to(device=self.device, dtype=torch.float32)
        if x.shape[-2] != self.img_size or x.shape[-1] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        x = ((x - self.mean) / self.std).to(self.dtype)
        with torch.amp.autocast("cuda", dtype=self.dtype):
            feats = self.backbone.forward_features(x)
            if feats.ndim == 4:
                feats = feats.flatten(2).transpose(1, 2) if feats.shape[1] == self.backbone.num_features else feats.flatten(1, 2)
            emb = self.head_pool(feats)
        return F.normalize(emb.float(), dim=-1).to(torch.float16).cpu()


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
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        x = ((x - self.mean) / self.std).to(self.dtype)
        with torch.amp.autocast("cuda", dtype=self.dtype):
            cls_emb = self.model(pixel_values=x).last_hidden_state[:, 0, :]
        return cls_emb.to(torch.float16).cpu()


def center_crop_512_tensor(img: Image.Image) -> torch.Tensor:
    im = composite_rgb(img)
    w, h = im.size
    side = min(w, h)
    im = im.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2)).resize((512, 512), Image.Resampling.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def gather_tensors(local_t: torch.Tensor, world_size: int, device: torch.device) -> torch.Tensor:
    if world_size == 1:
        return local_t
    t_loc = local_t.to(device)
    out = [torch.empty_like(t_loc) for _ in range(world_size)]
    dist.all_gather(out, t_loc)
    return torch.cat([o.cpu() for o in out], dim=0)


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score)
    y_sorted = y_true[order]
    n_pos = int((y_sorted == 1).sum())
    n_neg = int((y_sorted == 0).sum())
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float((ranks[y_sorted == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def train_linear_probe(
    x_real: torch.Tensor,
    x_fake: torch.Tensor,
    n_val: int,
    device: torch.device,
    out_dir: Path,
):
    """Train L2-regularized linear real/fake classifier on DINOv2-Giant CLS (real=1, fake=0)."""
    n_tot = x_real.size(0)
    n_tr = n_tot - n_val

    xr_tr, xf_tr = x_real[:n_tr].float(), x_fake[:n_tr].float()
    xr_va, xf_va = x_real[n_tr:].float(), x_fake[n_tr:].float()

    x_tr = torch.cat([xr_tr, xf_tr], dim=0).to(device)
    y_tr = torch.cat([torch.ones(n_tr), torch.zeros(n_tr)], dim=0).to(device)
    x_va = torch.cat([xr_va, xf_va], dim=0).to(device)
    y_va = torch.cat([torch.ones(n_val), torch.zeros(n_val)], dim=0).to(device)

    mean = x_tr.mean(dim=0, keepdim=True)
    std = x_tr.std(dim=0, keepdim=True).clamp_min(1e-6)
    x_tr_n = (x_tr - mean) / std
    x_va_n = (x_va - mean) / std

    best = None
    for wd in (1e-4, 1e-3, 1e-2, 5e-2, 1e-1, 3e-1):
        head = nn.Linear(x_tr.size(1), 1).to(device)
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        opt = torch.optim.LBFGS(head.parameters(), lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logits = head(x_tr_n).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, y_tr) + 0.5 * wd * head.weight.square().sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            va_logits = head(x_va_n).squeeze(-1)
            va_bce = float(F.binary_cross_entropy_with_logits(va_logits, y_va).item())
            va_acc = float(((va_logits > 0).float() == y_va).float().mean().item())
            va_auc = compute_roc_auc(y_va.cpu().numpy(), va_logits.cpu().numpy())
            tr_acc = float(((head(x_tr_n).squeeze(-1) > 0).float() == y_tr).float().mean().item())
        print(f"  [linear wd={wd:6.4f}] train_acc={tr_acc*100:5.2f}% | val_acc={va_acc*100:5.2f}% | val_AUC={va_auc:.4f} | val_BCE={va_bce:.4f}", flush=True)
        if best is None or va_auc > best["auc"]:
            best = {
                "wd": wd,
                "acc": va_acc,
                "auc": va_auc,
                "bce": va_bce,
                "tr_acc": tr_acc,
                "weight": head.weight.detach().cpu(),
                "bias": head.bias.detach().cpu(),
                "va_logits_real": va_logits[:n_val].cpu(),
                "va_logits_fake": va_logits[n_val:].cpu(),
            }

    save_file(
        {
            "weight": best["weight"],
            "bias": best["bias"],
            "feat_mean": mean.squeeze(0).cpu(),
            "feat_std": std.squeeze(0).cpu(),
        },
        str(out_dir / "dinov2_giant_realfake_linear.safetensors"),
    )
    return best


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
        (out_dir / "val_fakes").mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    n_total = (args.num_samples // world_size) * world_size
    n_local = n_total // world_size
    n_val = args.val_samples

    # Pre-download shared HF weights on rank 0 first to avoid download races
    if rank == 0:
        hf_hub_download(args.haruka_repo, "haruka-tagger_metadata.json")
        hf_hub_download(args.haruka_repo, "haruka-tagger.safetensors")
        AutoModel.from_pretrained(args.dino_repo, dtype=amp_dtype)
    if is_ddp:
        dist.barrier()

    dino = DinoV2Extractor(args.dino_repo, device=device, dtype=amp_dtype)
    haruka = HarukaEmbeddingExtractor(args.haruka_repo, device=device, dtype=amp_dtype)

    real_cache = out_dir / "real_embeds.pt"
    if real_cache.is_file():
        if rank == 0:
            print(f"[stage1] Loading cached real embeddings from {real_cache}", flush=True)
        blob = torch.load(str(real_cache), map_location="cpu", weights_only=False)
        dino_real_all = blob["dino_real"][:n_total]
        haruka_real_all = blob["haruka_real"][:n_total]
        prompts_all = blob["prompts"][:n_total]
        my_prompts = prompts_all[rank * n_local : (rank + 1) * n_local]
    else:
        t0 = time.time()
        idx = CompactDanbooruIndex(Path(args.danbooru_index_dir))
        all_shards = list_danbooru_shards(args.danbooru_repo)
        rng = random.Random(args.seed)
        rng.shuffle(all_shards)
        # Partition shards cleanly across ranks (disjoint shards!)
        my_shards = all_shards[rank::world_size]

        loc_dino, loc_haruka, my_prompts = [], [], []
        buf_imgs = []
        collected = 0

        def flush_buf():
            if not buf_imgs:
                return
            batch = torch.stack(buf_imgs, dim=0)
            loc_dino.append(dino.extract(batch))
            loc_haruka.append(haruka.extract(batch))
            buf_imgs.clear()

        for s_idx, rel_shard in enumerate(my_shards):
            if collected >= n_local:
                break
            tar_path = download_tar_xet(args.danbooru_repo, rel_shard, None)
            try:
                with tarfile.open(tar_path, "r") as tf:
                    members = [m for m in tf.getmembers() if m.isfile()]
                    rng.shuffle(members)
                    for m in members:
                        if collected >= n_local:
                            break
                        base = os.path.splitext(os.path.basename(m.name))[0]
                        if not base.isdigit():
                            continue
                        cap = idx.get(int(base))
                        if not cap:
                            continue
                        try:
                            raw = tf.extractfile(m).read()
                            with Image.open(io.BytesIO(raw)) as im:
                                im.load()
                                t_im = center_crop_512_tensor(im)
                        except Exception:
                            continue
                        buf_imgs.append(t_im)
                        my_prompts.append(cap)
                        collected += 1
                        if len(buf_imgs) >= args.extract_batch_size:
                            flush_buf()
            finally:
                cleanup_cached_tar(tar_path)
            if rank == 0 and ((s_idx + 1) % 2 == 0 or collected >= n_local):
                print(f"[stage1 real] rank0 {collected}/{n_local} images ({time.time() - t0:.1f}s)", flush=True)
        flush_buf()

        dino_real_loc = torch.cat(loc_dino, dim=0)[:n_local]
        haruka_real_loc = torch.cat(loc_haruka, dim=0)[:n_local]
        dino_real_all = gather_tensors(dino_real_loc, world_size, device)
        haruka_real_all = gather_tensors(haruka_real_loc, world_size, device)
        gathered_prompts = [None for _ in range(world_size)]
        if is_ddp:
            dist.all_gather_object(gathered_prompts, my_prompts[:n_local])
            prompts_all = [p for sub in gathered_prompts for p in sub]
        else:
            prompts_all = my_prompts[:n_local]

        if rank == 0:
            torch.save(
                {"dino_real": dino_real_all, "haruka_real": haruka_real_all, "prompts": prompts_all},
                str(real_cache),
            )
            print(f"[stage1] Saved {real_cache} ({dino_real_all.shape}, {haruka_real_all.shape}) in {time.time() - t0:.1f}s", flush=True)
        if is_ddp:
            dist.barrier()

    # Stage 2: Generate 50,000 paired 512x512 fake images + extract DINOv2-Giant & Haruka embeddings
    fake_cache = out_dir / "fake_embeds.pt"
    if fake_cache.is_file():
        if rank == 0:
            print(f"[stage2] Loading cached fake embeddings from {fake_cache}", flush=True)
        fblob = torch.load(str(fake_cache), map_location="cpu", weights_only=False)
        dino_fake_all = fblob["dino_fake"][:n_total]
        haruka_fake_all = fblob["haruka_fake"][:n_total]
    else:
        t1 = time.time()
        tokenizer = AutoTokenizer.from_pretrained(args.te_repo)
        qwen = AutoModel.from_pretrained(args.te_repo, dtype=amp_dtype).to(device).eval()
        qwen.requires_grad_(False)
        te_layers = parse_te_layers(args.te_layers, int(qwen.config.num_hidden_layers))
        te = MultiLayerTextEncoder(qwen, te_layers).to(device).eval()
        ctx_dim = int(qwen.config.hidden_size) * len(te_layers)

        sd = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in load_file(args.ckpt, device="cpu").items()}
        use_res_cnn = any(k.startswith("res_cnn.") for k in sd)
        res_cnn_dim = int(sd["res_cnn.conv_in.weight"].shape[0]) if use_res_cnn else 256
        cfg = LatentMoEConfig(
            text_in_dim=ctx_dim, vae_channels=128, patch_size=1, top_k=8, tread_rate=0.0, use_logit_qb=True,
            use_res_cnn=use_res_cnn, res_cnn_dim=res_cnn_dim,
        )
        moe_model = LatentMoEHDM(cfg).to(device).eval()
        moe_model.load_state_dict(sd, strict=True)
        moe_model.cast_experts_dtype(amp_dtype)
        moe_model.compile_blocks(mode="default", dynamic=True)
        del sd
        runner = moe_model

        vae = AutoencoderKLFlux2.from_pretrained(args.flux2_repo, subfolder="vae", dtype=amp_dtype).to(device).eval()
        bn_mean = vae.bn.running_mean.to(device=device, dtype=torch.float32).view(1, 128, 1, 1)
        bn_std = torch.sqrt(vae.bn.running_var.to(device=device, dtype=torch.float32).view(1, 128, 1, 1) + float(vae.config.batch_norm_eps))

        pos_32 = make_axial_pos(32, 32, dtype=amp_dtype, device=device).unsqueeze(0)
        u_grid = torch.linspace(1.0, 0.0, args.steps + 1, device=device, dtype=torch.float32)
        s_val = float(args.shift)
        sigmas = (s_val * u_grid) / (1.0 + (s_val - 1.0) * u_grid) if s_val != 1.0 else u_grid

        val_start_global = n_total - n_val
        rank_global_start = rank * n_local
        loc_dino_f, loc_haruka_f = [], []
        bs = args.gen_batch_size
        n_batches = math.ceil(n_local / bs)

        for b_idx in range(n_batches):
            s = b_idx * bs
            e = min(n_local, s + bs)
            caps_b = my_prompts[s:e]
            n = len(caps_b)

            toks = tokenizer(caps_b + [""] * n, padding=True, truncation=True, max_length=args.max_txt_len, return_tensors="pt")
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                ctx_both = te(toks["input_ids"].to(device), toks["attention_mask"].to(device)).to(amp_dtype)
            ctx_both[n:].zero_()

            gen = torch.Generator(device=device).manual_seed(args.seed + rank_global_start + s)
            z = torch.randn((n, 128, 32, 32), device=device, dtype=torch.float32, generator=gen)
            pm = pos_32.expand(2 * n, -1, -1)
            lar = torch.zeros((2 * n, 1), device=device, dtype=torch.float32)

            with torch.no_grad():
                for i in range(args.steps):
                    t_val = float(sigmas[i].item())
                    dt = float((sigmas[i] - sigmas[i + 1]).item())
                    t_vec = torch.full((2 * n,), t_val, device=device, dtype=torch.float32)
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        v_both = runner(z.to(amp_dtype).repeat(2, 1, 1, 1), t_vec, ctx=ctx_both, pos_map=pm, addon_info=lar).float()
                    v_pos, v_neg = v_both.chunk(2, dim=0)
                    z = z - dt * (v_neg + args.cfg * (v_pos - v_neg))

                z64 = unpatchify_flux2_latents(z * bn_std + bn_mean).to(amp_dtype)
                dec_imgs = []
                for k in range(0, n, args.vae_decode_chunk):
                    img_k = (vae.decode(z64[k : k + args.vae_decode_chunk]).sample.float() / 2.0 + 0.5).clamp(0.0, 1.0)
                    dec_imgs.append(img_k)
                imgs_512 = torch.cat(dec_imgs, dim=0)

                loc_dino_f.append(dino.extract(imgs_512))
                loc_haruka_f.append(haruka.extract(imgs_512))

                # Save 500 thumbnails from the held-out val slice [val_start_global .. val_start_global+500)
                for j in range(n):
                    g_idx = rank_global_start + s + j
                    if val_start_global <= g_idx < val_start_global + 500:
                        v_i = g_idx - val_start_global
                        arr = (F.interpolate(imgs_512[j : j + 1], size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype("uint8")
                        Image.fromarray(arr).save(out_dir / "val_fakes" / f"{v_i:04d}.jpg", quality=92)

            if rank == 0 and ((b_idx + 1) % 10 == 0 or (b_idx + 1) == n_batches):
                done_tot = min(n_total, (b_idx + 1) * bs * world_size)
                el = time.time() - t1
                rate = done_tot / max(el, 1e-3)
                eta = (n_total - done_tot) / max(rate, 1e-3) / 60.0
                print(f"[stage2 gen] {done_tot}/{n_total} ({rate:.1f} img/s | elapsed {el/60:.1f}m | ETA {eta:.1f}m)", flush=True)

        del runner, moe_model, te, qwen, vae
        gc.collect()
        torch.cuda.empty_cache()

        dino_fake_all = gather_tensors(torch.cat(loc_dino_f, dim=0)[:n_local], world_size, device)
        haruka_fake_all = gather_tensors(torch.cat(loc_haruka_f, dim=0)[:n_local], world_size, device)
        if rank == 0:
            torch.save({"dino_fake": dino_fake_all, "haruka_fake": haruka_fake_all}, str(fake_cache))
            print(f"[stage2] Saved {fake_cache} in {(time.time() - t1)/60:.1f}m", flush=True)
        if is_ddp:
            dist.barrier()

    # Stage 3: Train linear real/fake probe on DINOv2-Giant + analyze Haruka-Tagger-Large cosine reward
    if rank == 0:
        print(f"\n=== STAGE 3: Training DINOv2-Giant Linear Real/Fake Classifier (train={n_total - n_val} pairs, val={n_val} pairs) ===", flush=True)
        best = train_linear_probe(dino_real_all, dino_fake_all, n_val=n_val, device=device, out_dir=out_dir)

        haruka_cos_all = (haruka_real_all.float() * haruka_fake_all.float()).sum(dim=-1)
        haruka_cos_val = haruka_cos_all[n_total - n_val :]

        r_real = best["va_logits_real"]
        r_fake = best["va_logits_fake"]

        # Correlation between DINOv2 realness logit and Haruka cosine similarity on val fakes
        a = r_fake - r_fake.mean()
        b = haruka_cos_val - haruka_cos_val.mean()
        corr = float((a * b).sum() / (a.norm() * b.norm() + 1e-8))

        print("\n=== EXPERIMENT SUMMARY ===", flush=True)
        print(f"  Best WD               : {best['wd']}", flush=True)
        print(f"  Train Accuracy        : {best['tr_acc']*100:.2f}%", flush=True)
        print(f"  Val Accuracy (10k)    : {best['acc']*100:.2f}%", flush=True)
        print(f"  Val ROC-AUC (10k)     : {best['auc']:.4f}", flush=True)
        print(f"  Val Real Logit        : mean={r_real.mean():.3f}, std={r_real.std():.3f}", flush=True)
        print(f"  Val Fake Logit        : mean={r_fake.mean():.3f}, std={r_fake.std():.3f}", flush=True)
        print(f"  Haruka CosSim (50k)   : mean={haruka_cos_all.mean():.4f}, median={haruka_cos_all.median():.4f}, p10={haruka_cos_all.quantile(0.10):.4f}, p90={haruka_cos_all.quantile(0.90):.4f}", flush=True)
        print(f"  Corr(DinoLogit,Haruka): r = {corr:+.4f}", flush=True)

        # Build 5x5 grids of Top-25 vs Bottom-25 combined reward from the 500 saved val fakes
        z_dino = (r_fake[:500] - r_fake[:500].mean()) / (r_fake[:500].std() + 1e-6)
        z_haru = (haruka_cos_val[:500] - haruka_cos_val[:500].mean()) / (haruka_cos_val[:500].std() + 1e-6)
        comb = 0.5 * z_dino + 0.5 * z_haru
        order = torch.argsort(comb)

        def render_5x5(indices, path):
            grid = Image.new("RGB", (256 * 5, 256 * 5))
            draw = ImageDraw.Draw(grid)
            for k, idx_i in enumerate(indices[:25]):
                ii = int(idx_i)
                im = Image.open(out_dir / "val_fakes" / f"{ii:04d}.jpg")
                row, col = divmod(k, 5)
                x0, y0 = col * 256, row * 256
                grid.paste(im, (x0, y0))
                txt = f"d={r_fake[ii]:+.1f} h={haruka_cos_val[ii]:.2f}"
                draw.rectangle([x0 + 4, y0 + 4, x0 + 148, y0 + 22], fill=(0, 0, 0))
                draw.text((x0 + 8, y0 + 7), txt, fill=(255, 255, 255))
            grid.save(path)

        render_5x5(order[-25:].flip(0), out_dir / "top25_reward_5x5.png")
        render_5x5(order[:25], out_dir / "bot25_reward_5x5.png")
        print(f"  Saved reward grids to {out_dir}/top25_reward_5x5.png & bot25_reward_5x5.png", flush=True)

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
