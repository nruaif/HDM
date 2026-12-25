#!/usr/bin/env python3
"""
Flow-GRPO (arXiv:2505.05470) Online RL for LatentMoE-HDM (512x512, 2x MI325X).

Rewards:
  1. DINOv2-Giant (1536 -> 1) linear real/fake probe (visual realism & artifact rejection)
  2. Haruka-Tagger-Large (1152-d 18-query Slot-Sigmoid MHAttnPool) cosine similarity vs paired real target

Architecture / Stability:
  - Attaches Dense+Subspace LoRA (r=32, ~9.9M params) to attn.{qkv,proj} + moe.{shared_*,w_down,w_up}
  - Freezes all 128 routed experts & router (zero routing collapse, zero second reference model: toggle lora_scale=0!)
  - Exact marginal-preserving Flow-GRPO Reverse-Time SDE:
      x_{t-dt} = x_t - dt * [v + (sigma_t^2 / (2t)) * (x_t + (1-t)*v)] + sigma_t * sqrt(dt) * eps
  - Group-relative advantage (G=8/prompt) + PPO clipped surrogate + analytical KL penalty to frozen reference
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

import numpy as np
import timm
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from xut.modules.axial_rope import make_axial_pos  # noqa: E402
from xut.modules.latent_moe_hdm import LatentMoEConfig, LatentMoEHDM  # noqa: E402
from xut.train_helpers import MultiLayerTextEncoder, parse_te_layers  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

VAL_PROMPTS = [
    "year 2025, newest, masterpiece, best quality, 1girl, solo, ayase momo, dandadan, pink cardigan, school uniform, blue skirt, white socks, green earrings, looking at viewer, train station, dynamic angle",
    "year 2025, newest, masterpiece, best quality, 1girl, solo, long black hair, red eyes, white hanfu, holding paper umbrella, cherry blossoms, garden bridge, soft sunlight, detailed background",
    "year 2025, newest, masterpiece, best quality, 1girl, solo, navia (genshin impact), blonde hair, black hat, intricate gold and black dress, holding rifle, baroque illustration, vintage ink style",
    "year 2025, newest, masterpiece, best quality, 1girl, solo, short brown hair, maid headdress, black and white maid apron, sitting on bed, warm bedroom lamp lighting, soft anime shading",
    "year 2025, newest, masterpiece, best quality, 2girls, yukata, black hair, blonde hair, holding pink umbrella, eating crepe, cherry blossom trees, spring festival, happy, warm colors",
    "year 2025, newest, masterpiece, best quality, 1girl, solo, figure skating, black dress, long dark ponytail, ice rink, spotlight, dynamic pose, glowing blue ice",
    "year 2025, newest, masterpiece, best quality, 1girl, solo, sorasaki hina, blue archive, white hair, horns, halo, purple dress, holding blue bouquet, night city window, magical blue glow",
    "year 2025, newest, masterpiece, best quality, 1girl, solo, souryuu asuka langley, neon genesis evangelion, orange hair, red hairclips, playing violin, eyes closed, warm indoor lighting, painterly",
    "year 2025, newest, masterpiece, best quality, 1girl, solo, makise kurisu, steins;gate, long reddish brown hair, white shirt, red tie, tan jacket, leaning on poker table, mahjong tiles, moody lighting",
    "year 2025, newest, masterpiece, best quality, 2girls, uma musume, horse ears, school uniform, sitting on stone stairs, laptop, warm afternoon sunlight, slice of life",
    "year 2025, newest, masterpiece, best quality, 2girls, fuwawa abyssgard, mococo abyssgard, hololive, dog ears, blonde hair, pink and blue jackets, smiling, pastel anime illustration",
    "year 2025, newest, masterpiece, best quality, 2girls, twin drills, blonde hair, pink ribbons, red randoseru backpack, school uniform, standing side by side, clean anime art",
]


def parse_args():
    p = argparse.ArgumentParser(description="Flow-GRPO Online RL for LatentMoE-HDM")
    p.add_argument("--ckpt", type=str, default="/root/outputs/hdm_latent_moe_3b_512/hdm_moe_step_0232950.safetensors")
    p.add_argument("--reward_dir", type=str, default="/root/outputs/exp_reward_50k")
    p.add_argument("--out_dir", type=str, default="/root/outputs/flow_grpo_512")
    p.add_argument("--flux2_repo", type=str, default="black-forest-labs/FLUX.2-dev")
    p.add_argument("--te_repo", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--te_layers", type=str, default="10,19,28")
    p.add_argument("--dino_repo", type=str, default="facebook/dinov2-giant")
    p.add_argument("--haruka_repo", type=str, default="KaraKaraWitch/haruka-tagger-large")

    # Flow-GRPO hyperparameters
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--prompts_per_gpu", type=int, default=4, help="Prompts per GPU per GRPO step (global = prompts_per_gpu * world_size)")
    p.add_argument("--group_size", type=int, default=8, help="G rollouts per prompt")
    p.add_argument("--sde_steps", type=int, default=16, help="Number of SDE denoising steps during rollout")
    p.add_argument("--train_timesteps", type=int, default=6, help="Random SDE timesteps sampled per trajectory for policy update")
    p.add_argument("--sde_noise", type=float, default=0.7, help="Flow-GRPO SDE noise scale a in sigma_t = a*sqrt(t/(1-t))")
    p.add_argument("--cfg", type=float, default=4.0)
    p.add_argument("--shift", type=float, default=3.0)
    p.add_argument("--max_txt_len", type=int, default=256)

    # Reward weights & PPO/KL settings
    p.add_argument("--w_dino", type=float, default=0.5)
    p.add_argument("--w_haruka", type=float, default=0.5)
    p.add_argument("--clip_eps", type=float, default=1e-4, help="Flow-GRPO PPO ratio clip epsilon")
    p.add_argument("--kl_beta", type=float, default=0.04, help="Analytical KL penalty weight vs frozen reference")
    p.add_argument("--adv_clip", type=float, default=5.0)
    p.add_argument("--grad_batch_size", type=int, default=16, help="Microbatch size for policy backward pass")

    # LoRA & optimizer
    p.add_argument("--lora_rank", type=int, default=32)
    p.add_argument("--lora_alpha", type=float, default=32.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--val_every", type=int, default=25)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Toggleable LoRA Wrapper (scale=0.0 -> exact frozen reference policy!)
# ---------------------------------------------------------------------------
class ToggleLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 32, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        self.enabled = True
        in_f, out_f = base.in_features, base.out_features
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty(rank, in_f, device=dev, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(x, self.lora_a.to(x.dtype)), self.lora_b.to(x.dtype))
        return out + delta * self.scale


def inject_dense_subspace_lora(model: LatentMoEHDM, rank: int, alpha: float) -> list[ToggleLoRALinear]:
    model.requires_grad_(False)
    loras: list[ToggleLoRALinear] = []
    for blk in model.blocks:
        for parent, attr in (
            (blk.attn, "qkv"),
            (blk.attn, "proj"),
            (blk.moe, "shared_gate_up"),
            (blk.moe, "shared_down"),
            (blk.moe, "w_down"),
            (blk.moe, "w_up"),
        ):
            mod = getattr(parent, attr, None)
            if isinstance(mod, nn.Linear):
                wrapped = ToggleLoRALinear(mod, rank=rank, alpha=alpha)
                setattr(parent, attr, wrapped)
                loras.append(wrapped)
    return loras


def set_lora_enabled(loras: list[ToggleLoRALinear], enabled: bool):
    for m in loras:
        m.enabled = enabled


def save_lora_weights(model: LatentMoEHDM, path: Path):
    sd = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            sd[name] = p.detach().cpu()
    save_file(sd, str(path))


def unpatchify_flux2_latents(z128: torch.Tensor) -> torch.Tensor:
    b, c, h, w = z128.shape
    return z128.view(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)


# ---------------------------------------------------------------------------
# Reward Models: DINOv2-Giant Linear Real/Fake Probe + Haruka-Tagger-Large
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
        k, v = self.kv(self.norm(feats)).chunk(2, dim=-1)
        k = k.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        scale = self.head_dim ** -0.5

        q_c = self.q_coarse.expand(b, self.num_coarse, d).view(b, self.num_coarse, self.num_heads, self.head_dim).transpose(1, 2)
        lc = (q_c @ k.transpose(-2, -1)) * scale
        ac = torch.softmax(lc, dim=-2) * torch.sigmoid(lc + self.q_coarse_bias)
        zc = self.trunk_norm((ac @ v).transpose(1, 2).contiguous().view(b, self.num_coarse, d))

        ql = self.child_q_norm((zc.unsqueeze(2) + self.q_child).view(b, self.num_queries, d))
        ql = ql.view(b, self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)
        ll = (ql @ k.transpose(-2, -1)) * scale
        al = torch.softmax(ll, dim=-2) * torch.sigmoid(ll + self.q_child_bias)
        z_child = (al @ v).transpose(1, 2).contiguous().view(b, self.num_coarse, self.branches, d)

        z_tree = self.leaf_norm((zc.unsqueeze(2) + z_child).view(b, self.num_queries, d))
        mass_q = al.sum(dim=-1).mean(dim=1).unsqueeze(-1)
        z_tree = z_tree * (mass_q / (mass_q + 4.0))
        leaf_vecs = torch.einsum("bqd,qdf->bqf", z_tree, self.leaf_proj_weight) + self.leaf_proj_bias
        return leaf_vecs.reshape(b, self.out_dim)


class DualRewardScorer:
    def __init__(self, dino_repo: str, haruka_repo: str, probe_path: Path, device: torch.device, dtype: torch.dtype):
        self.device = device
        self.dtype = dtype
        self.mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

        # 1. DINOv2-Giant + linear real/fake probe
        self.dino = AutoModel.from_pretrained(dino_repo, dtype=dtype).to(device).eval()
        self.dino.requires_grad_(False)
        probe = load_file(str(probe_path), device="cpu")
        self.p_w = probe["weight"].to(device=device, dtype=torch.float32)  # [1, 1536]
        self.p_b = probe["bias"].to(device=device, dtype=torch.float32)    # [1]
        self.p_mean = probe["feat_mean"].to(device=device, dtype=torch.float32)
        self.p_std = probe["feat_std"].to(device=device, dtype=torch.float32)

        # 2. Haruka-Tagger-Large embedding extractor
        meta = json.loads(Path(hf_hub_download(haruka_repo, "haruka-tagger_metadata.json")).read_text(encoding="utf-8"))
        self.h_size = int(meta["img_size"])
        self.h_backbone = timm.create_model(meta["backbone"], pretrained=False, num_classes=0, global_pool="")
        dim = self.h_backbone.num_features
        nh = next(h for h in (16, 12, 8, 4, 2, 1) if dim % h == 0)
        self.h_pool = _HarukaMHAttnPool(dim=dim, num_heads=nh, num_queries=int(meta["num_queries"]), pool_mode=meta["pool_mode"])
        sd = load_file(hf_hub_download(haruka_repo, "haruka-tagger.safetensors"), device="cpu")
        self.h_backbone.load_state_dict({k[9:]: v for k, v in sd.items() if k.startswith("backbone.")}, strict=True)
        self.h_pool.load_state_dict({k[10:]: v for k, v in sd.items() if k.startswith("head_pool.")}, strict=True)
        self.h_backbone.to(device=device, dtype=dtype).eval().requires_grad_(False)
        self.h_pool.to(device=device, dtype=dtype).eval().requires_grad_(False)

    @torch.no_grad()
    def score(self, imgs_01: torch.Tensor, target_haruka: torch.Tensor | None = None):
        x = imgs_01.to(device=self.device, dtype=torch.float32)
        # DINOv2-Giant (224)
        x_d = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        x_d = ((x_d - self.mean) / self.std).to(self.dtype)
        with torch.amp.autocast("cuda", dtype=self.dtype):
            cls_d = self.dino(pixel_values=x_d).last_hidden_state[:, 0, :].float()
        dino_logit = (((cls_d - self.p_mean) / self.p_std) @ self.p_w.T + self.p_b).squeeze(-1)

        # Haruka-Tagger-Large (448)
        haruka_cos = None
        if target_haruka is not None:
            x_h = F.interpolate(x, size=(self.h_size, self.h_size), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
            x_h = ((x_h - self.mean) / self.std).to(self.dtype)
            with torch.amp.autocast("cuda", dtype=self.dtype):
                feats = self.h_backbone.forward_features(x_h)
                if feats.ndim == 4:
                    feats = feats.flatten(2).transpose(1, 2) if feats.shape[1] == self.h_backbone.num_features else feats.flatten(1, 2)
                emb_h = F.normalize(self.h_pool(feats).float(), dim=-1)
            haruka_cos = (emb_h * target_haruka.to(self.device, dtype=torch.float32)).sum(dim=-1)
        return dino_logit, haruka_cos


# ---------------------------------------------------------------------------
# Flow-GRPO SDE Helpers
# ---------------------------------------------------------------------------
def build_sigmas(steps: int, shift: float, device: torch.device) -> torch.Tensor:
    u = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
    return (shift * u) / (1.0 + (shift - 1.0) * u) if shift != 1.0 else u


def sde_step_mean_std(
    x_t: torch.Tensor,
    v_cfg: torch.Tensor,
    t_val: float,
    t_next: float,
    noise_a: float,
) -> tuple[torch.Tensor, float]:
    dt = t_val - t_next
    if t_next <= 1e-6 or noise_a <= 0.0:
        return x_t - dt * v_cfg, 0.0
    # Clamp t away from 1.0 so sigma_t = a * sqrt(t / (1 - t)) stays well-conditioned at step 0
    t_safe = min(t_val, 0.98)
    sigma_t = noise_a * math.sqrt(t_safe / (1.0 - t_safe))
    drift = v_cfg + (sigma_t * sigma_t) / (2.0 * max(t_val, 1e-5)) * (x_t + (1.0 - t_val) * v_cfg)
    mean = x_t - dt * drift
    std = sigma_t * math.sqrt(dt)
    return mean, std


@torch.no_grad()
def run_val_grid(
    model: LatentMoEHDM,
    te: MultiLayerTextEncoder,
    tokenizer,
    vae: AutoencoderKLFlux2,
    bn_mean: torch.Tensor,
    bn_std: torch.Tensor,
    scorer: DualRewardScorer,
    out_path: Path,
    device: torch.device,
    amp_dtype: torch.dtype,
    cfg: float,
    shift: float,
    max_txt_len: int,
):
    model.eval()
    n = len(VAL_PROMPTS)
    toks = tokenizer(VAL_PROMPTS + [""] * n, padding=True, truncation=True, max_length=max_txt_len, return_tensors="pt")
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        ctx_both = te(toks["input_ids"].to(device), toks["attention_mask"].to(device)).to(amp_dtype)
    ctx_both[n:].zero_()

    pos_32 = make_axial_pos(32, 32, dtype=amp_dtype, device=device).unsqueeze(0).expand(2 * n, -1, -1)
    lar = torch.zeros((2 * n, 1), device=device, dtype=torch.float32)
    gen = torch.Generator(device=device).manual_seed(12345)
    z = torch.randn((n, 128, 32, 32), device=device, dtype=torch.float32, generator=gen)
    sigmas = build_sigmas(24, shift, device)

    for i in range(24):
        t_val = float(sigmas[i].item())
        dt = float((sigmas[i] - sigmas[i + 1]).item())
        t_vec = torch.full((2 * n,), t_val, device=device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            v_both = model(z.to(amp_dtype).repeat(2, 1, 1, 1), t_vec, ctx=ctx_both, pos_map=pos_32, addon_info=lar).float()
        vp, vn = v_both.chunk(2, dim=0)
        z = z - dt * (vn + cfg * (vp - vn))

    z64 = unpatchify_flux2_latents(z * bn_std + bn_mean).to(amp_dtype)
    imgs = (vae.decode(z64).sample.float() / 2.0 + 0.5).clamp(0.0, 1.0)
    dino_l, _ = scorer.score(imgs, target_haruka=None)

    # Save 4x3 grid (512px tiles)
    grid = Image.new("RGB", (512 * 4, 512 * 3))
    for k in range(n):
        r, c = divmod(k, 4)
        arr = (imgs[k].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype("uint8")
        grid.paste(Image.fromarray(arr), (c * 512, r * 512))
    grid.save(out_path)
    return float(dino_l.mean().item())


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
    if is_ddp:
        dist.barrier()

    # Load cached 45,000 train prompts + paired Haruka target embeddings from exp_reward_50k
    rdir = Path(args.reward_dir)
    rblob = torch.load(str(rdir / "real_embeds.pt"), map_location="cpu", weights_only=False)
    prompts_pool = rblob["prompts"][:45000]
    haruka_pool = rblob["haruka_real"][:45000]  # [45000, 1152] FP16 L2-normalized
    del rblob

    # Load text encoder + VAE + DualRewardScorer
    tokenizer = AutoTokenizer.from_pretrained(args.te_repo)
    qwen = AutoModel.from_pretrained(args.te_repo, dtype=amp_dtype).to(device).eval().requires_grad_(False)
    te_layers = parse_te_layers(args.te_layers, int(qwen.config.num_hidden_layers))
    te = MultiLayerTextEncoder(qwen, te_layers).to(device).eval().requires_grad_(False)
    ctx_dim = int(qwen.config.hidden_size) * len(te_layers)

    vae = AutoencoderKLFlux2.from_pretrained(args.flux2_repo, subfolder="vae", dtype=amp_dtype).to(device).eval().requires_grad_(False)
    bn_mean = vae.bn.running_mean.to(device=device, dtype=torch.float32).view(1, 128, 1, 1)
    bn_std = torch.sqrt(vae.bn.running_var.to(device=device, dtype=torch.float32).view(1, 128, 1, 1) + float(vae.config.batch_norm_eps))

    scorer = DualRewardScorer(args.dino_repo, args.haruka_repo, rdir / "dinov2_giant_realfake_linear.safetensors", device=device, dtype=amp_dtype)

    # Load LatentMoE-HDM + inject toggleable Dense+Subspace LoRA (r=32, ~9.9M trainable params)
    sd = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in load_file(args.ckpt, device="cpu").items()}
    use_res_cnn = any(k.startswith("res_cnn.") for k in sd)
    res_cnn_dim = int(sd["res_cnn.conv_in.weight"].shape[0]) if use_res_cnn else 256
    cfg = LatentMoEConfig(
        text_in_dim=ctx_dim, vae_channels=128, patch_size=1, top_k=8, tread_rate=0.0, use_logit_qb=True,
        use_res_cnn=use_res_cnn, res_cnn_dim=res_cnn_dim,
    )
    model = LatentMoEHDM(cfg).to(device).eval()
    model.load_state_dict(sd, strict=True)
    model.cast_experts_dtype(amp_dtype)
    del sd

    loras = inject_dense_subspace_lora(model, rank=args.lora_rank, alpha=args.lora_alpha)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in lora_params)
    if rank == 0:
        print(f"[init] Flow-GRPO Dense+Subspace LoRA: r={args.lora_rank}, trainable={n_train/1e6:.2f}M params, G={args.group_size}, sde_steps={args.sde_steps}", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))
    pos_32 = make_axial_pos(32, 32, dtype=amp_dtype, device=device).unsqueeze(0)
    sigmas = build_sigmas(args.sde_steps, args.shift, device)

    # Step-0 baseline validation grid (exact same seed/prompts before any RL update)
    if rank == 0:
        val_d0 = run_val_grid(
            model, te, tokenizer, vae, bn_mean, bn_std, scorer,
            out_dir / "val_step_0000.png", device, amp_dtype, args.cfg, args.shift, args.max_txt_len,
        )
        print(f"[val step=0000] baseline 12-prompt mean DINOv2-Giant realness logit = {val_d0:+.3f}", flush=True)
    if is_ddp:
        dist.barrier()

    rng = random.Random(args.seed + rank * 10007)
    p_per_gpu = args.prompts_per_gpu
    G = args.group_size
    B_roll = p_per_gpu * G  # e.g. 4 * 8 = 32 images/GPU (64 global)
    # Normalization constants from our 50k run so w_dino & w_haruka are balanced
    DINO_STD = 3.48
    HARUKA_STD = 0.11

    t_start = time.time()
    for step in range(1, args.steps + 1):
        t0 = time.time()
        # 1. Sample prompts for this GPU and encode once
        p_ids = [rng.randrange(len(prompts_pool)) for _ in range(p_per_gpu)]
        caps = [prompts_pool[i] for i in p_ids]
        tgt_h = haruka_pool[p_ids].repeat_interleave(G, dim=0)  # [B_roll, 1152]

        toks = tokenizer(caps + [""] * p_per_gpu, padding=True, truncation=True, max_length=args.max_txt_len, return_tensors="pt")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            ctx_u = te(toks["input_ids"].to(device), toks["attention_mask"].to(device)).to(amp_dtype)
        ctx_u[p_per_gpu:].zero_()
        ctx_pos_g = ctx_u[:p_per_gpu].repeat_interleave(G, dim=0)  # [B_roll, T_txt, 3072]
        ctx_neg_g = ctx_u[p_per_gpu:].repeat_interleave(G, dim=0)
        ctx_both_roll = torch.cat([ctx_pos_g, ctx_neg_g], dim=0)   # [2*B_roll, T_txt, 3072]

        # 2. On-policy Flow-GRPO SDE Rollout (save x_t, x_{t-1}, old_logp, ref_mean at each SDE step)
        model.eval()
        model.set_grad_ckpt(False)
        set_lora_enabled(loras, True)

        z = torch.randn((B_roll, 128, 32, 32), device=device, dtype=torch.float32)
        pm_roll = pos_32.expand(2 * B_roll, -1, -1)
        lar_roll = torch.zeros((2 * B_roll, 1), device=device, dtype=torch.float32)

        traj_xt = []
        traj_xnext = []
        traj_old_lp = []

        with torch.no_grad():
            for i in range(args.sde_steps):
                t_val = float(sigmas[i].item())
                t_next = float(sigmas[i + 1].item())
                t_vec = torch.full((2 * B_roll,), t_val, device=device, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    v_both = model(z.to(amp_dtype).repeat(2, 1, 1, 1), t_vec, ctx=ctx_both_roll, pos_map=pm_roll, addon_info=lar_roll).float()
                vp, vn = v_both.chunk(2, dim=0)
                v_cfg = vn + args.cfg * (vp - vn)
                mu, std = sde_step_mean_std(z, v_cfg, t_val, t_next, args.sde_noise)
                if std > 0.0:
                    eps = torch.randn_like(z)
                    z_next = mu + std * eps
                    # Per-element mean log-prob (omitting constant -log(std*sqrt(2pi)))
                    old_lp = -0.5 * ((z_next - mu) / std).square().mean(dim=(1, 2, 3))
                    traj_xt.append(z.cpu())
                    traj_xnext.append(z_next.cpu())
                    traj_old_lp.append(old_lp.cpu())
                else:
                    z_next = mu
                z = z_next

            # Decode final latents & compute dual rewards
            z64 = unpatchify_flux2_latents(z * bn_std + bn_mean).to(amp_dtype)
            imgs = (vae.decode(z64).sample.float() / 2.0 + 0.5).clamp(0.0, 1.0)
            r_dino, r_haruka = scorer.score(imgs, target_haruka=tgt_h)

        # Group-relative advantage per prompt (GRPO)
        r_comb = args.w_dino * (r_dino / DINO_STD) + args.w_haruka * (r_haruka / HARUKA_STD)
        r_grp = r_comb.view(p_per_gpu, G)
        adv = ((r_grp - r_grp.mean(dim=1, keepdim=True)) / (r_grp.std(dim=1, keepdim=True) + 1e-4)).clamp(-args.adv_clip, args.adv_clip)
        adv_flat = adv.reshape(B_roll)

        # 3. Flow-GRPO Policy Update over subsampled SDE timesteps
        n_sde = len(traj_xt)
        chosen_ts = sorted(rng.sample(range(n_sde), min(args.train_timesteps, n_sde)))

        model.train()
        model.set_grad_ckpt(True)
        opt.zero_grad(set_to_none=True)

        gb = args.grad_batch_size
        n_mb = math.ceil(B_roll / gb)
        tot_accum = len(chosen_ts) * n_mb
        loss_acc, kl_acc, clip_acc = 0.0, 0.0, 0.0

        for t_idx in chosen_ts:
            t_val = float(sigmas[t_idx].item())
            t_next = float(sigmas[t_idx + 1].item())
            xt_all = traj_xt[t_idx]
            xn_all = traj_xnext[t_idx]
            olp_all = traj_old_lp[t_idx]

            for m_i in range(n_mb):
                s = m_i * gb
                e = min(B_roll, s + gb)
                n_b = e - s
                xt_b = xt_all[s:e].to(device, dtype=torch.float32)
                xn_b = xn_all[s:e].to(device, dtype=torch.float32)
                olp_b = olp_all[s:e].to(device, dtype=torch.float32)
                adv_b = adv_flat[s:e]

                ctx_b = torch.cat([ctx_pos_g[s:e], ctx_neg_g[s:e]], dim=0)
                pm_b = pos_32.expand(2 * n_b, -1, -1)
                lar_b = torch.zeros((2 * n_b, 1), device=device, dtype=torch.float32)
                t_vec = torch.full((2 * n_b,), t_val, device=device, dtype=torch.float32)
                x_in = xt_b.to(amp_dtype).repeat(2, 1, 1, 1)

                # Reference policy mean (lora_scale=0, zero extra VRAM!)
                set_lora_enabled(loras, False)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                    v_ref_both = model(x_in, t_vec, ctx=ctx_b, pos_map=pm_b, addon_info=lar_b).float()
                vrp, vrn = v_ref_both.chunk(2, dim=0)
                mu_ref, std = sde_step_mean_std(xt_b, vrn + args.cfg * (vrp - vrn), t_val, t_next, args.sde_noise)

                # Current policy mean (with grad on LoRA)
                set_lora_enabled(loras, True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    v_cur_both = model(x_in, t_vec, ctx=ctx_b, pos_map=pm_b, addon_info=lar_b).float()
                vcp, vcn = v_cur_both.chunk(2, dim=0)
                mu_cur, _ = sde_step_mean_std(xt_b, vcn + args.cfg * (vcp - vcn), t_val, t_next, args.sde_noise)

                cur_lp = -0.5 * ((xn_b - mu_cur) / std).square().mean(dim=(1, 2, 3))
                ratio = torch.exp((cur_lp - olp_b).clamp(-10.0, 10.0))
                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_b
                pg_loss = -torch.minimum(surr1, surr2).mean()
                kl_loss = 0.5 * ((mu_cur - mu_ref) / std).square().mean()

                # Scale by 1000.0 so per-element mean log-prob grads stay well above AdamW eps=1e-8
                loss = 1000.0 * (pg_loss + args.kl_beta * kl_loss) / float(tot_accum)
                loss.backward()

                loss_acc += float(pg_loss.item()) / float(tot_accum)
                kl_acc += float(kl_loss.item()) / float(tot_accum)
                clip_acc += float(((ratio - 1.0).abs() > args.clip_eps).float().mean().item()) / float(tot_accum)

        # Sync LoRA gradients across ranks (manual all_reduce — avoids DDP wrapper overhead)
        if is_ddp:
            for p in lora_params:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        gn = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
        opt.step()

        # Gather metrics across ranks for clean logging
        stats = torch.tensor(
            [r_dino.mean().item(), r_haruka.mean().item(), r_comb.mean().item(), loss_acc, kl_acc, clip_acc],
            device=device,
            dtype=torch.float32,
        )
        if is_ddp:
            dist.all_reduce(stats, op=dist.ReduceOp.AVG)
        dt_s = time.time() - t0
        if rank == 0:
            print(
                f"[FlowGRPO {step:03d}/{args.steps}] dino={stats[0]:+.3f} | haruka={stats[1]:.4f} | R={stats[2]:+.3f} "
                f"| pg={stats[3]:+.5f} | kl={stats[4]:.5f} | clip={stats[5]*100:4.1f}% | gn={gn:.3f} | {dt_s:.1f}s",
                flush=True,
            )

        if step % args.val_every == 0 or step == args.steps:
            if rank == 0:
                save_lora_weights(model, out_dir / f"flow_grpo_lora_step_{step:04d}.safetensors")
                val_d = run_val_grid(
                    model, te, tokenizer, vae, bn_mean, bn_std, scorer,
                    out_dir / f"val_step_{step:04d}.png", device, amp_dtype, args.cfg, args.shift, args.max_txt_len,
                )
                print(f"[val step={step:04d}] 12-prompt mean DINOv2-Giant realness logit = {val_d:+.3f} (elapsed {(time.time()-t_start)/60:.1f}m)", flush=True)
            if is_ddp:
                dist.barrier()

    if rank == 0:
        save_lora_weights(model, out_dir / "flow_grpo_lora_final.safetensors")
        print(f"[done] Saved final Flow-GRPO LoRA to {out_dir / 'flow_grpo_lora_final.safetensors'}", flush=True)
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
