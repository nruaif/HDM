#!/usr/bin/env python3
"""
Standalone inference script for LatentMoE-HDM (2.90B total / 350.5M active, FLUX.2 128ch VAE).

Supports both standard BF16/FP16 inference and Low-VRAM / Fast Megakernel inference
(e.g., RTX 3050 4-8 GB, RTX 3060/4060, MI325X) with INT8/INT4 routed experts, sequential
component offload, 1024px 2D block-sparse + pooled-global attention, and TeaCache step caching.

Examples:
  # Standard 512px BF16 inference
  python scripts/infer_latent_moe.py --ckpt model.safetensors \\
      --prompt "year 2025, newest, masterpiece, best quality, 1girl, silver hair, blue eyes, sunset" --out out.png

  # RTX 3050 8 GB fast 512px / 1024px inference (~3.3 GB VRAM, INT8 MoE + sparse 1024px attn + TeaCache)
  python scripts/infer_latent_moe.py --ckpt model.safetensors --fast --quant int8 --low_vram \\
      --width 1024 --height 1024 --attn_mode sparse --cache_thresh 0.12 --prompt "..." --out out_1024.png

  # RTX 3050 4 GB Laptop (~2.1 GB VRAM, INT4 MoE + sequential CFG)
  python scripts/infer_latent_moe.py --ckpt model.safetensors --fast --quant int4 --low_vram --seq_cfg \\
      --width 512 --height 512 --prompt "..." --out out_4gb.png
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

DEFAULT_REPO_ID = "Shio-Koube/Kimiko-gen-alpha-0.3A3B"


def _load_model_modules(repo_id: str, hf_token: str | None = None):
    """Load LatentMoEConfig, LatentMoEHDM, and make_axial_pos from local repo or HF hub."""
    here = Path(__file__).resolve()
    local_mod_dir = here.parents[1] / "src" / "xut" / "modules"
    if (local_mod_dir / "latent_moe_hdm.py").is_file() and (local_mod_dir / "axial_rope.py").is_file():
        src_dir = str(here.parents[1] / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from xut.modules.axial_rope import make_axial_pos
        from xut.modules.latent_moe_hdm import LatentMoEConfig, LatentMoEHDM

        return LatentMoEConfig, LatentMoEHDM, make_axial_pos

    # Standalone mode: download src/axial_rope.py and src/latent_moe_hdm.py from HF
    axial_path = Path(hf_hub_download(repo_id, "src/axial_rope.py", token=hf_token))
    moe_path = Path(hf_hub_download(repo_id, "src/latent_moe_hdm.py", token=hf_token))

    pkg_name = "_latent_moe_hf"
    pkg_dir = axial_path.parent
    if str(pkg_dir) not in sys.path:
        sys.path.insert(0, str(pkg_dir))

    spec_a = importlib.util.spec_from_file_location(f"{pkg_name}.axial_rope", axial_path)
    mod_a = importlib.util.module_from_spec(spec_a)
    sys.modules[f"{pkg_name}.axial_rope"] = mod_a
    spec_a.loader.exec_module(mod_a)

    spec_m = importlib.util.spec_from_file_location(
        f"{pkg_name}.latent_moe_hdm",
        moe_path,
        submodule_search_locations=[str(pkg_dir)],
    )
    mod_m = importlib.util.module_from_spec(spec_m)
    mod_m.__package__ = pkg_name
    sys.modules[f"{pkg_name}.latent_moe_hdm"] = mod_m
    spec_m.loader.exec_module(mod_m)

    return mod_m.LatentMoEConfig, mod_m.LatentMoEHDM, mod_a.make_axial_pos


class MultiLayerTextEncoder(nn.Module):
    """Concatenates selected Qwen3 layers (RMSNorm on intermediate layers, native final RMSNorm on last)."""

    def __init__(self, model: nn.Module, layers: list[int]):
        super().__init__()
        self.model = model
        self.layers = list(layers)
        self.num_layers = int(model.config.num_hidden_layers)
        self.need_hidden = any(l_idx != self.num_layers for l_idx in self.layers)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=self.need_hidden,
            return_dict=True,
        )
        if not self.need_hidden and len(self.layers) == 1:
            return out.last_hidden_state
        hs = out.hidden_states
        chunks = []
        for l_idx in self.layers:
            if l_idx == self.num_layers:
                chunks.append(out.last_hidden_state)
            else:
                h = hs[l_idx]
                chunks.append(F.rms_norm(h, (h.size(-1),), eps=1e-6))
        return torch.cat(chunks, dim=-1)


def unpatchify_flux2_latents(z128: torch.Tensor) -> torch.Tensor:
    b, c, h, w = z128.shape
    return z128.view(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)


def parse_args():
    p = argparse.ArgumentParser(description="Run LatentMoE-HDM inference (standard or fast/low-VRAM megakernel).")
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--neg_prompt", type=str, default="")
    p.add_argument("--out", type=str, default="output.png")
    p.add_argument("--repo_id", type=str, default=DEFAULT_REPO_ID)
    p.add_argument("--ckpt", type=str, default="", help="Optional local .safetensors path (overrides --repo_id)")
    p.add_argument("--flux2_repo", type=str, default="black-forest-labs/FLUX.2-dev")
    p.add_argument("--te_repo", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--steps", type=int, default=28)
    p.add_argument("--cfg", type=float, default=4.0)
    p.add_argument("--shift", type=float, default=3.0)
    p.add_argument("--max_txt_len", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hf_token", type=str, default=None)

    # Fast megakernel & low-VRAM / CPU options (RTX 3050 4-8 GB or pure CPU)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Execution device (default: auto)")
    p.add_argument("--cpu_threads", type=int, default=0, help="PyTorch CPU intra-op threads (0=auto; try physical core count, e.g. 8-12)")
    p.add_argument("--fast", action="store_true", help="Use FastLatentMoEInference (GPU Triton megakernel or CPU oneDNN BF16/INT8)")
    p.add_argument("--quant", type=str, default="none", choices=["none", "int8", "int4"], help="Weight-only quantization (GPU: int8 ~3.3GB / int4 ~2.0GB; CPU: int8 oneDNN ~2.9GB)")
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"], help="Compute dtype (bf16 fastest on Ampere+/CDNA3 & modern CPUs; fp16 on Turing)")
    p.add_argument("--infer_top_k", type=int, default=0, help="Override active MoE top_k at normal/low noise (0=model default 8; 4 or 6 gives ~1.4-1.7x CPU speedup)")
    p.add_argument("--infer_top_k_high", type=int, default=0, help="Optional heavy-noise active MoE top_k for t >= --dual_t_split (e.g. 16 for dual-schedule checkpoints; 0=same as --infer_top_k)")
    p.add_argument("--dual_t_split", type=float, default=0.8146, help="Timestep threshold t >= dual_t_split where --infer_top_k_high is active (default 0.8146 for LN(1.9,0.9) vs LN(1.4,1.0))")
    p.add_argument("--cfg_interval", type=str, default="", help="Optional Karras Guidance Interval 't_min,t_max' (e.g. '0.15,0.85' skips neg CFG pass outside interval, ~25-30%% faster)")
    p.add_argument("--low_vram", action="store_true", help="Sequentially offload Qwen3 -> DiT -> FLUX.2 VAE to minimize peak VRAM/RAM")
    p.add_argument("--seq_cfg", action="store_true", help="Run positive and negative CFG passes sequentially (B=1) to halve activation memory")

    # Optional 1024px attention overhead reduction & step caching
    p.add_argument("--attn_mode", type=str, default="full", choices=["full", "sparse"], help="sparse: 2D local 3x3 super-tile + pooled global K/V (~4.5x fewer attn FLOPs at 1024px)")
    p.add_argument("--sparse_tile", type=int, default=8, help="2D tile size in latent patches for sparse attention")
    p.add_argument("--sparse_pool", type=int, default=4, help="Spatial pooling stride for global K/V summaries")
    p.add_argument("--cache_thresh", type=float, default=0.0, help="TeaCache step-residual reuse threshold (e.g. 0.10-0.15 skips ~30-45%% of steps; 0=off)")

    # Optional Patch Forcing samplers (for PF-trained checkpoints)
    p.add_argument("--sampler", type=str, default="euler", choices=["euler", "dual_loop", "look_ahead"])
    p.add_argument("--pf_percentile", type=float, default=0.4)
    p.add_argument("--pf_alpha", type=float, default=1.5)
    p.add_argument("--pf_inner_steps", type=int, default=4)
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    assert args.width % 16 == 0 and args.height % 16 == 0, "width and height must be multiples of 16"
    if args.quant != "none" or args.attn_mode == "sparse" or args.cache_thresh > 0.0 or args.infer_top_k > 0:
        args.fast = True

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cpu":
        if args.cpu_threads > 0:
            torch.set_num_threads(args.cpu_threads)
        amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    else:
        if args.dtype == "fp32":
            amp_dtype = torch.float32
        else:
            amp_dtype = torch.bfloat16 if (args.dtype == "bf16" and torch.cuda.is_bf16_supported()) else torch.float16

    cfg_t_min, cfg_t_max = 0.0, 1.0
    if args.cfg_interval.strip():
        parts = [float(x.strip()) for x in args.cfg_interval.split(",")]
        cfg_t_min, cfg_t_max = parts[0], parts[1]

    LatentMoEConfig, LatentMoEHDM, make_axial_pos = _load_model_modules(args.repo_id, args.hf_token)

    ckpt_path = args.ckpt or hf_hub_download(args.repo_id, "model.safetensors", token=args.hf_token)
    print(f"[init] Checkpoint: {ckpt_path} | device={device} | dtype={amp_dtype} | fast={args.fast} | quant={args.quant} | attn={args.attn_mode}")

    # 1. Encode text prompt (and offload Qwen3 immediately if --low_vram)
    tokenizer = AutoTokenizer.from_pretrained(args.te_repo, token=args.hf_token)
    qwen = AutoModel.from_pretrained(args.te_repo, dtype=amp_dtype, token=args.hf_token).to(device).eval()
    te = MultiLayerTextEncoder(qwen, [10, 19, 28]).to(device).eval()
    ctx_dim = int(qwen.config.hidden_size) * 3

    toks = tokenizer([args.prompt, args.neg_prompt], padding=True, truncation=True, max_length=args.max_txt_len, return_tensors="pt")
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        ctx_both = te(toks["input_ids"].to(device), toks["attention_mask"].to(device)).to(amp_dtype)

    if args.low_vram:
        del te, qwen, tokenizer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 2. Load LatentMoE-HDM on CPU first so INT8/INT4 quantization never spikes GPU VRAM
    sd = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in load_file(ckpt_path, device="cpu").items()}
    use_res_cnn = any(k.startswith("res_cnn.") for k in sd)
    res_cnn_dim = int(sd["res_cnn.conv_in.weight"].shape[0]) if use_res_cnn else 256
    use_patch_forcing = any(k.startswith("logvar_head.") for k in sd)
    cfg = LatentMoEConfig(
        text_in_dim=ctx_dim, vae_channels=128, patch_size=1, top_k=8, tread_rate=0.0, use_logit_qb=True,
        use_res_cnn=use_res_cnn, res_cnn_dim=res_cnn_dim, use_patch_forcing=use_patch_forcing,
    )
    model = LatentMoEHDM(cfg).eval()
    model.load_state_dict(sd, strict=True)
    del sd

    if args.fast:
        from xut.modules.triton_infer_megakernel import FastLatentMoEInference

        # Quantize routed experts on CPU before moving to GPU -> avoids 5.8 GB spike on 4-8 GB GPUs!
        runner = FastLatentMoEInference(
            model,
            quant=args.quant,
            dtype=amp_dtype,
            attn_mode=args.attn_mode,
            sparse_tile=args.sparse_tile,
            sparse_pool=args.sparse_pool,
            cache_thresh=args.cache_thresh,
            infer_top_k=(args.infer_top_k if args.infer_top_k > 0 else None),
            device_type=device.type,
        ).to(device)
    else:
        model = model.to(device)
        model.cast_experts_dtype(amp_dtype)
        runner = model

    lh, lw = args.height // 16, args.width // 16
    pos_map_1 = make_axial_pos(lh, lw, dtype=amp_dtype, device=device).unsqueeze(0)
    pos_map_2 = pos_map_1.expand(2, -1, -1)
    log_ar_1 = torch.full((1, 1), math.log(float(args.width) / float(args.height)), device=device, dtype=torch.float32)
    log_ar_2 = log_ar_1.expand(2, -1)

    gen = torch.Generator(device=device).manual_seed(args.seed)
    z = torch.randn((1, 128, lh, lw), device=device, dtype=torch.float32, generator=gen)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    s_val = float(args.shift)
    if args.sampler in ("look_ahead", "dual_loop"):
        from xut.modules.patch_forcing import sample_dual_loop, sample_look_ahead

        ctx_pos, ctx_neg = ctx_both[0:1], ctx_both[1:2]
        if args.sampler == "look_ahead":
            z = sample_look_ahead(
                model, z, ctx_pos, ctx_neg, pos_map_1, log_ar_1,
                steps=max(1, args.steps // 2), cfg=args.cfg, shift=s_val,
                percentile=args.pf_percentile, alpha=args.pf_alpha, amp_dtype=amp_dtype,
            )
        else:
            inner = max(1, int(args.pf_inner_steps))
            outer = max(1, args.steps // inner)
            z = sample_dual_loop(
                model, z, ctx_pos, ctx_neg, pos_map_1, log_ar_1,
                outer_steps=outer, inner_steps=inner, cfg=args.cfg, shift=s_val,
                percentile=args.pf_percentile, amp_dtype=amp_dtype,
            )
    else:
        u_grid = torch.linspace(1.0, 0.0, args.steps + 1, device=device, dtype=torch.float32)
        sigmas = (s_val * u_grid) / (1.0 + (s_val - 1.0) * u_grid) if s_val != 1.0 else u_grid

        if hasattr(runner, "reset_cache"):
            runner.reset_cache()

        base_k = args.infer_top_k if args.infer_top_k > 0 else int(cfg.top_k)

        for i in range(args.steps):
            t_val = float(sigmas[i].item())
            dt = float((sigmas[i] - sigmas[i + 1]).item())
            step_k = int(args.infer_top_k_high) if (args.infer_top_k_high > 0 and t_val >= args.dual_t_split) else base_k
            use_cfg_step = (args.cfg > 1.0) and (cfg_t_min <= t_val <= cfg_t_max)
            allow_cache = (0 < i < args.steps - 1) and (not args.seq_cfg) and use_cfg_step

            if not use_cfg_step:
                t_1 = torch.full((1,), t_val, device=device, dtype=torch.float32)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    if args.fast:
                        v = runner(z.to(amp_dtype), t_1, ctx=ctx_both[0:1], pos_map=pos_map_1, addon_info=log_ar_1, allow_cache=False, top_k=step_k).float()
                    else:
                        v = runner(z.to(amp_dtype), t_1, ctx=ctx_both[0:1], pos_map=pos_map_1, addon_info=log_ar_1, top_k=step_k).float()
                z = z - dt * v
            elif args.seq_cfg:
                t_1 = torch.full((1,), t_val, device=device, dtype=torch.float32)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    if args.fast:
                        v_pos = runner(z.to(amp_dtype), t_1, ctx=ctx_both[0:1], pos_map=pos_map_1, addon_info=log_ar_1, allow_cache=False, top_k=step_k).float()
                        v_neg = runner(z.to(amp_dtype), t_1, ctx=ctx_both[1:2], pos_map=pos_map_1, addon_info=log_ar_1, allow_cache=False, top_k=step_k).float()
                    else:
                        v_pos = runner(z.to(amp_dtype), t_1, ctx=ctx_both[0:1], pos_map=pos_map_1, addon_info=log_ar_1, top_k=step_k).float()
                        v_neg = runner(z.to(amp_dtype), t_1, ctx=ctx_both[1:2], pos_map=pos_map_1, addon_info=log_ar_1, top_k=step_k).float()
                z = z - dt * (v_neg + args.cfg * (v_pos - v_neg))
            else:
                t_2 = torch.full((2,), t_val, device=device, dtype=torch.float32)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    if args.fast:
                        v_both = runner(
                            z.to(amp_dtype).repeat(2, 1, 1, 1), t_2, ctx=ctx_both,
                            pos_map=pos_map_2, addon_info=log_ar_2, allow_cache=allow_cache, top_k=step_k,
                        ).float()
                    else:
                        v_both = runner(
                            z.to(amp_dtype).repeat(2, 1, 1, 1), t_2, ctx=ctx_both,
                            pos_map=pos_map_2, addon_info=log_ar_2, top_k=step_k,
                        ).float()
                v_pos, v_neg = v_both.chunk(2, dim=0)
                z = z - dt * (v_neg + args.cfg * (v_pos - v_neg))

    if device.type == "cuda":
        torch.cuda.synchronize()
    dt_dit = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    cache_msg = f" | cache_hits={runner.cache_hits}/{runner.total_evals}" if hasattr(runner, "cache_hits") and args.cache_thresh > 0 else ""
    print(f"[dit] {args.steps} steps ({args.width}x{args.height}) in {dt_dit:.2f}s ({dt_dit / args.steps * 1000:.1f} ms/step) | peak_vram={peak_gb:.2f} GB{cache_msg}")

    # 3. Offload DiT if --low_vram and decode with FLUX.2 VAE
    if args.low_vram:
        del runner, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    vae = AutoencoderKLFlux2.from_pretrained(args.flux2_repo, subfolder="vae", dtype=amp_dtype, token=args.hf_token).to(device).eval()
    bn_mean = vae.bn.running_mean.to(device=device, dtype=torch.float32).view(1, 128, 1, 1)
    bn_std = torch.sqrt(vae.bn.running_var.to(device=device, dtype=torch.float32).view(1, 128, 1, 1) + float(vae.config.batch_norm_eps))

    z32 = unpatchify_flux2_latents(z * bn_std + bn_mean).to(amp_dtype)
    img = (vae.decode(z32).sample.float() / 2.0 + 0.5).clamp(0.0, 1.0)[0]
    arr = (img.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype("uint8")
    Image.fromarray(arr).save(args.out)
    print(f"[done] Saved {args.width}x{args.height} image to {args.out}")


if __name__ == "__main__":
    main()
