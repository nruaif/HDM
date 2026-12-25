# LatentMoE-HDM (`2.90B` Total / `350.5M` Active) — Reference Implementation & Triton Kernels

Reference training, custom Triton kernel suite, and low-VRAM fast inference implementation for **LatentMoE-HDM (Kimiko-gen)** — a `2.90B`-parameter (`350.5M` active) Mixture-of-Experts Flow-Matching DiT built on the HDM framework with **FLUX.2 128ch VAE (`p=1`)** and **Qwen3-0.6B** multi-scale text conditioning.

---

## 1. Architecture Summary (Frozen Reference)

| Component | Specification |
|---|---|
| **Backbone** | `24` `LatentMoEDiTBlock` layers (all layers MoE, zero dense-only blocks) |
| **Hidden / Latent Dim** | `d = 1024`, routed expert latent bottleneck `ell = 512` (`W_down: 1024→512`, `W_up: 512→1024`) |
| **Routed Experts** | `E = 128` SwiGLU experts (`m = 576`), `top_k = 8` active per token, FP32 router + aux-loss-free bias |
| **Shared Expert** | Always-active full-width (`d = 1024`, `m_s = 512`) SwiGLU expert |
| **Input Stem** | `in_proj (128 → 1024)` + zero-init `TinyResCNN` (`1×1 → 3×3 → 3×3 → 1×1`, `hidden = 256`) |
| **Attention** | Single-stream Joint Bidirectional MHA (`16` heads, `head_dim = 64`), per-head QK-RMSNorm, 2D Axial RoPE |
| **Conditioning** | AdaLN-Single (`t` + `log_ar`) + 3-layer `Qwen/Qwen3-0.6B` (`layers 10, 19, 28`, `3072 → 1024`) |
| **VAE** | `black-forest-labs/FLUX.2-dev` 32ch VAE, `2×2` patchified + BN-normalized to `128ch` (`16×16` @ 256px, `32×32` @ 512px, `64×64` @ 1024px) |
| **Load Balancing** | Global 1,000-bin histogram Logit Quantile-Balancing (`--logit_qb`, `0.0` dead experts, `m2m ≈ 1.7`) |
| **Parameters** | **`2.90B` total / `350.5M` active** (`~5.8 GB` in BF16/FP16) |

---

## 2. Custom Triton Kernels & How to Use Them

All Triton kernels live under `src/xut/modules/` and are **enabled automatically** on CUDA/ROCm GPUs (with transparent PyTorch fallbacks on CPU).

| Module | What It Fuses | Speedup / Impact |
|---|---|---|
| [`triton_grouped_gemm.py`](src/xut/modules/triton_grouped_gemm.py) | XCD-pinned persistent grouped GEMMs (`fwd`, `dX`, `dW`), fused `w_down_exp dX + SwiGLU` backward (`triton_moe_ffn_swiglu`), wave64 permute/unpermute, `triton_hist_128` | Eliminates CPU-sync `F.grouped_mm` fallback + `~620 MB/layer` HBM traffic |
| [`triton_adaln.py`](src/xut/modules/triton_adaln.py) | 2D-grid `AdaLN-RMSNorm` + zero-copy lock-free `GatedResidual` (global + per-token Patch Forcing variants) | **`6.77×`** faster micro-kernel (`2.704 → 0.399 ms`), zero atomics |
| [`triton_attn_prep.py`](src/xut/modules/triton_attn_prep.py) | Single-pass `QKV unpack + QK-RMSNorm + 2D AxialRoPE + BHSD transpose` | Eliminates `~8` separate HBM passes per attention layer |
| [`triton_flux2_vae.py`](src/xut/modules/triton_flux2_vae.py) | Native NHWC FP16 FLUX.2 VAE Encoder (`3×3` Implicit-GEMM Conv2d + fused bias/residual + 2-pass NHWC `GroupNorm(32)+SiLU`) | **`1.96×`** faster (`340.7 img/s/GPU` @ 512px), **`6.4×`** less VRAM (`5.1 GB`), **`18.5×`** more accurate than BF16 MIOpen |
| [`triton_infer_megakernel.py`](src/xut/modules/triton_infer_megakernel.py) | Inference megakernel: pipelined `GatedResidual + Next-AdaLN`, fused `Router TopK-Sigmoid-Renorm`, weight-only `BF16/INT8/INT4` in-register dequant MoE (`gather+SwiGLU` & `down+FP32 atomic scatter`), plus 1024px 2D Sparse Attention & TeaCache | Fits **4–8 GB GPUs (RTX 3050)** (`1.98–3.25 GB` VRAM) + **`~4.5×`** less attention FLOPs at 1024px |

### Direct Python Usage of Kernels

```python
import torch
from xut.modules.latent_moe_hdm import LatentMoEConfig, LatentMoEHDM
from xut.modules.triton_flux2_vae import TritonFlux2VAEEncoder
from xut.modules.triton_infer_megakernel import FastLatentMoEInference

# 1. Training model (automatically dispatches triton_adaln, triton_attn_prep, triton_grouped_gemm on CUDA/ROCm)
cfg = LatentMoEConfig(top_k=8, use_res_cnn=True, use_logit_qb=True, tread_rate=0.5)
model = LatentMoEHDM(cfg).cuda()
model.cast_experts_dtype(torch.bfloat16)
model.compile_blocks(mode="default", dynamic=True)

# 2. Fast live-streaming FLUX.2 VAE encoder (uint8 [B, 3, H, W] -> normalized [B, 128, H//16, W//16])
fast_vae = TritonFlux2VAEEncoder.from_diffusers(hf_vae, chunk_size=24).cuda()
latents = fast_vae(uint8_images)  # FP16 compute, FP32 BN-normalized output

# 3. Fast / Low-VRAM inference wrapper (BF16, INT8, or INT4 routed experts + optional 1024px sparse attention)
runner = FastLatentMoEInference(
    model,
    quant="int8",         # "none" (~5.8 GB), "int8" (~3.25 GB), or "int4" (~1.98 GB)
    dtype=torch.bfloat16, # or torch.float16 on Turing/older GPUs
    attn_mode="sparse",   # "full" (exact) or "sparse" (2D local 3x3 super-tile + pooled global K/V)
    cache_thresh=0.12,    # TeaCache step-residual reuse (0.0 disables)
).cuda()
```

---

## 3. Training Guide

### Prerequisites
```bash
pip install torch diffusers transformers safetensors huggingface_hub pillow datasets wandb
```
On AMD ROCm (MI300X/MI325X) or multi-GPU NVIDIA nodes, set expandable allocator segments to prevent fragmentation at large batch sizes:
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

### Stage 1: 256px Pretraining (Precached FLUX.2 Latents)
```bash
torchrun --nproc_per_node=2 scripts/train_hdm_latent_moe.py \
  --cache_dir /path/to/danbooru_flux2_256_int8 \
  --output_dir ./outputs/hdm_latent_moe_3b \
  --te_layers 10,19,28 --max_txt_len 128 --use_res_cnn \
  --top_k 8 --tread_rate 0.5 --tread_start 2 --tread_end 22 \
  --logit_qb --qb_low_mult 0.8 --qb_high_mult 1.6 --qb_alpha 1.0 \
  --timestep_schedule logit_normal --ln_mean 0.0 --ln_std 1.0 --val_shift 1.0 \
  --lr_schedule constant --steps 220000 \
  --batch_size 192 --grad_accum 4 --num_workers 8 \
  --muon_lr 1e-4 --adamw_lr 1e-4 --router_lr 3e-5 \
  --normuon --normuon_beta2 0.95 --warmup_steps 2000 \
  --compile --compile_mode default --auto_resume
```

### Stage 2: 512px Live-Streaming Fine-Tuning (`TritonFlux2VAEEncoder` + ABRA Schedule)
Streams raw images directly from HuggingFace (`nyanko-devs/danbooru2026`), encodes on-the-fly with `TritonFlux2VAEEncoder` (`NHWC FP16`), and uses the ABRA 512px Logit-Normal schedule (`ln_mean=1.9, ln_std=1.0, val_shift=3.0`) + activation memory budgeting (`--act_mem_budget 0.5`):
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
torchrun --nproc_per_node=2 scripts/train_hdm_latent_moe.py \
  --stream_danbooru --danbooru_repo nyanko-devs/danbooru2026 \
  --danbooru_index_dir /path/to/danbooru2026_anima_index \
  --output_dir ./outputs/hdm_latent_moe_3b_512 \
  --te_layers 10,19,28 --max_txt_len 256 --crop_lat_size 32 --use_res_cnn \
  --top_k 8 --tread_rate 0.5 --tread_start 2 --tread_end 22 \
  --logit_qb --qb_low_mult 0.8 --qb_high_mult 1.6 --qb_alpha 1.0 \
  --timestep_schedule logit_normal --ln_mean 1.9 --ln_std 1.0 --val_shift 3.0 \
  --lr_schedule constant --steps 500000 \
  --batch_size 128 --grad_accum 4 --num_workers 8 \
  --muon_lr 7.5e-5 --adamw_lr 7.5e-5 --router_lr 2.5e-5 \
  --muon_wd 0.0 --weight_decay 0.0125 --bias_gamma 1e-3 \
  --normuon --normuon_beta2 0.95 --warmup_steps 2000 --ema_decay 0.0 \
  --compile --compile_mode default --act_mem_budget 0.5 \
  --val_every_mins 30 --save_every_mins 30 --keep_last_n 3 --auto_resume
```

### Useful Training Flags
- `--act_mem_budget 0.5`: Sets `torch._functorch.config.activation_memory_budget = 0.5` for automatic selective activation checkpointing inside `torch.compile`.
- `--grad_ckpt`: Full per-block gradient checkpointing (enables full fine-tuning on 48–80 GB GPUs).
- `--dense --num_layers 24 --hidden_dim 1792 --num_heads 28 --shared_ffn_dim 5120`: Trains a dense DiT baseline (`num_routed_experts=0`) using the exact same pipeline.

---

## 4. Fast & Low-VRAM Inference (RTX 3050 → Datacenter GPUs)

[`scripts/infer_latent_moe.py`](scripts/infer_latent_moe.py) wraps [`FastLatentMoEInference`](src/xut/modules/triton_infer_megakernel.py) for fast, low-VRAM generation. Routed experts account for `88%` (`2.55B / 2.90B`) of all weights, so weight-only INT8/INT4 quantization dramatically shrinks both VRAM and memory bandwidth on consumer GPUs:

| Preset | Quant | Offload | Peak DiT VRAM | Target Hardware |
|---|---|---|---|---|
| **Standard BF16** | `none` | off | `~6.5 GB` | 12 GB+ GPUs (RTX 3060/4070/4090/MI325X) |
| **Fast INT8 + Low-VRAM** | `int8` | `--low_vram` | **`~3.4 GB`** | **RTX 3050 8 GB / 6 GB**, RTX 4060 |
| **Ultra-Low-VRAM INT4** | `int4` | `--low_vram --seq_cfg` | **`~2.1 GB`** | **RTX 3050 4 GB Laptop** |

### CLI Examples

**1. RTX 3050 8 GB — Fast `512×512` (`INT8` Megakernel + Low-VRAM Offload):**
```bash
python scripts/infer_latent_moe.py \
  --ckpt hdm_moe_latest.safetensors \
  --fast --quant int8 --low_vram \
  --width 512 --height 512 --steps 28 --cfg 4.0 --shift 3.0 \
  --prompt "year 2025, newest, masterpiece, best quality, 1girl, silver hair, blue eyes, sunset" \
  --out out_512.png
```

**2. RTX 3050 8 GB — Fast `1024×1024` (`INT8` + 2D Block-Sparse/Pooled-Global Attention + TeaCache):**
```bash
python scripts/infer_latent_moe.py \
  --ckpt hdm_moe_latest.safetensors \
  --fast --quant int8 --low_vram \
  --width 1024 --height 1024 --steps 28 --cfg 4.0 --shift 3.0 \
  --attn_mode sparse --sparse_tile 8 --sparse_pool 4 --cache_thresh 0.12 \
  --prompt "year 2025, newest, masterpiece, best quality, 1girl, silver hair, blue eyes, sunset" \
  --out out_1024.png
```

**3. RTX 3050 4 GB Laptop (`INT4` Packed Megakernel + Sequential CFG):**
```bash
python scripts/infer_latent_moe.py \
  --ckpt hdm_moe_latest.safetensors \
  --fast --quant int4 --low_vram --seq_cfg --dtype fp16 \
  --width 512 --height 512 --steps 24 --cfg 4.0 --shift 3.0 \
  --prompt "year 2025, newest, masterpiece, best quality, 1girl, silver hair, blue eyes, sunset" \
  --out out_4gb.png
```

**4. Pure CPU Inference (No GPU Required — oneDNN Prepacked `INT8`, `~2.9 GB` RAM):**
```bash
python scripts/infer_latent_moe.py \
  --ckpt hdm_moe_latest.safetensors \
  --device cpu --fast --quant int8 --cpu_threads 12 --low_vram \
  --cfg_interval 0.15,0.85 --cache_thresh 0.12 --steps 20 \
  --width 512 --height 512 --cfg 4.0 --shift 3.0 \
  --prompt "year 2025, newest, masterpiece, best quality, 1girl, silver hair, blue eyes, sunset" \
  --out out_cpu.png
```
- Optional `--infer_top_k 4` (or `6`) further reduces active MoE routing compute on CPU (`~1.63×` per-step vs FP32, `~3.5–4×` total with `--cfg_interval` + `--cache_thresh` + cached 2D AxialRoPE).

### How 1024px Attention Reduction Works (`--attn_mode sparse`)
At `1024×1024` (`64×64 = 4,096` visual tokens + text tokens), standard self-attention is `16×` more expensive than at `512×512`. `--attn_mode sparse` applies **training-free 2D Block-Sparse + Pooled-Global Joint Attention** on middle blocks (`layers 2..21`, keeping layers `0, 1, 22, 23` full global):
- **Text queries** attend to full `[text, visual]` (`<3%` of FLOPs, 100% prompt fidelity).
- **Each `8×8` visual query tile** attends to:
  1. All text K/V tokens,
  2. Its local `3×3` super-tile neighborhood (`24×24 = 576` tokens, clamped at borders so there is **zero padding & zero `attn_mask`** — stays 100% on FlashAttention/SDPA fast path), and
  3. Globally `4×4` average-pooled visual K/V summary tokens (`256` tokens).
- Cuts visual attention FLOPs by **`4.54×`** at `1024×1024` with zero retraining. Combine with `--cache_thresh 0.12` (TeaCache adaptive residual reuse) for an additional `1.4×–1.8×` step-level speedup.

### Verified GPU Parity & 1024px Speedup (`FastLatentMoEInference`)
Measured on AMD MI325X (`B = 2` CFG batch, `BF16` compute, `128` routed experts, `top_k = 8`):

| Mode | Resolution | `mean_diff` vs Ref | `rel_l2` vs Ref | Proj. 24L Step Time |
|---|---|---:|---:|---:|
| `quant=none`, `attn=full` | `512×512` | `0.00078` | `0.00245` | — |
| `quant=int8`, `attn=full` | `512×512` | `0.00079` | `0.00245` | — |
| `quant=int4`, `attn=full` | `512×512` | `0.00093` | `0.00271` | — |
| `quant=int8`, `attn=full` | `1024×1024` | — | — | `240.0 ms` |
| `quant=int8`, `attn=sparse` | `1024×1024` | — | — | **`95.0 ms` (`2.53×` faster)** |

---

## 5. Held-Out Raw-Pixel Benchmarks (`Shio-Koube/new-dan`, DINOv2-Large)

Evaluated via [`scripts/eval_kdd_newdan.py`](scripts/eval_kdd_newdan.py) against raw held-out RGB pixels (`24` Euler steps, `facebook/dinov2-large` ViT-L/14):

| Model / Checkpoint | Res | N | KDD (↓) | FDD (↓) | PairedCos (↑) |
|---|---|---:|---:|---:|---:|
| **LatentMoE-HDM (`step 229,310`, 512px, shift=3.0)** | `512→256px` | `10,000` | **`0.2472 ± 0.0199`** | **`76.29`** | **`0.7206`** |
| LatentMoE-HDM (`step 215,340`, 256px, TinyResCNN) | `256px` | `10,000` | `0.2891 ± 0.0181` | `86.01` | `0.7111` |
| LatentMoE-HDM (`step 170,960`, 256px, pre-ResCNN) | `256px` | `10,000` | `0.2833 ± 0.0161` | `87.30` | `0.7059` |
| Official `HDM-xut-340M-512px` (`CFG=3.0`) | `512→256px` | `5,000` | `0.5124 ± 0.0315` | `191.22` | `0.6545` |
