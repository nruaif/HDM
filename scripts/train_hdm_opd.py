"""
On-Policy Distillation (OPD) Trainer: Anima Teacher -> HDM-340M Student (48GB VRAM friendly).

Implements Option 1 (On-Policy DAgger / SDEdit Distillation):
  1. Sample a pool of prompts + original aspect ratios from `nyanko-devs/danbooru2026` metadata
     and snap each prompt to its closest 64-divisible area-preserving aspect-ratio bucket.
  2. Student Rollout (no grad): HDM-340M generates its own image `x_stu` at `(W, H)` with Euler CFG.
  3. Cross-VAE Hop + On-Policy Teacher Refinement (no grad, all on GPU):
       EQ-SDXL-VAE decode -> Anima Wan 16ch VAE encode -> add partial noise at
       `strength ~ U(strength_min, strength_max)` -> Anima-Turbo (FP8, 4-8 steps, CFG=1)
       or Base Anima denoises into `x_tea` -> EQ-SDXL-VAE encode -> `z_tea`.
     Because refinement starts from HDM's own rollout, `x_tea` preserves HDM's pose/composition
     while Anima fixes HDM's actual on-policy errors (anatomy, faces, lighting, tag adherence).
  4. Student Update: Train HDM-340M with Rectified Flow MSE on the freshly refined on-policy
     targets `z_tea` (with longest-padded Qwen3 embeddings, CFG dropout, and muP CautiousAdamW).

VRAM budget (~11-13 GB static on 48GB GPU, leaving 35+ GB for rollouts & training):
  - HDM-340M FP32 weights + CautiousAdamW states + grads: ~5.4 GB
  - HDM Qwen3-0.6B (BF16) + EQ-SDXL-VAE (BF16): ~1.4 GB
  - Anima-Turbo 2B DiT (FP8) + Anima Qwen3/Adapter + Wan 16ch VAE: ~4.0 GB
  (Optional `--offload_teacher` moves Anima transformer to CPU during training for 24GB GPUs.)

Usage (512px stage from hdm-xut-340M-512px-note.safetensors):
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_XET_HIGH_PERFORMANCE=1 \
    python3 -u scripts/train_hdm_opd.py \
        --hdm_repo KBlueLeaf/HDM-xut-340M-anime \
        --init_ckpt_repo KBlueLeaf/HDM-xut-340M-anime \
        --init_ckpt_file hdm-xut-340M-512px-note.safetensors \
        --target_res 512 \
        --rollout_pool_size 32 \
        --rollout_batch_size 8 \
        --train_batch_size 8 \
        --grad_accum 4 \
        --lr 0.05 \
        --out_dir /data/outputs/hdm_opd_512 \
        --wandb_project hdm-opd \
        --wandb_run_name hdm-512-opd-anima-turbo
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import mmap
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL, DiffusionPipeline
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import get_token
from PIL import Image, ImageDraw
from safetensors.torch import load_file
from tqdm import tqdm
from transformers import AutoTokenizer, Qwen3Model

import xut.env
xut.env.TORCH_COMPILE = False
from xut.modules.axial_rope import make_axial_pos_no_cache
from xut.train_helpers import (
    ANIMA_RATING_MAP,
    COUNT_RE,
    VAL_NEG_PROMPT,
    VAL_PROMPTS,
    MultiLayerTextEncoder,
    _clean_tag_anima,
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

NEG_PROMPT_ANIMA_AESTHETIC = (
    "worst quality, low quality, artist name, blurry, jpeg artifacts, chromatic aberration, watermark"
)

# Area-preserving 64-divisible buckets (compatible with VAE f=8, patch p=2, and 4x4 TREAD)
AR_BUCKETS_BY_RES: dict[int, list[tuple[int, int]]] = {
    512: [
        (384, 704),  # ~9:16
        (448, 640),  # ~2:3
        (448, 576),  # ~3:4
        (512, 512),  # 1:1
        (576, 448),  # ~4:3
        (640, 448),  # ~3:2
        (704, 384),  # ~16:9
    ],
    768: [
        (576, 1024),
        (640, 960),
        (640, 896),
        (768, 768),
        (896, 640),
        (960, 640),
        (1024, 576),
    ],
    1024: [
        (768, 1344),
        (832, 1216),
        (896, 1152),
        (1024, 1024),
        (1152, 896),
        (1216, 832),
        (1344, 768),
    ],
}


def get_ar_buckets(target_res: int) -> list[tuple[int, int]]:
    if target_res in AR_BUCKETS_BY_RES:
        return list(AR_BUCKETS_BY_RES[target_res])
    scale = float(target_res) / 512.0
    out = []
    for w, h in AR_BUCKETS_BY_RES[512]:
        sw = max(64, int(round((w * scale) / 64.0)) * 64)
        sh = max(64, int(round((h * scale) / 64.0)) * 64)
        if (sw, sh) not in out:
            out.append((sw, sh))
    return out


def snap_to_bucket(
    orig_w: int,
    orig_h: int,
    buckets: list[tuple[int, int]],
    rng: random.Random | None = None,
    ar_jitter: float = 0.0,
) -> tuple[int, int]:
    if orig_w <= 0 or orig_h <= 0:
        return min(buckets, key=lambda bh: abs(math.log(bh[0] / bh[1])))
    log_ar = math.log(float(orig_w) / float(orig_h))
    if ar_jitter > 0.0 and rng is not None:
        log_ar += rng.uniform(-ar_jitter, ar_jitter)
    return min(buckets, key=lambda bh: abs(math.log(float(bh[0]) / float(bh[1])) - log_ar))


# ---------------------------------------------------------------------------
# 1. Danbooru2026 Prompt + Aspect-Ratio Index (Zero Image Downloads)
# ---------------------------------------------------------------------------
def format_danbooru_prompt_with_artist_at(
    char_s: str,
    copy_s: str,
    art_s: str,
    gen_s: str,
    rating: str,
    score: int,
    year: int | None,
    img_w: int = 0,
    img_h: int = 0,
    max_general_tags: int = 40,
) -> str:
    """Format Danbooru2026 row in Anima prompt order (keeping `@artist` for Anima; stripped for HDM)."""
    sections: list[str] = []
    if year:
        sections.append(f"year {year}")
        if year >= 2024:
            sections.append("newest")
        elif year >= 2021:
            sections.append("recent")
        elif year >= 2017:
            sections.append("mid")
        elif year >= 2013:
            sections.append("early")
        else:
            sections.append("old")

    if score >= 50:
        sections.extend(["masterpiece", "best quality"])
    elif score >= 15:
        sections.append("best quality")
    elif score >= 5:
        sections.append("good quality")
    elif score <= -5:
        sections.extend(["worst quality", "low quality"])

    if img_w and img_h and (max(img_w, img_h) >= 1600 or (img_w * img_h) >= 1_000_000):
        sections.append("highres")

    rat_tag = ANIMA_RATING_MAP.get((rating or "").lower())
    if rat_tag:
        sections.append(rat_tag)

    counts: list[str] = []
    gens: list[str] = []
    if gen_s:
        for t in gen_s.split():
            if not t:
                continue
            (counts if COUNT_RE.match(t) else gens).append(_clean_tag_anima(t))

    sections.extend(counts)
    if char_s:
        sections.extend(_clean_tag_anima(t) for t in char_s.split() if t)
    if copy_s:
        sections.extend(_clean_tag_anima(t) for t in copy_s.split() if t)
    if art_s:
        sections.extend(f"@{_clean_tag_anima(t)}" for t in art_s.split() if t)
    sections.extend(gens[:max_general_tags])
    return ", ".join(sections)


class DanbooruPromptARIndex:
    """Memory-mapped Danbooru2026 `(prompt, orig_w, orig_h)` sampler built from metadata parquet."""

    INDEX_VERSION = 1

    def __init__(self, index_dir: Path):
        self.index_dir = Path(index_dir)
        self.offsets = np.load(self.index_dir / "offsets.npy", mmap_mode="r")
        self.wh = np.load(self.index_dir / "wh.npy", mmap_mode="r")
        self._blob_file = open(self.index_dir / "captions.bin", "rb")
        self._blob = mmap.mmap(self._blob_file.fileno(), 0, access=mmap.ACCESS_READ)
        self._n = int(self.wh.shape[0])

    def __len__(self) -> int:
        return self._n

    def get_row(self, idx: int) -> tuple[str, int, int]:
        s = int(self.offsets[idx])
        e = int(self.offsets[idx + 1])
        cap = self._blob[s:e].decode("utf-8")
        w, h = int(self.wh[idx, 0]), int(self.wh[idx, 1])
        return cap, w, h

    def sample_bucketed_pool(
        self,
        pool_size: int,
        buckets: list[tuple[int, int]],
        rng: random.Random,
        ar_jitter: float = 0.0,
    ) -> dict[tuple[int, int], list[str]]:
        grouped: dict[tuple[int, int], list[str]] = defaultdict(list)
        for _ in range(pool_size):
            idx = rng.randrange(self._n)
            cap, ow, oh = self.get_row(idx)
            bkt = snap_to_bucket(ow, oh, buckets, rng=rng, ar_jitter=ar_jitter)
            grouped[bkt].append(cap)
        return grouped

    def close(self):
        for attr in ("offsets", "wh"):
            arr = getattr(self, attr, None)
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
        try:
            self._blob.close()
        except Exception:
            pass
        try:
            self._blob_file.close()
        except Exception:
            pass

    @classmethod
    def load_or_build(
        cls,
        index_dir: Path,
        danbooru_repo: str = "nyanko-devs/danbooru2026",
        meta_parquet: str = "",
        rating_filter: str = "",
        min_score: int = 10,
        min_year: int = 0,
        hf_token: str | None = None,
    ) -> "DanbooruPromptARIndex":
        index_dir = Path(index_dir)
        expected_meta = {
            "version": cls.INDEX_VERSION,
            "repo": danbooru_repo,
            "rating_filter": rating_filter,
            "min_score": int(min_score),
            "min_year": int(min_year),
        }
        meta_path = index_dir / "index_meta.json"
        if (
            meta_path.exists()
            and (index_dir / "offsets.npy").exists()
            and (index_dir / "wh.npy").exists()
            and (index_dir / "captions.bin").exists()
        ):
            try:
                saved = json.loads(meta_path.read_text(encoding="utf-8"))
                if all(saved.get(k) == v for k, v in expected_meta.items()):
                    idx = cls(index_dir)
                    print(f"[danbooru-opd] Loaded cached prompt+AR index ({len(idx):,} prompts) from {index_dir}", flush=True)
                    return idx
            except Exception:
                pass

        import pyarrow.parquet as pq

        if meta_parquet and Path(meta_parquet).is_file():
            pq_path = meta_parquet
        else:
            print(f"[danbooru-opd] Downloading metadata/posts-snapshot.parquet from {danbooru_repo}...", flush=True)
            pq_path = hf_hub_download(
                repo_id=danbooru_repo,
                filename="metadata/posts-snapshot.parquet",
                repo_type="dataset",
                token=hf_token,
            )

        allowed_ratings = {r.strip().lower() for r in rating_filter.split(",") if r.strip()} if rating_filter else set()
        pf = pq.ParquetFile(pq_path)
        avail = set(pf.schema_arrow.names)
        cols = [
            c for c in (
                "created_at", "rating", "score", "image_width", "image_height",
                "tag_string_artist", "tag_string_character", "tag_string_copyright", "tag_string_general",
            )
            if c in avail
        ]

        t0 = time.time()
        index_dir.mkdir(parents=True, exist_ok=True)
        blob_tmp = index_dir / "captions.bin.tmp"
        wh_chunks: list[np.ndarray] = []
        len_chunks: list[np.ndarray] = []

        with open(blob_tmp, "wb") as bf:
            for rg in tqdm(range(pf.num_row_groups), desc="Indexing Danbooru2026 prompts+AR"):
                tbl = pf.read_row_group(rg, columns=cols)
                n_rg = tbl.num_rows
                ratings = tbl["rating"].to_pylist() if "rating" in avail else [""] * n_rg
                scores = tbl["score"].to_pylist() if "score" in avail else [0] * n_rg
                widths = tbl["image_width"].to_pylist() if "image_width" in avail else [0] * n_rg
                heights = tbl["image_height"].to_pylist() if "image_height" in avail else [0] * n_rg
                arts = tbl["tag_string_artist"].to_pylist() if "tag_string_artist" in avail else [""] * n_rg
                chars = tbl["tag_string_character"].to_pylist() if "tag_string_character" in avail else [""] * n_rg
                copys = tbl["tag_string_copyright"].to_pylist() if "tag_string_copyright" in avail else [""] * n_rg
                gens = tbl["tag_string_general"].to_pylist() if "tag_string_general" in avail else [""] * n_rg
                createds = tbl["created_at"].to_pylist() if "created_at" in avail else [None] * n_rg

                rg_wh: list[tuple[int, int]] = []
                rg_lens: list[int] = []
                chunks_b = bytearray()

                for rat, sc, iw, ih, art, ch, cp, gn, cr in zip(
                    ratings, scores, widths, heights, arts, chars, copys, gens, createds
                ):
                    rat_l = (rat or "").lower()
                    if allowed_ratings and rat_l not in allowed_ratings:
                        continue
                    sc_i = int(sc) if sc is not None else 0
                    if sc_i < min_score:
                        continue
                    iw_i = int(iw) if iw else 0
                    ih_i = int(ih) if ih else 0
                    if iw_i < 256 or ih_i < 256:
                        continue
                    yr = None
                    if cr is not None:
                        if hasattr(cr, "year"):
                            yr = int(cr.year)
                        else:
                            s_cr = str(cr)
                            if len(s_cr) >= 4 and s_cr[:4].isdigit():
                                yr = int(s_cr[:4])
                    if min_year > 0 and (yr is None or yr < min_year):
                        continue
                    cap = format_danbooru_prompt_with_artist_at(
                        char_s=ch or "",
                        copy_s=cp or "",
                        art_s=art or "",
                        gen_s=gn or "",
                        rating=rat_l,
                        score=sc_i,
                        year=yr,
                        img_w=iw_i,
                        img_h=ih_i,
                    )
                    if not cap:
                        continue
                    b = cap.encode("utf-8")
                    chunks_b.extend(b)
                    rg_wh.append((min(65535, iw_i), min(65535, ih_i)))
                    rg_lens.append(len(b))

                if rg_wh:
                    bf.write(chunks_b)
                    wh_chunks.append(np.asarray(rg_wh, dtype=np.uint16))
                    len_chunks.append(np.asarray(rg_lens, dtype=np.uint32))

        if not wh_chunks:
            raise RuntimeError("No Danbooru2026 rows matched the prompt index filters.")

        wh_all = np.concatenate(wh_chunks, axis=0)
        lens_all = np.concatenate(len_chunks, axis=0)
        offsets = np.empty(len(lens_all) + 1, dtype=np.uint64)
        offsets[0] = 0
        np.cumsum(lens_all, dtype=np.uint64, out=offsets[1:])

        off_tmp = index_dir / "offsets.npy.tmp"
        wh_tmp = index_dir / "wh.npy.tmp"
        with open(off_tmp, "wb") as f:
            np.save(f, offsets)
        with open(wh_tmp, "wb") as f:
            np.save(f, wh_all)
        os.replace(blob_tmp, index_dir / "captions.bin")
        os.replace(off_tmp, index_dir / "offsets.npy")
        os.replace(wh_tmp, index_dir / "wh.npy")

        meta = dict(expected_meta)
        meta["count"] = int(len(lens_all))
        meta_tmp = index_dir / "index_meta.json.tmp"
        meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(meta_tmp, meta_path)

        print(
            f"[danbooru-opd] Built prompt+AR index ({len(lens_all):,} prompts) in {time.time() - t0:.1f}s -> {index_dir}",
            flush=True,
        )
        return cls(index_dir)


# ---------------------------------------------------------------------------
# 2. Anima Teacher Refiner (Cross-VAE GPU-Direct SDEdit)
# ---------------------------------------------------------------------------
def _convert_anima_comfy_transformer_sd(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    from diffusers.loaders.single_file_utils import convert_cosmos_transformer_checkpoint_to_diffusers

    stripped = {
        (k[len("model.diffusion_model.") :] if k.startswith("model.diffusion_model.") else k): v
        for k, v in raw_sd.items()
    }
    converted = convert_cosmos_transformer_checkpoint_to_diffusers(stripped)
    return {
        (k[len("model.diffusion_model.") :] if k.startswith("model.diffusion_model.") else k): v
        for k, v in converted.items()
    }


class AnimaTeacherRefiner:
    """
    Frozen Anima teacher (Turbo v1.1 or Base Aesthetic) that performs GPU-direct SDEdit refinement:
      EQ-SDXL pixel tensor `[-1, 1]` -> Wan 16ch VAE encode -> partial noise at `sigma_start`
      -> Anima Euler denoising -> Wan 16ch VAE decode -> refined pixel tensor `[-1, 1]`.
    """

    def __init__(
        self,
        variant: str = "turbo",
        device: torch.device = torch.device("cuda"),
        dtype: torch.dtype = torch.bfloat16,
        use_fp8: bool = True,
        compile_blocks: bool = False,
        offload_to_cpu: bool = False,
        hf_token: str | None = None,
    ):
        self.variant = variant
        self.device = device
        self.dtype = dtype
        self.offload_to_cpu = offload_to_cpu

        print(f"[teacher] Loading Anima ({variant})...", flush=True)
        pipe = DiffusionPipeline.from_pretrained(
            "CalamitousFelicitousness/Anima-1.0-Aesthetic-Diffusers",
            custom_pipeline="CalamitousFelicitousness/Anima-1.0-Aesthetic-Diffusers",
            trust_remote_code=True,
            dtype=dtype,
            token=hf_token,
        )
        if variant == "turbo":
            ckpt = hf_hub_download(
                "circlestone-labs/Anima",
                "split_files/diffusion_models/anima-turbo-v1.1.safetensors",
                token=hf_token,
            )
            raw_sd = load_file(ckpt, device="cpu")
            adapter_sd, trns_raw = {}, {}
            for k, v in raw_sd.items():
                clean = k[len("model.diffusion_model.") :] if k.startswith("model.diffusion_model.") else k
                if clean.startswith("llm_adapter."):
                    adapter_sd[clean[len("llm_adapter.") :]] = v
                else:
                    trns_raw[k] = v
            pipe.llm_adapter.load_state_dict(adapter_sd, strict=False)
            pipe.transformer.load_state_dict(_convert_anima_comfy_transformer_sd(trns_raw), strict=False)
            del raw_sd, adapter_sd, trns_raw
            gc.collect()

        pipe.to(device, dtype=dtype)
        if hasattr(pipe, "set_progress_bar_config"):
            pipe.set_progress_bar_config(disable=True)

        # Freeze all teacher modules
        for mod in (pipe.transformer, pipe.text_encoder, pipe.llm_adapter, pipe.vae):
            mod.eval()
            mod.requires_grad_(False)

        if use_fp8 and device.type == "cuda":
            try:
                from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, quantize_

                quantize_(pipe.transformer, Float8DynamicActivationFloat8WeightConfig())
                print("[teacher] Enabled FP8 dynamic quantization on Anima transformer.", flush=True)
            except Exception as exc:
                print(f"[teacher] Skipping FP8 quantization ({exc}); staying in {dtype}.", flush=True)

        if compile_blocks and device.type == "cuda":
            for i, blk in enumerate(pipe.transformer.transformer_blocks):
                pipe.transformer.transformer_blocks[i] = torch.compile(blk, mode="default", dynamic=True)
            print("[teacher] Compiled Anima transformer blocks.", flush=True)

        self.pipe = pipe
        z_dim = int(pipe.vae.config.z_dim)
        self.latents_mean = torch.tensor(pipe.vae.config.latents_mean, device=device, dtype=torch.float32).view(
            1, z_dim, 1, 1, 1
        )
        self.latents_std = torch.tensor(pipe.vae.config.latents_std, device=device, dtype=torch.float32).view(
            1, z_dim, 1, 1, 1
        )

        if self.offload_to_cpu:
            self.to_cpu()

    def to_gpu(self):
        if self.offload_to_cpu:
            self.pipe.transformer.to(self.device)
            self.pipe.text_encoder.to(self.device)
            self.pipe.llm_adapter.to(self.device)
            self.pipe.vae.to(self.device)

    def to_cpu(self):
        if self.offload_to_cpu:
            self.pipe.transformer.to("cpu")
            self.pipe.text_encoder.to("cpu")
            self.pipe.llm_adapter.to("cpu")
            self.pipe.vae.to("cpu")
            torch.cuda.empty_cache()

    @torch.no_grad()
    def refine_batch(
        self,
        imgs_m11: torch.Tensor,
        prompts: list[str],
        strength: float,
        num_steps: int = 8,
        cfg_scale: float = 1.0,
        neg_prompt: str = NEG_PROMPT_ANIMA_AESTHETIC,
        vae_chunk: int = 4,
    ) -> tuple[torch.Tensor, float]:
        """
        SDEdit refinement of student images `imgs_m11` (`[B, 3, H, W]` in `[-1, 1]` on GPU).
        Returns `(refined_m11, actual_sigma_start)`.
        """
        pipe = self.pipe
        device = self.device
        b, _, h, w = imgs_m11.shape
        transformer_dtype = self.dtype
        do_cfg = cfg_scale > 1.0

        # 1. Encode student pixels -> Anima Wan 16ch normalized latent `[B, 16, 1, H/8, W/8]` FP32
        x_5d = imgs_m11.clamp(-1.0, 1.0).unsqueeze(2).to(device=device, dtype=pipe.vae.dtype)
        z_chunks = []
        for i in range(0, b, vae_chunk):
            z_raw = pipe.vae.encode(x_5d[i : i + vae_chunk]).latent_dist.mode().float()
            z_chunks.append(z_raw)
        z0 = (torch.cat(z_chunks, dim=0) - self.latents_mean) / self.latents_std

        # 2. Encode prompts via Anima Qwen3 + LLM adapter
        prompt_embeds, neg_embeds = pipe.encode_prompt(
            prompt=prompts,
            negative_prompt=[neg_prompt] * b if do_cfg else None,
            do_classifier_free_guidance=do_cfg,
            device=device,
            dtype=transformer_dtype,
        )

        # 3. Build descending sigma schedule & find SDEdit start index
        pipe.scheduler.set_timesteps(num_steps, device=device)
        sigmas = pipe.scheduler.sigmas.to(device=device, dtype=torch.float32)  # len = num_steps + 1, ends at 0.0
        n_sched = len(sigmas) - 1
        # Pick index whose sigma is closest to `strength`, ensuring at least 2 denoising steps
        s_clamped = max(0.05, min(0.99, float(strength)))
        diffs = (sigmas[:-1] - s_clamped).abs()
        start_idx = int(torch.argmin(diffs).item())
        start_idx = min(start_idx, max(0, n_sched - 2))
        sigma_start = float(sigmas[start_idx].item())

        # 4. Partial flow-matching noising: z_t = (1 - sigma) * z0 + sigma * eps
        eps = torch.randn_like(z0)
        latents = (1.0 - sigma_start) * z0 + sigma_start * eps
        padding_mask = latents.new_zeros(1, 1, h, w, dtype=transformer_dtype)

        # 5. CONST preconditioning Euler loop from start_idx -> end
        for i in range(start_idx, n_sched):
            sigma = sigmas[i]
            sigma_next = sigmas[i + 1]
            timestep = sigma.expand(b).to(transformer_dtype)
            latent_in = latents.to(transformer_dtype)

            vel = pipe.transformer(
                hidden_states=latent_in,
                timestep=timestep,
                encoder_hidden_states=prompt_embeds,
                padding_mask=padding_mask,
                return_dict=False,
            )[0].float()

            if do_cfg:
                vel_u = pipe.transformer(
                    hidden_states=latent_in,
                    timestep=timestep,
                    encoder_hidden_states=neg_embeds,
                    padding_mask=padding_mask,
                    return_dict=False,
                )[0].float()
                vel = vel_u + cfg_scale * (vel - vel_u)

            latents = latents + (sigma_next - sigma) * vel

        # 6. Decode refined Anima latents -> `[-1, 1]` `[B, 3, H, W]` directly on GPU
        latents_denorm = (latents * self.latents_std + self.latents_mean).to(pipe.vae.dtype)
        dec_chunks = []
        for i in range(0, b, vae_chunk):
            vid = pipe.vae.decode(latents_denorm[i : i + vae_chunk], return_dict=False)[0]
            dec_chunks.append(vid[:, :, 0].float())
        refined_m11 = torch.cat(dec_chunks, dim=0).clamp(-1.0, 1.0)
        return refined_m11, sigma_start


# ---------------------------------------------------------------------------
# 3. HDM-340M Text Encoding, VAE Bridge, Rollout & Validation Helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def encode_hdm_text(
    text_encoder: nn.Module,
    tokenizer,
    texts: list[str],
    device: torch.device,
    amp_dtype: torch.dtype,
    max_len: int = 256,
) -> torch.Tensor:
    """Longest-padded (multiple of 8) Qwen3 encoding with explicit zeroing of pad & empty rows."""
    tok = tokenizer(
        texts,
        padding="longest",
        pad_to_multiple_of=8,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    input_ids = tok.input_ids.to(device, non_blocking=True)
    attn_mask = tok.attention_mask.to(device, non_blocking=True)
    if input_ids.shape[1] == 0:
        out_dim = int(text_encoder.qwen.config.hidden_size) * len(text_encoder.layers)
        return torch.zeros((len(texts), 8, out_dim), device=device, dtype=amp_dtype)
    is_empty = torch.tensor([not t.strip() for t in texts], device=device, dtype=torch.bool)
    qwen_mask = attn_mask.clone()
    if is_empty.any():
        qwen_mask[is_empty, 0] = 1
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        emb = text_encoder(input_ids, qwen_mask)
    emb = emb.to(amp_dtype)
    emb = emb * attn_mask.unsqueeze(-1).to(amp_dtype)
    if is_empty.any():
        emb[is_empty] = 0
    return emb


@torch.no_grad()
def decode_eq_sdxl_to_m11(
    vae: AutoencoderKL,
    latents: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    chunk: int = 4,
) -> torch.Tensor:
    """Normalized EQ-SDXL `[B, 4, H/8, W/8]` -> GPU pixel tensor `[B, 3, H, W]` in `[-1, 1]`."""
    z = (latents.float() * std.float() + mean.float()).to(vae.dtype)
    outs = [vae.decode(z[i : i + chunk]).sample.float() for i in range(0, z.shape[0], chunk)]
    return torch.cat(outs, dim=0).clamp(-1.0, 1.0)


@torch.no_grad()
def encode_eq_sdxl_from_m11(
    vae: AutoencoderKL,
    imgs_m11: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    chunk: int = 4,
    sample_mode: str = "mode",
) -> torch.Tensor:
    """GPU pixel tensor `[B, 3, H, W]` in `[-1, 1]` -> normalized EQ-SDXL `[B, 4, H/8, W/8]` FP32."""
    x = imgs_m11.clamp(-1.0, 1.0).to(vae.dtype)
    outs = []
    for i in range(0, x.shape[0], chunk):
        dist = vae.encode(x[i : i + chunk]).latent_dist
        z = dist.sample() if sample_mode == "sample" else dist.mode()
        outs.append(z.float())
    return (torch.cat(outs, dim=0) - mean.float()) / std.float()


def m11_to_pil(imgs_m11: torch.Tensor) -> list[Image.Image]:
    arr = ((imgs_m11.float() * 0.5 + 0.5).clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype("uint8")
    return [Image.fromarray(a) for a in arr]


@torch.no_grad()
def hdm_euler_cfg_sample(
    model: XUDiT,
    z: torch.Tensor,
    pos_emb: torch.Tensor,
    neg_emb: torch.Tensor,
    pos_map: torch.Tensor,
    log_ar: torch.Tensor,
    num_steps: int,
    cfg_scale: float,
    tread_gamma2: float,
    amp_dtype: torch.dtype,
    sde_noise_scale: float = 0.0,
    record_traj_range: tuple[float, float] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, list[tuple[float, torch.Tensor]]]:
    device = z.device
    b = z.shape[0]
    x = z.float().clone()
    dt = 1.0 / float(num_steps)
    t_val = 1.0
    traj_snaps: list[tuple[float, torch.Tensor]] = []
    for step_i in range(num_steps):
        if record_traj_range is not None:
            t_lo, t_hi = record_traj_range
            if t_lo <= t_val <= t_hi:
                traj_snaps.append((float(t_val), x.to(torch.float16).cpu()))
        t = torch.full((b,), t_val, device=device, dtype=amp_dtype)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            cond = model(
                x.to(amp_dtype), t, ctx=pos_emb, pos_map=pos_map, addon_info=log_ar, tread_rate=0.0
            ).float()
            if cfg_scale != 1.0:
                uncond = model(
                    x.to(amp_dtype), t, ctx=neg_emb, pos_map=pos_map, addon_info=log_ar, tread_rate=tread_gamma2
                ).float()
                vel = uncond + cfg_scale * (cond - uncond)
            else:
                vel = cond
        t_next = max(0.0, t_val - dt)
        if sde_noise_scale > 0.0 and t_next > 1e-4 and step_i < num_steps - 1:
            # Marginal-preserving reverse Flow-Matching SDE (t: 1 -> 0):
            # eps_hat = x + (1 - t) * vel, score = -eps_hat / t
            # dx = -(vel + (g^2 / (2t)) * eps_hat) dt + g * sqrt(dt) * xi
            g_t = float(sde_noise_scale) * min(2.0, math.sqrt(t_val / max(1.0 - t_val, 0.05)))
            eps_hat = x + (1.0 - t_val) * vel
            drift = vel + (0.5 * g_t * g_t / max(t_val, 1e-4)) * eps_hat
            x = x - dt * drift + (g_t * math.sqrt(dt)) * torch.randn_like(x)
        else:
            x = x - dt * vel
        t_val = t_next
    if record_traj_range is not None:
        return x, traj_snaps
    return x


def save_pair_comparison(
    stu_imgs: list[Image.Image],
    tea_imgs: list[Image.Image],
    sigma_start: float,
    dst: Path,
    max_pairs: int = 4,
):
    n = min(max_pairs, len(stu_imgs), len(tea_imgs))
    if n == 0:
        return
    w, h = stu_imgs[0].size
    hdr_h = 26
    canvas = Image.new("RGB", (w * 2, hdr_h + h * n), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 6), "Student HDM Rollout", fill=(240, 240, 245))
    draw.text((w + 10, 6), f"Anima Refined (sigma={sigma_start:.2f})", fill=(240, 240, 245))
    for i in range(n):
        canvas.paste(stu_imgs[i], (0, hdr_h + i * h))
        canvas.paste(tea_imgs[i], (w, hdr_h + i * h))
    canvas.save(dst, "JPEG", quality=88, optimize=True)


@torch.no_grad()
def run_validation(
    model: XUDiT,
    text_encoder: nn.Module,
    tokenizer,
    vae: AutoencoderKL,
    mean: torch.Tensor,
    std: torch.Tensor,
    out_dir: Path,
    step: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    prompts: list[str],
    resolution: int = 512,
    num_steps: int = 24,
    cfg_scale: float = 4.5,
    tread_gamma2: float = 0.0,
    seed: int = 42,
) -> Path:
    was_training = model.training
    model.eval()

    n = len(prompts)
    pos_emb = encode_hdm_text(text_encoder, tokenizer, prompts, device, amp_dtype)
    neg_emb = encode_hdm_text(text_encoder, tokenizer, [VAL_NEG_PROMPT] * n, device, amp_dtype)

    g = torch.Generator(device=device).manual_seed(seed)
    z = torch.randn((n, 4, resolution // 8, resolution // 8), generator=g, device=device, dtype=torch.float32)
    pos_sq = make_axial_pos_no_cache(resolution // 16, resolution // 16, device=device, dtype=amp_dtype)[None].expand(n, -1, -1)
    ar_sq = torch.zeros((n,), device=device, dtype=amp_dtype)

    imgs: list[Image.Image] = []
    chunk = 4 if resolution <= 512 else 2
    for i in range(0, n, chunk):
        z_gen = hdm_euler_cfg_sample(
            model,
            z[i : i + chunk],
            pos_emb[i : i + chunk],
            neg_emb[i : i + chunk],
            pos_sq[i : i + chunk],
            ar_sq[i : i + chunk],
            num_steps=num_steps,
            cfg_scale=cfg_scale,
            tread_gamma2=tread_gamma2,
            amp_dtype=amp_dtype,
        )
        imgs.extend(decode_eq_sdxl(vae, z_gen, mean, std))

    cols = 4 if n >= 4 else n
    rows = (n + cols - 1) // cols
    grid = Image.new("RGB", (cols * resolution, rows * resolution), (16, 16, 20))
    for idx, im in enumerate(imgs):
        r, c = divmod(idx, cols)
        grid.paste(im, (c * resolution, r * resolution))

    grid_path = out_dir / f"val_step_{step:06d}_grid.jpg"
    grid.save(grid_path, "JPEG", quality=88, optimize=True)
    if was_training:
        model.train()
    return grid_path


# ---------------------------------------------------------------------------
# 4. Main On-Policy Distillation Loop
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="On-Policy Distillation: Anima -> HDM-340M (Option 1: Rollout->Refine->Train)")
    # Student HDM checkpoint & architecture
    p.add_argument("--hdm_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime")
    p.add_argument("--init_ckpt_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime")
    p.add_argument("--init_ckpt_file", type=str, default="hdm-xut-340M-512px-note.safetensors")
    p.add_argument("--init_ckpt_local", type=str, default="")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--start_step", type=int, default=0)
    p.add_argument("--mmdit_layers", type=int, default=0)
    p.add_argument("--te_layers", type=str, default="28")
    p.add_argument("--tread_grid_size", type=int, default=4)
    p.add_argument("--tread_rate", type=float, default=0.5, help="TREAD dropout rate during training (0.5 for 512px, 0.0 for 1024px)")

    # Teacher Anima settings
    p.add_argument("--teacher_variant", type=str, default="turbo", choices=["turbo", "aesthetic"])
    p.add_argument("--teacher_steps", type=int, default=8, help="Total Anima schedule steps (8 for turbo, 28 for aesthetic)")
    p.add_argument("--teacher_cfg", type=float, default=1.0, help="Anima CFG (1.0 for turbo, 5.0-7.0 for aesthetic)")
    p.add_argument("--strength_min", type=float, default=0.35, help="Min SDEdit noise strength for Anima refinement")
    p.add_argument("--strength_max", type=float, default=0.65, help="Max SDEdit noise strength for Anima refinement")
    p.add_argument("--no_teacher_fp8", action="store_true", help="Disable FP8 dynamic quantization on Anima transformer")
    p.add_argument("--compile_teacher", action="store_true", help="torch.compile Anima transformer blocks")
    p.add_argument("--offload_teacher", action="store_true", help="Offload Anima to CPU during training phase (for 24GB GPUs)")

    # Dataset prompt & AR sampling
    p.add_argument("--danbooru_repo", type=str, default="nyanko-devs/danbooru2026")
    p.add_argument("--danbooru_meta_parquet", type=str, default="")
    p.add_argument("--prompt_index_dir", type=str, default="/tmp/danbooru2026_opd_prompt_ar_index")
    p.add_argument("--danbooru_rating", type=str, default="", help="Optional comma-separated ratings, e.g. g,s")
    p.add_argument("--danbooru_min_score", type=int, default=10)
    p.add_argument("--danbooru_min_year", type=int, default=2018)
    p.add_argument("--target_res", type=int, default=512, help="Base area resolution (512, 768, or 1024)")
    p.add_argument("--ar_jitter", type=float, default=0.08, help="Slight random log-AR jitter around dataset AR")

    # On-Policy rollout & training schedule
    p.add_argument("--student_steps", type=int, default=20, help="Student rollout steps")
    p.add_argument("--student_cfg", type=float, default=4.5, help="Student rollout CFG scale")
    p.add_argument("--student_tread_gamma2", type=float, default=0.0)
    p.add_argument("--sde_noise_scale", type=float, default=0.15, help="Flow-OPD reverse-SDE exploration scale (0.0 = pure ODE)")
    p.add_argument("--opd_trajectory_ratio", type=float, default=0.5, help="Fraction of training batch supervised on exact visited student states x_t")
    p.add_argument("--opd_traj_tmin", type=float, default=0.40, help="Min timestep t for exact-state implied velocity (x_t - z0_tea)/t")
    p.add_argument("--opd_traj_tmax", type=float, default=0.95, help="Max timestep t for exact-state implied velocity (x_t - z0_tea)/t")
    p.add_argument("--mar_weight", type=float, default=0.05, help="Manifold Anchor Regularization weight against frozen base HDM (0.0 disables)")
    p.add_argument("--rollout_pool_size", type=int, default=32, help="Prompts rolled out + refined per OPD cycle")
    p.add_argument("--rollout_batch_size", type=int, default=8, help="Batch size for student rollout & Anima refine")
    p.add_argument("--train_batch_size", type=int, default=8, help="Microbatch size during HDM training phase")
    p.add_argument("--grad_accum", type=int, default=4, help="Gradient accumulation steps per optimizer update")
    p.add_argument("--train_epochs_per_cycle", type=int, default=2, help="Training passes over each refined OPD pool")
    p.add_argument("--max_steps", type=int, default=100000)

    # Optimization & regularization
    p.add_argument("--lr", type=float, default=0.05, help="muP base LR (e.g. 0.05 for 512px OPD, 0.01-0.02 for 1024px)")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--cfg_drop", type=float, default=0.1)
    p.add_argument("--tag_dropout", type=float, default=0.1)
    p.add_argument("--no_tag_shuffle", action="store_true")
    p.add_argument("--grad_ckpt", action="store_true", default=True)
    p.add_argument("--no_grad_ckpt", action="store_true")
    p.add_argument("--vae_chunk", type=int, default=4)

    # Logging, validation & checkpointing
    p.add_argument("--out_dir", type=str, default="/data/outputs/hdm_opd")
    p.add_argument("--val_prompts_file", type=str, default="")
    p.add_argument("--val_num_prompts", type=int, default=12)
    p.add_argument("--val_steps", type=int, default=24)
    p.add_argument("--val_cfg", type=float, default=4.5)
    p.add_argument("--val_every_minutes", type=float, default=30.0)
    p.add_argument("--val_step0", action="store_true")
    p.add_argument("--pair_log_every_cycles", type=int, default=0, help="If >0, save Student-vs-Teacher pair image every N cycles")
    p.add_argument("--pair_log_every_minutes", type=float, default=30.0, help="Save Student-vs-Teacher pair image every N minutes (when --pair_log_every_cycles 0)")
    p.add_argument("--save_every_minutes", type=float, default=60.0)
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

    # 1. Build/load Danbooru2026 prompt + AR index
    prompt_index = DanbooruPromptARIndex.load_or_build(
        index_dir=Path(args.prompt_index_dir),
        danbooru_repo=args.danbooru_repo,
        meta_parquet=args.danbooru_meta_parquet,
        rating_filter=args.danbooru_rating,
        min_score=args.danbooru_min_score,
        min_year=args.danbooru_min_year,
        hf_token=hf_token,
    )
    buckets = get_ar_buckets(args.target_res)
    print(f"[opd] Target res={args.target_res}, AR buckets={buckets}", flush=True)

    # 2. Load HDM Qwen3-0.6B Text Encoder + EQ-SDXL-VAE
    print(f"[student] Loading Qwen3 TE & EQ-SDXL-VAE from {args.hdm_repo}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.hdm_repo, subfolder="tokenizer", token=hf_token)
    qwen_raw = Qwen3Model.from_pretrained(
        args.hdm_repo, subfolder="text_encoder", dtype=amp_dtype, token=hf_token
    ).to(device)
    qwen_raw.eval().requires_grad_(False)
    te_layers = parse_te_layers(args.te_layers, int(qwen_raw.config.num_hidden_layers))
    text_encoder = MultiLayerTextEncoder(qwen_raw, te_layers).to(device).eval()

    eq_vae = AutoencoderKL.from_pretrained(
        args.hdm_repo, subfolder="vae", dtype=amp_dtype, token=hf_token
    ).to(device)
    eq_vae.eval().requires_grad_(False)
    eq_mean, eq_std = get_eq_sdxl_stats(eq_vae, device, amp_dtype)

    # 3. Load HDM-340M student (+ optional frozen BF16 Manifold Anchor model for MAR)
    init_local = args.init_ckpt_local
    if not init_local and args.init_ckpt_repo and args.init_ckpt_file:
        init_local = hf_hub_download(args.init_ckpt_repo, args.init_ckpt_file, token=hf_token)
    use_grad_ckpt = args.grad_ckpt and not args.no_grad_ckpt
    model = load_hdm_eqsdxl(
        hdm_repo=args.hdm_repo,
        device=device,
        grad_ckpt=use_grad_ckpt,
        resume_path=args.resume,
        init_ckpt_local="" if args.resume else init_local,
        hf_token=hf_token,
        mmdit_layers=args.mmdit_layers,
        te_layers=te_layers,
        te_num_hidden_layers=int(qwen_raw.config.num_hidden_layers),
        tread_grid_size=args.tread_grid_size,
        tread_rate=args.tread_rate,
    )
    anchor_model: XUDiT | None = None
    if args.mar_weight > 0.0:
        print(f"[mar] Loading frozen {amp_dtype} base HDM anchor (mar_weight={args.mar_weight})...", flush=True)
        anchor_model = load_hdm_eqsdxl(
            hdm_repo=args.hdm_repo,
            device=device,
            grad_ckpt=False,
            resume_path="",
            init_ckpt_local=init_local,
            hf_token=hf_token,
            mmdit_layers=args.mmdit_layers,
            te_layers=te_layers,
            te_num_hidden_layers=int(qwen_raw.config.num_hidden_layers),
            tread_grid_size=args.tread_grid_size,
            tread_rate=0.0,
        ).to(device=device, dtype=amp_dtype)
        anchor_model.eval().requires_grad_(False)
    optimizer = build_mup_optimizer(
        model, base_lr=args.lr, weight_decay=args.weight_decay, use_cuda=(device.type == "cuda")
    )

    # 4. Load Anima Teacher Refiner
    teacher = AnimaTeacherRefiner(
        variant=args.teacher_variant,
        device=device,
        dtype=amp_dtype,
        use_fp8=(not args.no_teacher_fp8),
        compile_blocks=args.compile_teacher,
        offload_to_cpu=args.offload_teacher,
        hf_token=hf_token,
    )

    if device.type == "cuda":
        alloc_gb = torch.cuda.memory_allocated(device) / (1024**3)
        print(f"[vram] Static resident VRAM after loading Student + Teacher: {alloc_gb:.2f} GB", flush=True)

    # Optional W&B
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
    save_dtype_map = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}
    save_dtype = save_dtype_map[args.save_dtype]

    global_step = int(args.start_step)
    cycle_idx = 0
    last_val_t = time.time()
    last_pair_t = 0.0
    last_save_t = time.time()

    def _save_ckpt(tag: str):
        sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        atomic_save_safetensors(sd_cpu, out_dir / "hdm_opd_latest.safetensors")
        tagged_path = out_dir / f"hdm_opd_{tag}.safetensors"
        atomic_save_safetensors(cast_state_dict_floating(sd_cpu, save_dtype), tagged_path)
        removed = prune_old_checkpoints(out_dir, args.keep_last_n, prefix="hdm_opd_")
        state = {"step": global_step, "cycle": cycle_idx, "tag": tag, "time": time.time()}
        (out_dir / "train_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"[ckpt] Saved {tagged_path.name} + hdm_opd_latest.safetensors (pruned={len(removed)})", flush=True)

    if args.val_step0:
        teacher.to_cpu()
        grid_p = run_validation(
            model, text_encoder, tokenizer, eq_vae, eq_mean, eq_std, out_dir, global_step,
            device, amp_dtype, val_prompts, resolution=args.target_res,
            num_steps=args.val_steps, cfg_scale=args.val_cfg, tread_gamma2=args.student_tread_gamma2,
            seed=args.seed,
        )
        print(f"[val] Step 0 grid -> {grid_p}", flush=True)
        if wandb_run is not None:
            import wandb
            wandb_run.log({"val/grid": wandb.Image(str(grid_p))}, step=global_step)
        last_val_t = time.time()

    # Cache pos_map per bucket `(W, H)`
    pos_cache: dict[tuple[int, int], torch.Tensor] = {}

    def _get_pos(w: int, h: int) -> torch.Tensor:
        key = (w, h)
        if key not in pos_cache:
            pos_cache[key] = make_axial_pos_no_cache(h // 16, w // 16, device=device, dtype=amp_dtype)[None]
        return pos_cache[key]

    print(f"[opd] Starting On-Policy Distillation loop at step={global_step}...", flush=True)
    while global_step < args.max_steps:
        cycle_idx += 1
        t_cycle0 = time.time()

        # ------------------------------------------------------------------
        # Phase A: Sample Danbooru prompts + ARs, Rollout Student, Refine with Anima
        # ------------------------------------------------------------------
        bucketed_prompts = prompt_index.sample_bucketed_pool(
            args.rollout_pool_size, buckets, rng=rng, ar_jitter=args.ar_jitter
        )

        model.eval()
        teacher.to_gpu()
        # Store refined latents + optional visited student trajectory states on CPU per bucket
        # Format: list of `(w, h, z_tea_cpu [N,4,H/8,W/8], traj_ts [K], traj_xs_cpu [K,N,4,H/8,W/8]|None, raw_prompts)`
        refined_pool: list[tuple[int, int, torch.Tensor, list[float], torch.Tensor | None, list[str]]] = []
        sigmas_used: list[float] = []
        logged_pair_this_cycle = False
        record_range = (
            (args.opd_traj_tmin, args.opd_traj_tmax)
            if args.opd_trajectory_ratio > 0.0
            else None
        )

        with torch.no_grad():
            for (bw, bh), raw_prompts in bucketed_prompts.items():
                z_tea_chunks: list[torch.Tensor] = []
                traj_ts_ref: list[float] = []
                traj_xs_chunks: list[torch.Tensor] = []  # each `[K, bsz, 4, H/8, W/8]` fp16 CPU
                pm_1 = _get_pos(bw, bh)
                log_ar_val = math.log(float(bw) / float(bh))

                for start in range(0, len(raw_prompts), args.rollout_batch_size):
                    b_raw = raw_prompts[start : start + args.rollout_batch_size]
                    bsz = len(b_raw)
                    # HDM uses captions without leading `@` on artist tags
                    b_hdm = [
                        normalize_anima_caption(p, tag_shuffle=False, tag_dropout=0.0)
                        for p in b_raw
                    ]
                    pos_emb = encode_hdm_text(text_encoder, tokenizer, b_hdm, device, amp_dtype)
                    neg_emb = encode_hdm_text(text_encoder, tokenizer, [VAL_NEG_PROMPT] * bsz, device, amp_dtype)
                    pm = pm_1.expand(bsz, -1, -1)
                    log_ar = torch.full((bsz,), log_ar_val, device=device, dtype=amp_dtype)

                    # 1) Student HDM rollout (optional SDE exploration + intermediate state capture)
                    z_noise = torch.randn((bsz, 4, bh // 8, bw // 8), device=device, dtype=torch.float32)
                    rollout_out = hdm_euler_cfg_sample(
                        model, z_noise, pos_emb, neg_emb, pm, log_ar,
                        num_steps=args.student_steps,
                        cfg_scale=args.student_cfg,
                        tread_gamma2=args.student_tread_gamma2,
                        amp_dtype=amp_dtype,
                        sde_noise_scale=args.sde_noise_scale,
                        record_traj_range=record_range,
                    )
                    if record_range is not None:
                        z_stu, snaps = rollout_out
                        if snaps:
                            if not traj_ts_ref:
                                traj_ts_ref = [tv for tv, _ in snaps]
                            traj_xs_chunks.append(torch.stack([xt for _, xt in snaps], dim=0))
                    else:
                        z_stu = rollout_out

                    # 2) Decode student -> GPU `[-1, 1]`
                    imgs_stu_m11 = decode_eq_sdxl_to_m11(eq_vae, z_stu, eq_mean, eq_std, chunk=args.vae_chunk)

                    # 3) On-policy Anima SDEdit refinement -> GPU `[-1, 1]`
                    strength = rng.uniform(args.strength_min, args.strength_max)
                    imgs_tea_m11, actual_sigma = teacher.refine_batch(
                        imgs_stu_m11,
                        prompts=b_raw,
                        strength=strength,
                        num_steps=args.teacher_steps,
                        cfg_scale=args.teacher_cfg,
                        vae_chunk=args.vae_chunk,
                    )
                    sigmas_used.append(actual_sigma)

                    # Optional side-by-side diagnostic pair image
                    should_log_pair = False
                    if not logged_pair_this_cycle:
                        if args.pair_log_every_cycles > 0:
                            should_log_pair = (cycle_idx == 1 or cycle_idx % args.pair_log_every_cycles == 0)
                        elif args.pair_log_every_minutes > 0:
                            should_log_pair = (last_pair_t == 0.0 or (time.time() - last_pair_t) >= args.pair_log_every_minutes * 60.0)
                    if should_log_pair:
                        pair_path = out_dir / f"opd_pair_cycle_{cycle_idx:05d}_step_{global_step:06d}.jpg"
                        save_pair_comparison(
                            m11_to_pil(imgs_stu_m11[:4]),
                            m11_to_pil(imgs_tea_m11[:4]),
                            actual_sigma,
                            pair_path,
                            max_pairs=4,
                        )
                        if wandb_run is not None:
                            import wandb
                            wandb_run.log({"opd/student_vs_teacher": wandb.Image(str(pair_path))}, step=global_step)
                        logged_pair_this_cycle = True
                        last_pair_t = time.time()

                    # 4) Re-encode refined teacher image into EQ-SDXL latent space
                    z_tea = encode_eq_sdxl_from_m11(
                        eq_vae, imgs_tea_m11, eq_mean, eq_std, chunk=args.vae_chunk, sample_mode="mode"
                    )
                    z_tea_chunks.append(z_tea.cpu())

                traj_xs_cat = torch.cat(traj_xs_chunks, dim=1) if traj_xs_chunks else None
                refined_pool.append((bw, bh, torch.cat(z_tea_chunks, dim=0), traj_ts_ref, traj_xs_cat, raw_prompts))

        teacher.to_cpu()
        t_rollout = time.time() - t_cycle0

        # ------------------------------------------------------------------
        # Phase B: Hybrid Cross-VAE Flow-OPD + MAR Training on HDM-340M
        # ------------------------------------------------------------------
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accum_cnt = 0
        accum_losses: list[float] = []
        accum_opd_losses: list[float] = []
        accum_mar_losses: list[float] = []
        cycle_losses: list[float] = []
        t_train0 = time.time()

        for _ in range(args.train_epochs_per_cycle):
            rng.shuffle(refined_pool)
            for bw, bh, z_all_cpu, traj_ts, traj_xs_cpu, raw_prompts in refined_pool:
                n_bkt = z_all_cpu.shape[0]
                order = list(range(n_bkt))
                rng.shuffle(order)
                pm_1 = _get_pos(bw, bh)
                log_ar_val = math.log(float(bw) / float(bh))
                has_traj = (traj_xs_cpu is not None) and (len(traj_ts) > 0) and (args.opd_trajectory_ratio > 0.0)

                for start in range(0, n_bkt, args.train_batch_size):
                    idxs = order[start : start + args.train_batch_size]
                    bsz = len(idxs)
                    z0 = z_all_cpu[idxs].to(device, non_blocking=True)  # FP32 `[B, 4, H/8, W/8]`

                    # Caption augmentation + CFG dropout
                    b_caps = []
                    for ii in idxs:
                        if rng.random() < args.cfg_drop:
                            b_caps.append("")
                        else:
                            b_caps.append(
                                normalize_anima_caption(
                                    raw_prompts[ii],
                                    tag_shuffle=(not args.no_tag_shuffle),
                                    tag_dropout=args.tag_dropout,
                                )
                            )
                    ctx = encode_hdm_text(text_encoder, tokenizer, b_caps, device, amp_dtype)
                    pm = pm_1.expand(bsz, -1, -1)
                    log_ar = torch.full((bsz,), log_ar_val, device=device, dtype=amp_dtype)

                    # Default branch: Unshifted Logit-Normal(0, 1) Rectified Flow on z0_tea
                    t = torch.sigmoid(torch.randn((bsz,), device=device, dtype=torch.float32)).clamp(1e-4, 1.0 - 1e-4)
                    noise = torch.randn_like(z0)
                    t_4d = t.view(bsz, 1, 1, 1)
                    zt = (1.0 - t_4d) * z0 + t_4d * noise
                    v_target = noise - z0

                    # Hybrid Cross-VAE Flow-OPD branch: exact visited student states x_{t_j}
                    # with implied teacher velocity v_target = (x_{t_j} - z0_tea) / t_j
                    if has_traj:
                        n_snaps = len(traj_ts)
                        for local_k, sample_i in enumerate(idxs):
                            if rng.random() < args.opd_trajectory_ratio:
                                snap_j = rng.randrange(n_snaps)
                                tj = float(traj_ts[snap_j])
                                x_tj = traj_xs_cpu[snap_j, sample_i].to(device=device, dtype=torch.float32)
                                zt[local_k] = x_tj
                                t[local_k] = tj
                                v_target[local_k] = (x_tj - z0[local_k]) / max(tj, 1e-4)

                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                        v_pred = model(
                            zt.to(amp_dtype),
                            t.to(amp_dtype),
                            ctx=ctx,
                            pos_map=pm,
                            addon_info=log_ar,
                            tread_rate=args.tread_rate,
                        )
                    loss_opd = F.mse_loss(v_pred.float(), v_target)
                    if anchor_model is not None and args.mar_weight > 0.0:
                        with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                            v_anchor = anchor_model(
                                zt.to(amp_dtype),
                                t.to(amp_dtype),
                                ctx=ctx,
                                pos_map=pm,
                                addon_info=log_ar,
                                tread_rate=0.0,
                            ).float()
                        loss_mar = F.mse_loss(v_pred.float(), v_anchor)
                        loss = loss_opd + args.mar_weight * loss_mar
                        mar_val = float(loss_mar.detach().item())
                    else:
                        loss = loss_opd
                        mar_val = 0.0

                    (loss / float(args.grad_accum)).backward()
                    tot_val = float(loss.detach().item())
                    opd_val = float(loss_opd.detach().item())
                    cycle_losses.append(tot_val)
                    accum_losses.append(tot_val)
                    accum_opd_losses.append(opd_val)
                    accum_mar_losses.append(mar_val)
                    accum_cnt += 1

                    if accum_cnt >= args.grad_accum:
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        accum_cnt = 0
                        global_step += 1

                        if wandb_run is not None:
                            log_dict = {
                                "train/loss": float(np.mean(accum_losses)),
                                "train/loss_opd": float(np.mean(accum_opd_losses)),
                                "train/grad_norm": float(grad_norm.item()) if torch.is_tensor(grad_norm) else float(grad_norm),
                                "opd/mean_sigma": float(np.mean(sigmas_used)) if sigmas_used else 0.0,
                            }
                            if args.mar_weight > 0.0:
                                log_dict["train/loss_mar"] = float(np.mean(accum_mar_losses))
                            wandb_run.log(log_dict, step=global_step)
                        accum_losses.clear()
                        accum_opd_losses.clear()
                        accum_mar_losses.clear()

                        if global_step >= args.max_steps:
                            break
                if global_step >= args.max_steps:
                    break
            if global_step >= args.max_steps:
                break

        # Flush any leftover accumulated grads at end of cycle
        if accum_cnt > 0 and global_step < args.max_steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accum_cnt = 0
            global_step += 1

        t_train = time.time() - t_train0
        mean_loss = float(np.mean(cycle_losses)) if cycle_losses else 0.0
        mean_sig = float(np.mean(sigmas_used)) if sigmas_used else 0.0
        peak_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
        print(
            f"[cycle {cycle_idx:04d} | step {global_step:06d}] "
            f"loss={mean_loss:.4f} | mean_sigma={mean_sig:.2f} | "
            f"rollout+refine={t_rollout:.1f}s | train={t_train:.1f}s | peak_vram={peak_gb:.2f}GB",
            flush=True,
        )

        # Periodic validation
        now = time.time()
        if args.val_every_minutes > 0 and (now - last_val_t) >= args.val_every_minutes * 60.0:
            grid_p = run_validation(
                model, text_encoder, tokenizer, eq_vae, eq_mean, eq_std, out_dir, global_step,
                device, amp_dtype, val_prompts, resolution=args.target_res,
                num_steps=args.val_steps, cfg_scale=args.val_cfg, tread_gamma2=args.student_tread_gamma2,
                seed=args.seed,
            )
            print(f"[val] Step {global_step} grid -> {grid_p}", flush=True)
            if wandb_run is not None:
                import wandb
                wandb_run.log({"val/grid": wandb.Image(str(grid_p))}, step=global_step)
            last_val_t = time.time()

        # Periodic checkpointing
        if args.save_every_minutes > 0 and (now - last_save_t) >= args.save_every_minutes * 60.0:
            _save_ckpt(f"step_{global_step:06d}")
            last_save_t = time.time()

    _save_ckpt(f"final_step_{global_step:06d}")
    prompt_index.close()
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
