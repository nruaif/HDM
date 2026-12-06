"""
Stage 0: HDM-340M -> FLUX.2 32ch VAE Adaptation Trainer (Conv3x3 In / Conv3x3+PixelShuffle Out).

Adapts pretrained 4ch EQ-SDXL `HDM-xut-340M` to `AutoencoderKLFlux2` (`black-forest-labs/FLUX.2-dev/vae`,
32-channel `f=8` 2D VAE with exact 128ch patchified BatchNorm stats) using:
  - `Conv3x3PatchEmbed(patch_size=2, in_channels=32, embed_dim=1024)`
  - `Conv3x3PixelShuffleUnPatch(patch_size=2, input_dim=1024, out_channel=32)` (ICNR init)

Why Stage 0 -> Stage 1 (Bridge) -> Stage 2 (4-step CFG=1 Cross-Space DMD2):
  - Stage 0 gives HDM-340M FLUX.2's razor-sharp 32ch 2D VAE reconstruction (fast 2D VAE, crisp eyes/text/lines).
  - Stage 1 trains a lightweight `Bridge` (arXiv:2606.32020) mapping `FLUX.2 32ch -> Anima Wan 16ch`.
  - Stage 2 distills Base Anima Aesthetic -> 4-step CFG=1 HDM-340M (FLUX.2 VAE) via Cross-Space DMD2.

2-Stage Adaptation Schedule inside Stage 0:
  - Stage 1 (`step < --warmup_backbone_steps`, default 500):
      Freeze 340M backbone, train ONLY `in_patch` + `out_patch` (~1.47M params, `AdamW lr=1e-3`).
  - Stage 2 (`step >= --warmup_backbone_steps`):
      Automatically unfreeze full 340M model, switch to muP CautiousAdamW (`lr=0.1` for 512px)
      with `--stage2_lr_warmup 500` linear warmup + 4x4 Stratified TREAD (`0.5`).
"""

from __future__ import annotations

import argparse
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
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import get_token
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoTokenizer, Qwen3Model

import xut.env
xut.env.TORCH_COMPILE = False
from xut.modules.axial_rope import make_axial_pos_no_cache
from xut.train_helpers import (
    POST_ID_RE,
    VAL_NEG_PROMPT,
    CompactDanbooruIndex,
    MultiLayerTextEncoder,
    _adapt_ctx_proj_weight,
    _is_mmdit_txt_key,
    atomic_save_safetensors,
    build_mup_optimizer,
    cast_state_dict_floating,
    cleanup_cached_tar,
    clean_state_dict,
    composite_rgb,
    download_tar_xet,
    list_anima_shards,
    list_danbooru_shards,
    load_val_prompts,
    normalize_anima_caption,
    parse_te_layers,
    prune_old_checkpoints,
    shifted_square_crop_pil,
)
from xut.xut import XUDiT

IMAGE_EXTS = (".webp", ".jpg", ".jpeg", ".png")


# ---------------------------------------------------------------------------
# 1. FLUX.2 32ch VAE Helpers (Exact 128ch Patchified BN Normalization)
# ---------------------------------------------------------------------------
def patchify_flux2_latents(latents: torch.Tensor) -> torch.Tensor:
    """`[B, 32, H/8, W/8]` -> `[B, 128, H/16, W/16]` (Diffusers Flux2Pipeline convention)."""
    b, c, h, w = latents.shape
    latents = latents.view(b, c, h // 2, 2, w // 2, 2)
    latents = latents.permute(0, 1, 3, 5, 2, 4)
    return latents.reshape(b, c * 4, h // 2, w // 2)


def unpatchify_flux2_latents(latents: torch.Tensor) -> torch.Tensor:
    """`[B, 128, H/16, W/16]` -> `[B, 32, H/8, W/8]`."""
    b, c4, h, w = latents.shape
    c = c4 // 4
    latents = latents.view(b, c, 2, 2, h, w)
    latents = latents.permute(0, 1, 4, 2, 5, 3)
    return latents.reshape(b, c, h * 2, w * 2)


def get_flux2_bn_stats(vae: AutoencoderKLFlux2, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(device=device, dtype=torch.float32)
    bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(
        device=device, dtype=torch.float32
    )
    return bn_mean, bn_std


@torch.no_grad()
def encode_flux2_u8(
    vae: AutoencoderKLFlux2,
    u8_imgs: torch.Tensor,
    bn_mean: torch.Tensor,
    bn_std: torch.Tensor,
    amp_dtype: torch.dtype,
    sample_mode: str = "sample",
    chunk: int = 16,
) -> torch.Tensor:
    """uint8 `[B, 3, H, W]` on GPU -> BN-normalized FLUX.2 `[B, 32, H/8, W/8]` FP32."""
    x = u8_imgs.to(dtype=amp_dtype).mul_(1.0 / 127.5).sub_(1.0)
    outs = []
    with torch.amp.autocast(u8_imgs.device.type, dtype=amp_dtype, enabled=(u8_imgs.device.type == "cuda")):
        for i in range(0, x.shape[0], chunk):
            dist = vae.encode(x[i : i + chunk]).latent_dist
            z = dist.sample() if sample_mode == "sample" else dist.mode()
            outs.append(z.float())
    z_raw = torch.cat(outs, dim=0)
    z_p = (patchify_flux2_latents(z_raw) - bn_mean) / bn_std
    return unpatchify_flux2_latents(z_p)


@torch.no_grad()
def decode_flux2(
    vae: AutoencoderKLFlux2,
    latents_32ch: torch.Tensor,
    bn_mean: torch.Tensor,
    bn_std: torch.Tensor,
    chunk: int = 4,
) -> list[Image.Image]:
    """BN-normalized FLUX.2 `[B, 32, H/8, W/8]` -> list of PIL.Image."""
    z_p = patchify_flux2_latents(latents_32ch.float()) * bn_std + bn_mean
    z_raw = unpatchify_flux2_latents(z_p).to(vae.dtype)
    outs = [vae.decode(z_raw[i : i + chunk]).sample.float() for i in range(0, z_raw.shape[0], chunk)]
    imgs = (torch.cat(outs, dim=0) * 0.5 + 0.5).clamp(0.0, 1.0)
    arr = (imgs.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype("uint8")
    return [Image.fromarray(a) for a in arr]


# ---------------------------------------------------------------------------
# 2. ICNR Init & 32ch Conv3x3/PixelShuffle HDM-340M Loader
# ---------------------------------------------------------------------------
def icnr_init_(conv_weight: torch.Tensor, scale: int = 2, init_gain: float = 0.02):
    """ICNR init for PixelShuffle Conv2d `[C*r^2, Cin, k, k]` (zero initial checkerboard)."""
    out_c, in_c, kh, kw = conv_weight.shape
    r2 = scale * scale
    assert out_c % r2 == 0, f"out_channels ({out_c}) must be divisible by scale^2 ({r2})"
    sub = torch.empty((out_c // r2, in_c, kh, kw), dtype=conv_weight.dtype, device=conv_weight.device)
    nn.init.kaiming_normal_(sub, nonlinearity="linear")
    sub.mul_(init_gain)
    icnr = sub.repeat_interleave(r2, dim=0)
    with torch.no_grad():
        conv_weight.copy_(icnr)


def load_hdm_flux2_vae(
    hdm_repo: str = "KBlueLeaf/HDM-xut-340M-anime",
    device: torch.device | str = "cpu",
    grad_ckpt: str | bool = False,
    resume_path: str = "",
    init_ckpt_local: str = "",
    hf_token: str | None = None,
    mmdit_layers: int = 0,
    te_layers: list[int] | None = None,
    te_num_hidden_layers: int = 28,
    tread_grid_size: int = 4,
    tread_rate: float | None = None,
    in_channels: int = 32,
    conv3x3_patch: bool = True,
) -> tuple[XUDiT, bool]:
    """Load HDM-340M adapted to 32ch FLUX.2 VAE with Conv3x3 in + Conv3x3+PixelShuffle out."""
    cfg_path = hf_hub_download(hdm_repo, "transformer/config.json", token=hf_token)
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    for k in list(cfg.keys()):
        if k.startswith("_"):
            cfg.pop(k)

    base_ctx_dim = int(cfg["ctx_dim"])
    te_layers = te_layers or [te_num_hidden_layers]
    cfg["ctx_dim"] = base_ctx_dim * len(te_layers)
    cfg["input_dim"] = int(in_channels)
    cfg["conv3x3_patch"] = bool(conv3x3_patch)
    if mmdit_layers > 0:
        cfg["mmdit_layers"] = int(mmdit_layers)
        cfg["mmdit_separate_attn"] = True
    if cfg.get("tread_config") is not None:
        tc = dict(cfg["tread_config"])
        if tread_grid_size > 0:
            tc["grid_size"] = int(tread_grid_size)
        if tread_rate is not None:
            tc["dropout_ratio"] = float(tread_rate)
        cfg["tread_config"] = tc

    model = XUDiT(**cfg)

    if resume_path:
        src_path, src_label = resume_path, resume_path
    elif init_ckpt_local:
        if not Path(init_ckpt_local).is_file():
            raise FileNotFoundError(f"--init_ckpt_local not found: {init_ckpt_local}")
        src_path, src_label = init_ckpt_local, init_ckpt_local
    else:
        src_path = hf_hub_download(hdm_repo, "transformer/diffusion_pytorch_model.safetensors", token=hf_token)
        src_label = f"{hdm_repo} (base)"

    state_dict = clean_state_dict(load_file(src_path, device="cpu"))
    ctx_msg = _adapt_ctx_proj_weight(state_dict, model, te_layers, te_num_hidden_layers, base_ctx_dim)
    state_dict = {
        k: v for k, v in state_dict.items()
        if not k.startswith(("tag_ple.", "d_emb.", "w_emb.", "lfq_cond.", "reg_cls_"))
    }
    if mmdit_layers == 0:
        state_dict = {k: v for k, v in state_dict.items() if not _is_mmdit_txt_key(k)}

    in_w = state_dict.get("in_patch.proj.weight")
    out_w = state_dict.get("out_patch.proj.weight")
    patch_matches = (
        in_w is not None
        and out_w is not None
        and tuple(in_w.shape) == tuple(model.in_patch.proj.weight.shape)
        and tuple(out_w.shape) == tuple(model.out_patch.proj.weight.shape)
    )

    if patch_matches and resume_path:
        model.load_state_dict(state_dict, strict=True)
        print(f"[model] Resumed adapted 32ch FLUX.2 Conv3x3+PS HDM-340M from {src_label}", flush=True)
        model.set_grad_ckpt(grad_ckpt)
        return model.to(device), True

    for k in list(state_dict.keys()):
        if k.startswith(("in_patch.", "out_patch.")):
            state_dict.pop(k)

    has_mmdit = any(_is_mmdit_txt_key(k) for k in state_dict)
    has_addon = any(k.startswith("addon_info_embs_proj.") for k in state_dict)
    need_clone_mmdit = mmdit_layers > 0 and not has_mmdit
    need_init_addon = hasattr(model, "addon_info_embs_proj") and not has_addon

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    bad_missing = [
        k for k in missing
        if not k.startswith(("in_patch.", "out_patch."))
        and not (need_clone_mmdit and _is_mmdit_txt_key(k))
        and not (need_init_addon and k.startswith("addon_info_embs_proj."))
    ]
    assert not bad_missing and not unexpected, f"Checkpoint mismatch: missing={bad_missing}, unexpected={unexpected}"

    if need_clone_mmdit:
        n_cloned = model.clone_mmdit_txt_from_img()
        print(f"  [arch] Cloned {n_cloned} MMDiT block(s) 1:1 from img stream.", flush=True)

    nn.init.kaiming_normal_(model.in_patch.proj.weight, nonlinearity="linear")
    if model.in_patch.proj.bias is not None:
        nn.init.zeros_(model.in_patch.proj.bias)
    if conv3x3_patch:
        icnr_init_(model.out_patch.proj.weight, scale=model.patch_size, init_gain=0.02)
    else:
        nn.init.normal_(model.out_patch.proj.weight, std=0.02)
    if model.out_patch.proj.bias is not None:
        nn.init.zeros_(model.out_patch.proj.bias)

    patch_params = sum(p.numel() for p in list(model.in_patch.parameters()) + list(model.out_patch.parameters()))
    tot_params = sum(p.numel() for p in model.parameters())
    print(
        f"[model] Transplanted pretrained backbone from {src_label} -> 32ch FLUX.2 VAE "
        f"(conv3x3_patch={conv3x3_patch}, patch_params={patch_params/1e6:.2f}M, total={tot_params/1e6:.2f}M)",
        flush=True,
    )
    if ctx_msg:
        print(f"  [te] {ctx_msg}", flush=True)
    model.set_grad_ckpt(grad_ckpt)
    return model.to(device), False


# ---------------------------------------------------------------------------
# 3. Zero-Disk Streaming Data Loader (Danbooru2026 + Optional Anima-gen Dual)
# ---------------------------------------------------------------------------
class ZeroDiskImageStream:
    """Zero-disk Xet shard streaming loader producing `(u8 [3,S,S], pos_map, log_ar, caption)`."""

    def __init__(
        self,
        danbooru_repo: str,
        danbooru_index: CompactDanbooruIndex | None,
        danbooru_ratio: float,
        anima_repo: str,
        anima_start_shard: int,
        anima_num_shards: int,
        anima_tag: str,
        crop_size: int,
        batch_size: int,
        decode_workers: int,
        shuffle_buf: int,
        tag_shuffle: bool,
        tag_dropout: float,
        cfg_drop: float,
        seed: int,
        hf_token: str | None,
    ):
        self.danbooru_repo = danbooru_repo
        self.danbooru_index = danbooru_index
        self.danbooru_ratio = float(danbooru_ratio)
        self.anima_repo = anima_repo
        self.anima_tag = anima_tag
        self.crop_size = int(crop_size)
        self.batch_size = int(batch_size)
        self.decode_workers = int(decode_workers)
        self.shuffle_buf = int(shuffle_buf)
        self.tag_shuffle = bool(tag_shuffle)
        self.tag_dropout = float(tag_dropout)
        self.cfg_drop = float(cfg_drop)
        self.seed = int(seed)
        self.hf_token = hf_token

        self.danbooru_shards = (
            list_danbooru_shards(danbooru_repo, hf_token=hf_token)
            if self.danbooru_ratio > 0.0
            else []
        )
        self.anima_shards = (
            list_anima_shards(
                anima_repo,
                start_shard=anima_start_shard,
                num_shards=anima_num_shards,
                hf_token=hf_token,
            )[1]
            if self.danbooru_ratio < 1.0 and anima_repo
            else []
        )
        print(
            f"[stream] Ready: danbooru_shards={len(self.danbooru_shards)} (ratio={self.danbooru_ratio:.2f}), "
            f"anima_shards={len(self.anima_shards)}",
            flush=True,
        )

    def _decode_one(self, img_bytes: bytes, raw_cap: str, req_tag: str | None):
        try:
            img = composite_rgb(Image.open(io.BytesIO(img_bytes)))
            u8, pos_map, log_ar = shifted_square_crop_pil(img, crop_size=self.crop_size)
            cap = "" if random.random() < self.cfg_drop else normalize_anima_caption(
                raw_cap, tag_shuffle=self.tag_shuffle, tag_dropout=self.tag_dropout, required_tag=req_tag
            )
            return (u8, pos_map, log_ar, cap)
        except Exception:
            return None

    def _shard_producer(
        self, repo: str, shards: list[str], is_danbooru: bool, out_q: queue.Queue, stop_evt: threading.Event, rng_seed: int
    ):
        rng = random.Random(rng_seed)
        pool = ThreadPoolExecutor(max_workers=max(1, self.decode_workers // (2 if 0.0 < self.danbooru_ratio < 1.0 else 1)))
        try:
            while not stop_evt.is_set():
                order = list(shards)
                rng.shuffle(order)
                for shard_rel in order:
                    if stop_evt.is_set():
                        break
                    local_tar = None
                    try:
                        local_tar = download_tar_xet(repo, shard_rel, self.hf_token)
                        pending = []
                        by_stem: dict[str, dict[str, bytes]] = {}
                        with tarfile.open(local_tar, "r:*") as tf:
                            for m in tf:
                                if stop_evt.is_set():
                                    break
                                if not m.isfile():
                                    continue
                                base = os.path.basename(m.name)
                                stem, ext = os.path.splitext(base)
                                ext_l = ext.lower()
                                if is_danbooru:
                                    if ext_l not in IMAGE_EXTS:
                                        continue
                                    m_id = POST_ID_RE.search(stem)
                                    if not m_id or self.danbooru_index is None:
                                        continue
                                    cap = self.danbooru_index.get(int(m_id.group(1)))
                                    if not cap:
                                        continue
                                    fobj = tf.extractfile(m)
                                    if fobj is None:
                                        continue
                                    pending.append(pool.submit(self._decode_one, fobj.read(), cap, None))
                                else:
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
                                        raw_cap = pair["txt"].decode("utf-8", errors="ignore").strip()
                                        pending.append(
                                            pool.submit(self._decode_one, pair["img"], raw_cap, self.anima_tag or None)
                                        )

                                while len(pending) >= self.decode_workers * 4:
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
                        print(f"[stream] Shard {shard_rel} error: {exc}", flush=True)
                    finally:
                        if local_tar is not None:
                            cleanup_cached_tar(local_tar)
        finally:
            pool.shutdown(wait=False)

    def batches(self, stop_evt: threading.Event):
        q_dan: queue.Queue = queue.Queue(maxsize=max(64, self.batch_size * 4))
        q_ani: queue.Queue = queue.Queue(maxsize=max(64, self.batch_size * 4))
        if self.danbooru_shards:
            threading.Thread(
                target=self._shard_producer,
                args=(self.danbooru_repo, self.danbooru_shards, True, q_dan, stop_evt, self.seed + 11),
                daemon=True,
            ).start()
        if self.anima_shards:
            threading.Thread(
                target=self._shard_producer,
                args=(self.anima_repo, self.anima_shards, False, q_ani, stop_evt, self.seed + 29),
                daemon=True,
            ).start()

        buf: list = []
        rng = random.Random(self.seed + 97)
        while not stop_evt.is_set():
            use_dan = (
                bool(self.danbooru_shards)
                and (not self.anima_shards or rng.random() < self.danbooru_ratio)
            )
            q_src = q_dan if use_dan else q_ani
            try:
                item = q_src.get(timeout=0.5)
            except queue.Empty:
                continue
            buf.append(item)
            if len(buf) >= max(self.shuffle_buf, self.batch_size):
                batch_items = [buf.pop(rng.randrange(len(buf))) for _ in range(self.batch_size)]
                u8 = torch.stack([b[0] for b in batch_items], dim=0).pin_memory()
                pos_map = torch.stack([b[1] for b in batch_items], dim=0).pin_memory()
                log_ar = torch.tensor([b[2] for b in batch_items], dtype=torch.float32).pin_memory()
                caps = [b[3] for b in batch_items]
                yield u8, pos_map, log_ar, caps


# ---------------------------------------------------------------------------
# 4. Text Encoding & Validation (FLUX.2 32ch VAE)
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
def euler_cfg_sample_32ch(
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
) -> torch.Tensor:
    device = z.device
    b = z.shape[0]
    x = z.float().clone()
    dt = 1.0 / float(num_steps)
    t_val = 1.0
    for _ in range(num_steps):
        t = torch.full((b,), t_val, device=device, dtype=amp_dtype)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            cond = model(x.to(amp_dtype), t, ctx=pos_emb, pos_map=pos_map, addon_info=log_ar, tread_rate=0.0).float()
            uncond = model(x.to(amp_dtype), t, ctx=neg_emb, pos_map=pos_map, addon_info=log_ar, tread_rate=tread_gamma2).float()
        x = x - dt * (uncond + cfg_scale * (cond - uncond))
        t_val -= dt
    return x


@torch.no_grad()
def run_validation(
    model: XUDiT,
    text_encoder: nn.Module,
    tokenizer,
    flux2_vae: AutoencoderKLFlux2,
    bn_mean: torch.Tensor,
    bn_std: torch.Tensor,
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
    z = torch.randn((n, 32, resolution // 8, resolution // 8), generator=g, device=device, dtype=torch.float32)
    pos_sq = make_axial_pos_no_cache(resolution // 16, resolution // 16, device=device, dtype=amp_dtype)[None].expand(n, -1, -1)
    ar_sq = torch.zeros((n,), device=device, dtype=amp_dtype)

    imgs: list[Image.Image] = []
    chunk = 4 if resolution <= 512 else 2
    for i in range(0, n, chunk):
        z_gen = euler_cfg_sample_32ch(
            model, z[i : i + chunk], pos_emb[i : i + chunk], neg_emb[i : i + chunk],
            pos_sq[i : i + chunk], ar_sq[i : i + chunk],
            num_steps=num_steps, cfg_scale=cfg_scale, tread_gamma2=tread_gamma2, amp_dtype=amp_dtype,
        )
        imgs.extend(decode_flux2(flux2_vae, z_gen, bn_mean, bn_std, chunk=chunk))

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
# 5. Main Stage 0 Training Loop
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Stage 0: Adapt HDM-340M to FLUX.2 32ch VAE (Conv3x3 In + Conv3x3+PixelShuffle Out)")
    # Model & VAE
    p.add_argument("--hdm_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime")
    p.add_argument("--init_ckpt_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime")
    p.add_argument("--init_ckpt_file", type=str, default="hdm-xut-340M-512px-note.safetensors")
    p.add_argument("--init_ckpt_local", type=str, default="")
    p.add_argument("--flux2_vae_repo", type=str, default="black-forest-labs/FLUX.2-dev")
    p.add_argument("--flux2_vae_subfolder", type=str, default="vae")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--start_step", type=int, default=0)
    p.add_argument("--mmdit_layers", type=int, default=0)
    p.add_argument("--te_layers", type=str, default="28")
    p.add_argument("--tread_grid_size", type=int, default=4)
    p.add_argument("--tread_rate", type=float, default=0.5)
    p.add_argument("--conv3x3_patch", action="store_true", help="Use Conv3x3+PixelShuffle instead of standard PatchEmbed/UnPatch")

    # Dataset streaming
    p.add_argument("--danbooru_repo", type=str, default="nyanko-devs/danbooru2026")
    p.add_argument("--danbooru_index_dir", type=str, default="/tmp/danbooru2026_anima_index")
    p.add_argument("--danbooru_min_score", type=int, default=0)
    p.add_argument("--danbooru_ratio", type=float, default=1.0, help="1.0 = Danbooru2026 only, 0.5 = 50/50 with Anima-gen")
    p.add_argument("--hf_repo", type=str, default="Shio-Koube/Anima-gen")
    p.add_argument("--start_shard", type=int, default=120)
    p.add_argument("--num_shards", type=int, default=80)
    p.add_argument("--anima_tag", type=str, default="anima_generated")

    # Optimization schedule (full end-to-end muP training by default, no warmup)
    p.add_argument("--warmup_backbone_steps", type=int, default=0, help="Optional Stage 1 frozen-backbone steps (0 = disabled)")
    p.add_argument("--patch_lr", type=float, default=1e-3, help="Optional Stage 1 AdamW LR when --warmup_backbone_steps > 0")
    p.add_argument("--lr", type=float, default=0.1, help="muP base LR (0.1 for 512px, 0.02 for 1024px)")
    p.add_argument("--stage2_lr_warmup", type=int, default=0, help="Optional linear LR warmup steps (0 = disabled)")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)

    # Batch, resolution & perf
    p.add_argument("--crop_size", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--decode_workers", type=int, default=8)
    p.add_argument("--shuffle_buf", type=int, default=256)
    p.add_argument("--vae_chunk", type=int, default=16)
    p.add_argument("--cfg_drop", type=float, default=0.1)
    p.add_argument("--tag_dropout", type=float, default=0.1)
    p.add_argument("--no_tag_shuffle", action="store_true")
    p.add_argument("--max_steps", type=int, default=100000)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--activation_memory_budget", type=float, default=0.5)
    p.add_argument("--grad_ckpt", action="store_true", default=True)
    p.add_argument("--no_grad_ckpt", action="store_true")

    # Validation, checkpoints, W&B
    p.add_argument("--out_dir", type=str, default="/data/outputs/hdm_flux2_vae_512")
    p.add_argument("--val_prompts_file", type=str, default="")
    p.add_argument("--val_num_prompts", type=int, default=12)
    p.add_argument("--val_res", type=int, default=512)
    p.add_argument("--val_steps", type=int, default=24)
    p.add_argument("--val_cfg", type=float, default=4.5)
    p.add_argument("--val_tread_gamma2", type=float, default=0.0)
    p.add_argument("--val_every_minutes", type=float, default=30.0)
    p.add_argument("--save_every_minutes", type=float, default=60.0)
    p.add_argument("--keep_last_n", type=int, default=3)
    p.add_argument("--save_dtype", type=str, default="bf16", choices=["fp32", "bf16", "fp16"])
    p.add_argument("--log_every", type=int, default=1)
    p.add_argument("--wandb_project", type=str, default="")
    p.add_argument("--wandb_run_name", type=str, default="")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _set_stage(model: XUDiT, stage: int, args, use_cuda: bool) -> torch.optim.Optimizer:
    if stage == 1:
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith(("in_patch.", "out_patch."))
        trainable = [p for p in model.parameters() if p.requires_grad]
        print(
            f"[stage 1] Frozen backbone: training ONLY in_patch + out_patch "
            f"({sum(p.numel() for p in trainable)/1e6:.2f}M params, lr={args.patch_lr})",
            flush=True,
        )
        return torch.optim.AdamW(trainable, lr=args.patch_lr, betas=(0.9, 0.98), weight_decay=0.0, fused=use_cuda)
    else:
        for p in model.parameters():
            p.requires_grad = True
        print(
            f"[stage 2] Unfroze full HDM-340M ({sum(p.numel() for p in model.parameters())/1e6:.2f}M params, "
            f"muP lr={args.lr}, warmup={args.stage2_lr_warmup} steps)",
            flush=True,
        )
        return build_mup_optimizer(model, base_lr=args.lr, weight_decay=args.weight_decay, use_cuda=use_cuda)


def main():
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    if args.compile and args.activation_memory_budget > 0:
        torch._functorch.config.activation_memory_budget = float(args.activation_memory_budget)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    hf_token = get_token()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    # 1. Load FLUX.2 32ch 2D VAE
    print(f"[vae] Loading FLUX.2 32ch VAE from {args.flux2_vae_repo} (subfolder={args.flux2_vae_subfolder!r})...", flush=True)
    f2_kw = {"dtype": amp_dtype, "token": hf_token}
    if args.flux2_vae_subfolder:
        f2_kw["subfolder"] = args.flux2_vae_subfolder
    flux2_vae = AutoencoderKLFlux2.from_pretrained(args.flux2_vae_repo, **f2_kw).to(device)
    flux2_vae.eval().requires_grad_(False)
    bn_mean, bn_std = get_flux2_bn_stats(flux2_vae, device)
    in_channels = int(flux2_vae.config.latent_channels)
    print(f"[vae] FLUX.2 VAE loaded: latent_channels={in_channels}, bn_dim={bn_mean.shape[1]}", flush=True)

    # 2. Load Qwen3-0.6B Text Encoder
    print(f"[te] Loading Qwen3-0.6B from {args.hdm_repo}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.hdm_repo, subfolder="tokenizer", token=hf_token)
    qwen_raw = Qwen3Model.from_pretrained(
        args.hdm_repo, subfolder="text_encoder", dtype=amp_dtype, token=hf_token
    ).to(device)
    qwen_raw.eval().requires_grad_(False)
    te_layers = parse_te_layers(args.te_layers, int(qwen_raw.config.num_hidden_layers))
    text_encoder = MultiLayerTextEncoder(qwen_raw, te_layers).to(device).eval()

    # 3. Load HDM-340M (32ch, Conv3x3 in + Conv3x3+PixelShuffle out)
    init_local = args.init_ckpt_local
    if not args.resume and not init_local and args.init_ckpt_repo and args.init_ckpt_file:
        init_local = hf_hub_download(args.init_ckpt_repo, args.init_ckpt_file, token=hf_token)
    use_grad_ckpt = args.grad_ckpt and (not args.no_grad_ckpt) and (not args.compile)
    if args.compile and args.grad_ckpt and not args.no_grad_ckpt:
        print("[compile] Disabling manual grad_ckpt (using inductor activation_memory_budget instead).", flush=True)
    model, is_resumed_32ch = load_hdm_flux2_vae(
        hdm_repo=args.hdm_repo,
        device=device,
        grad_ckpt=use_grad_ckpt,
        resume_path=args.resume,
        init_ckpt_local=init_local,
        hf_token=hf_token,
        mmdit_layers=args.mmdit_layers,
        te_layers=te_layers,
        te_num_hidden_layers=int(qwen_raw.config.num_hidden_layers),
        tread_grid_size=args.tread_grid_size,
        tread_rate=args.tread_rate,
        in_channels=in_channels,
        conv3x3_patch=args.conv3x3_patch,
    )

    global_step = int(args.start_step)
    stage = 1 if (global_step < args.warmup_backbone_steps and (not is_resumed_32ch or global_step < args.warmup_backbone_steps)) else 2
    optimizer = _set_stage(model, stage, args, use_cuda=(device.type == "cuda"))
    base_group_lrs = [pg["lr"] for pg in optimizer.param_groups]

    train_model = torch.compile(model, mode="default", dynamic=True) if args.compile else model

    # 4. Build Danbooru2026 index & start zero-disk stream
    dan_idx = None
    if args.danbooru_ratio > 0.0:
        dan_idx = CompactDanbooruIndex.load_or_build(
            index_dir=Path(args.danbooru_index_dir),
            danbooru_repo=args.danbooru_repo,
            min_score=args.danbooru_min_score,
            hf_token=hf_token,
        )
    stream = ZeroDiskImageStream(
        danbooru_repo=args.danbooru_repo,
        danbooru_index=dan_idx,
        danbooru_ratio=args.danbooru_ratio,
        anima_repo=args.hf_repo,
        anima_start_shard=args.start_shard,
        anima_num_shards=args.num_shards,
        anima_tag=args.anima_tag,
        crop_size=args.crop_size,
        batch_size=args.batch_size,
        decode_workers=args.decode_workers,
        shuffle_buf=args.shuffle_buf,
        tag_shuffle=(not args.no_tag_shuffle),
        tag_dropout=args.tag_dropout,
        cfg_drop=args.cfg_drop,
        seed=args.seed,
        hf_token=hf_token,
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

    def _save_ckpt(tag: str):
        sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        atomic_save_safetensors(sd_cpu, out_dir / "hdm_flux2_vae_latest.safetensors")
        tagged = out_dir / f"hdm_flux2_vae_{tag}.safetensors"
        atomic_save_safetensors(cast_state_dict_floating(sd_cpu, save_dtype), tagged)
        removed = prune_old_checkpoints(out_dir, args.keep_last_n, prefix="hdm_flux2_vae_")
        (out_dir / "train_state.json").write_text(
            json.dumps({"step": global_step, "stage": stage, "tag": tag, "time": time.time()}, indent=2),
            encoding="utf-8",
        )
        print(f"[ckpt] Saved {tagged.name} + hdm_flux2_vae_latest.safetensors (pruned={len(removed)})", flush=True)

    stop_evt = threading.Event()
    last_val_t = time.time()
    last_save_t = time.time()
    t_step0 = time.time()
    accum_cnt = 0
    accum_losses: list[float] = []
    model.train()
    optimizer.zero_grad(set_to_none=True)

    try:
        for u8_cpu, pos_cpu, ar_cpu, caps in stream.batches(stop_evt):
            if stage == 1 and global_step >= args.warmup_backbone_steps:
                _save_ckpt(f"stage1_end_step_{global_step:06d}")
                stage = 2
                optimizer = _set_stage(model, 2, args, use_cuda=(device.type == "cuda"))
                base_group_lrs = [pg["lr"] for pg in optimizer.param_groups]
                optimizer.zero_grad(set_to_none=True)
                accum_cnt = 0
                accum_losses.clear()

            if stage == 1:
                lr_scale = min(1.0, float(global_step + 1) / 100.0)
            elif args.stage2_lr_warmup > 0:
                s2_step = max(0, global_step - args.warmup_backbone_steps)
                lr_scale = min(1.0, float(s2_step + 1) / float(args.stage2_lr_warmup))
            else:
                lr_scale = 1.0
            for pg, base_lr in zip(optimizer.param_groups, base_group_lrs):
                pg["lr"] = base_lr * lr_scale

            u8 = u8_cpu.to(device, non_blocking=True)
            z0 = encode_flux2_u8(flux2_vae, u8, bn_mean, bn_std, amp_dtype, sample_mode="sample", chunk=args.vae_chunk)
            bsz = z0.shape[0]
            ctx = encode_hdm_text(text_encoder, tokenizer, caps, device, amp_dtype)
            pos_map = pos_cpu.to(device=device, dtype=amp_dtype, non_blocking=True)
            log_ar = ar_cpu.to(device=device, dtype=amp_dtype, non_blocking=True)

            t = torch.sigmoid(torch.randn((bsz,), device=device, dtype=torch.float32)).clamp(1e-4, 1.0 - 1e-4)
            noise = torch.randn_like(z0)
            t_4d = t.view(bsz, 1, 1, 1)
            zt = (1.0 - t_4d) * z0 + t_4d * noise
            v_target = noise - z0

            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                v_pred = train_model(
                    zt.to(amp_dtype),
                    t.to(amp_dtype),
                    ctx=ctx,
                    pos_map=pos_map,
                    addon_info=log_ar,
                    tread_rate=(0.0 if stage == 1 else args.tread_rate),
                )
            loss = F.mse_loss(v_pred.float(), v_target)
            (loss / float(args.grad_accum)).backward()
            accum_losses.append(float(loss.detach().item()))
            accum_cnt += 1

            if accum_cnt >= args.grad_accum:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], args.grad_clip
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                mean_loss = float(np.mean(accum_losses))
                gn = float(grad_norm.item()) if torch.is_tensor(grad_norm) else float(grad_norm)
                accum_cnt = 0
                accum_losses.clear()

                if global_step % args.log_every == 0:
                    dt = time.time() - t_step0
                    t_step0 = time.time()
                    print(
                        f"[S{stage} | step {global_step:06d}] loss={mean_loss:.4f} | grad_norm={gn:.2f} | "
                        f"lr_scale={lr_scale:.2f} | {dt:.2f}s/step",
                        flush=True,
                    )
                    if wandb_run is not None:
                        wandb_run.log(
                            {"train/loss": mean_loss, "train/grad_norm": gn, "train/stage": stage, "train/lr_scale": lr_scale},
                            step=global_step,
                        )

                now = time.time()
                if args.val_every_minutes > 0 and (now - last_val_t) >= args.val_every_minutes * 60.0:
                    grid_p = run_validation(
                        model, text_encoder, tokenizer, flux2_vae, bn_mean, bn_std, out_dir, global_step,
                        device, amp_dtype, val_prompts, resolution=args.val_res,
                        num_steps=args.val_steps, cfg_scale=args.val_cfg, tread_gamma2=args.val_tread_gamma2,
                        seed=args.seed,
                    )
                    print(f"[val] Step {global_step} grid -> {grid_p}", flush=True)
                    if wandb_run is not None:
                        import wandb
                        wandb_run.log({"val/grid": wandb.Image(str(grid_p))}, step=global_step)
                    last_val_t = time.time()

                if args.save_every_minutes > 0 and (now - last_save_t) >= args.save_every_minutes * 60.0:
                    _save_ckpt(f"step_{global_step:06d}")
                    last_save_t = time.time()

                if global_step >= args.max_steps:
                    break
    finally:
        stop_evt.set()
        if dan_idx is not None:
            dan_idx.close()

    _save_ckpt(f"final_step_{global_step:06d}")
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
