"""
HDM-340M -> Anima 16ch Wan 2.1 VAE Adaptation Trainer (2-Stage Recipe + Conv3x3 In / Conv3x3+PixelShuffle Out).

Adapts pretrained 4ch EQ-SDXL `HDM-xut-340M` to Anima's 16-channel Wan 2.1 VAE (`f=8`, `z_dim=16`)
with overlap-aware `Conv3x3PatchEmbed` (`16 -> 1024, k=3, s=2, p=1`) and `Conv3x3PixelShuffleUnPatch`
(`1024 -> 64, k=3, p=1` + `PixelShuffle(2)` -> `16ch`) so HDM-340M:
  1. Gains Anima's sharper 16ch Wan VAE detail (faces, eyes, text, lineart), AND
  2. Lives natively in Anima's exact 16ch latent space — unlocking 10x faster, exact same-space
     Flow-OPD / DMD2 distillation directly against Anima's 2B transformer!

2-Stage Adaptation Recipe:
  - Stage 1 (Frozen-Backbone Patch Warmup, `step < --warmup_backbone_steps`, default 1500):
      Freezes all 340M backbone/TE/AdaLN weights and trains ONLY `in_patch` + `out_patch` (~0.74M params)
      with AdamW (`--patch_lr 1e-3`, ICNR-initialized PixelShuffle head) so the new 16ch Wan latents
      align cleanly into HDM's pretrained 1024-dim token manifold without corrupting backbone weights.
  - Stage 2 (Full End-to-End Unfreeze, `step >= --warmup_backbone_steps`):
      Automatically unfreezes the full model and switches to muP CautiousAdamW (`--lr 0.1` for 512px)
      with a 500-step linear LR warmup for a zero-spike transition.

Usage (512px from hdm-xut-340M-512px-note.safetensors, zero-disk Danbooru2026 streaming):
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_XET_HIGH_PERFORMANCE=1 \
    python3 -u scripts/train_hdm_anima_vae.py \
        --hdm_repo KBlueLeaf/HDM-xut-340M-anime \
        --init_ckpt_repo KBlueLeaf/HDM-xut-340M-anime \
        --init_ckpt_file hdm-xut-340M-512px-note.safetensors \
        --danbooru_repo nyanko-devs/danbooru2026 \
        --danbooru_ratio 1.0 \
        --crop_size 512 \
        --batch_size 32 \
        --grad_accum 4 \
        --warmup_backbone_steps 1500 \
        --patch_lr 1e-3 \
        --lr 0.1 \
        --out_dir /data/outputs/hdm_anima_vae_512 \
        --wandb_project hdm-anima-vae \
        --wandb_run_name hdm-340m-wan16-conv3x3-ps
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
from diffusers import AutoencoderKLWan
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import get_token
from PIL import Image, ImageDraw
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
    get_cached_cropped_pos,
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
# 1. Anima Wan 2.1 16-Channel VAE Helpers
# ---------------------------------------------------------------------------
def get_wan_vae_stats(vae: AutoencoderKLWan, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    z_dim = int(vae.config.z_dim)
    mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, z_dim, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, z_dim, 1, 1, 1)
    return mean, std


@torch.no_grad()
def encode_wan_u8(
    vae: AutoencoderKLWan,
    u8_imgs: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    amp_dtype: torch.dtype,
    sample_mode: str = "sample",
    chunk: int = 8,
) -> torch.Tensor:
    """uint8 `[B, 3, H, W]` on GPU -> normalized Anima Wan `[B, 16, H/8, W/8]` FP32."""
    x_5d = u8_imgs.to(dtype=amp_dtype).mul_(1.0 / 127.5).sub_(1.0).unsqueeze(2)  # `[B, 3, 1, H, W]`
    outs = []
    with torch.amp.autocast(u8_imgs.device.type, dtype=amp_dtype, enabled=(u8_imgs.device.type == "cuda")):
        for i in range(0, x_5d.shape[0], chunk):
            dist = vae.encode(x_5d[i : i + chunk]).latent_dist
            z = dist.sample() if sample_mode == "sample" else dist.mode()
            outs.append(z.float())
    z_5d = (torch.cat(outs, dim=0) - mean) / std
    return z_5d[:, :, 0]


@torch.no_grad()
def decode_wan(
    vae: AutoencoderKLWan,
    latents_4d: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    chunk: int = 4,
) -> list[Image.Image]:
    """Normalized Anima Wan `[B, 16, H/8, W/8]` -> list of PIL.Image."""
    z_5d = (latents_4d.float().unsqueeze(2) * std + mean).to(vae.dtype)
    outs = []
    for i in range(0, z_5d.shape[0], chunk):
        vid = vae.decode(z_5d[i : i + chunk], return_dict=False)[0]
        outs.append(vid[:, :, 0].float())
    imgs = (torch.cat(outs, dim=0) * 0.5 + 0.5).clamp(0.0, 1.0)
    arr = (imgs.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype("uint8")
    return [Image.fromarray(a) for a in arr]


# ---------------------------------------------------------------------------
# 2. ICNR Init & 16ch Conv3x3/PixelShuffle HDM-340M Loader
# ---------------------------------------------------------------------------
def icnr_init_(conv_weight: torch.Tensor, scale: int = 2, init_gain: float = 0.02):
    """
    ICNR initialization (Aitken et al. 2017) for PixelShuffle Conv2d weights `[C*r^2, Cin, k, k]`
    so sub-pixel channels start identical (zero checkerboard artifacts), scaled by `init_gain`.
    """
    out_c, in_c, kh, kw = conv_weight.shape
    r2 = scale * scale
    assert out_c % r2 == 0, f"out_channels ({out_c}) must be divisible by scale^2 ({r2})"
    sub = torch.empty((out_c // r2, in_c, kh, kw), dtype=conv_weight.dtype, device=conv_weight.device)
    nn.init.kaiming_normal_(sub, nonlinearity="linear")
    sub.mul_(init_gain)
    # PyTorch PixelShuffle groups channels as [c, r, r] -> repeat_interleave along dim 0
    icnr = sub.repeat_interleave(r2, dim=0)
    with torch.no_grad():
        conv_weight.copy_(icnr)


def load_hdm_anima_vae(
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
    in_channels: int = 16,
    conv3x3_patch: bool = True,
) -> tuple[XUDiT, bool]:
    """
    Load HDM-340M adapted to 16ch Anima Wan VAE with Conv3x3 in_patch + Conv3x3+PixelShuffle out_patch.
    Returns `(model, is_resumed_16ch)`.
    """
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
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith(("tag_ple.", "d_emb.", "w_emb.", "lfq_cond.", "reg_cls_"))}
    if mmdit_layers == 0:
        state_dict = {k: v for k, v in state_dict.items() if not _is_mmdit_txt_key(k)}

    # Check if checkpoint already matches our 16ch Conv3x3/PixelShuffle patch shapes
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
        print(f"[model] Resumed adapted 16ch Conv3x3+PS HDM-340M from {src_label}", flush=True)
        model.set_grad_ckpt(grad_ckpt)
        return model.to(device), True

    # Transplant pretrained 4ch backbone into fresh 16ch Conv3x3 / Conv3x3+PixelShuffle patch heads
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

    # Clean initialization for fresh 16ch patch stem & PixelShuffle head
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
        f"[model] Transplanted pretrained backbone from {src_label} -> 16ch Wan VAE "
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
    """Zero-disk Xet shard streaming loader producing `(u8_crop [3,S,S], y0, x0, full_h, full_w, caption)`."""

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

        self.danbooru_shards = list_danbooru_shards(danbooru_repo, hf_token) if self.danbooru_ratio > 0.0 else []
        self.anima_shards = (
            list_anima_shards(anima_repo, anima_start_shard, anima_num_shards, hf_token)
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
            crop, y0, x0, full_h, full_w = shifted_square_crop_pil(img, crop_size=self.crop_size)
            arr = np.asarray(crop, dtype=np.uint8)
            u8 = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
            cap = "" if random.random() < self.cfg_drop else normalize_anima_caption(
                raw_cap, tag_shuffle=self.tag_shuffle, tag_dropout=self.tag_dropout, required_tag=req_tag
            )
            return (u8, y0, x0, full_h, full_w, cap)
        except Exception:
            return None

    def _shard_producer(self, repo: str, shards: list[str], is_danbooru: bool, out_q: queue.Queue, stop_evt: threading.Event, rng_seed: int):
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
                                name = m.name
                                low = name.lower()
                                base = os.path.basename(name)
                                stem, ext = os.path.splitext(base)
                                if is_danbooru:
                                    if ext.lower() not in IMAGE_EXTS:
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
                                    if ext.lower() not in IMAGE_EXTS and ext.lower() != ".txt":
                                        continue
                                    fobj = tf.extractfile(m)
                                    if fobj is None:
                                        continue
                                    slot = by_stem.setdefault(stem, {})
                                    if ext.lower() == ".txt":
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
        threads = []
        if self.danbooru_shards:
            t = threading.Thread(
                target=self._shard_producer,
                args=(self.danbooru_repo, self.danbooru_shards, True, q_dan, stop_evt, self.seed + 11),
                daemon=True,
            )
            t.start()
            threads.append(t)
        if self.anima_shards:
            t = threading.Thread(
                target=self._shard_producer,
                args=(self.anima_repo, self.anima_shards, False, q_ani, stop_evt, self.seed + 29),
                daemon=True,
            )
            t.start()
            threads.append(t)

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
                y0 = [b[1] for b in batch_items]
                x0 = [b[2] for b in batch_items]
                fh = [b[3] for b in batch_items]
                fw = [b[4] for b in batch_items]
                caps = [b[5] for b in batch_items]
                yield u8, y0, x0, fh, fw, caps


# ---------------------------------------------------------------------------
# 4. Text Encoding & Validation (Anima 16ch Wan VAE)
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
def euler_cfg_sample_16ch(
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
    wan_vae: AutoencoderKLWan,
    wan_mean: torch.Tensor,
    wan_std: torch.Tensor,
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
    z = torch.randn((n, 16, resolution // 8, resolution // 8), generator=g, device=device, dtype=torch.float32)
    pos_sq = make_axial_pos_no_cache(resolution // 16, resolution // 16, device=device, dtype=amp_dtype)[None].expand(n, -1, -1)
    ar_sq = torch.zeros((n,), device=device, dtype=amp_dtype)

    imgs: list[Image.Image] = []
    chunk = 4 if resolution <= 512 else 2
    for i in range(0, n, chunk):
        z_gen = euler_cfg_sample_16ch(
            model, z[i : i + chunk], pos_emb[i : i + chunk], neg_emb[i : i + chunk],
            pos_sq[i : i + chunk], ar_sq[i : i + chunk],
            num_steps=num_steps, cfg_scale=cfg_scale, tread_gamma2=tread_gamma2, amp_dtype=amp_dtype,
        )
        imgs.extend(decode_wan(wan_vae, z_gen, wan_mean, wan_std, chunk=chunk))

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
# 5. Main 2-Stage Adaptation Training Loop
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Adapt HDM-340M to Anima 16ch Wan VAE with Conv3x3 In & Conv3x3+PixelShuffle Out")
    # Model & VAE
    p.add_argument("--hdm_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime")
    p.add_argument("--init_ckpt_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime")
    p.add_argument("--init_ckpt_file", type=str, default="hdm-xut-340M-512px-note.safetensors")
    p.add_argument("--init_ckpt_local", type=str, default="")
    p.add_argument("--anima_vae_repo", type=str, default="CalamitousFelicitousness/Anima-1.0-Aesthetic-Diffusers")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--start_step", type=int, default=0)
    p.add_argument("--mmdit_layers", type=int, default=0)
    p.add_argument("--te_layers", type=str, default="28")
    p.add_argument("--tread_grid_size", type=int, default=4)
    p.add_argument("--tread_rate", type=float, default=0.5)
    p.add_argument("--no_conv3x3_patch", action="store_true", help="Fallback to standard PatchEmbed/UnPatch instead of Conv3x3+PixelShuffle")

    # Dataset streaming
    p.add_argument("--danbooru_repo", type=str, default="nyanko-devs/danbooru2026")
    p.add_argument("--danbooru_index_dir", type=str, default="/tmp/danbooru2026_anima_index")
    p.add_argument("--danbooru_min_score", type=int, default=0)
    p.add_argument("--danbooru_ratio", type=float, default=1.0, help="1.0 = Danbooru2026 only, 0.5 = 50/50 with Anima-gen")
    p.add_argument("--hf_repo", type=str, default="Shio-Koube/Anima-gen")
    p.add_argument("--start_shard", type=int, default=120)
    p.add_argument("--num_shards", type=int, default=80)
    p.add_argument("--anima_tag", type=str, default="anima_generated")

    # 2-Stage Adaptation schedule
    p.add_argument("--warmup_backbone_steps", type=int, default=1500, help="Stage 1 steps: freeze backbone, train ONLY in_patch + out_patch")
    p.add_argument("--patch_lr", type=float, default=1e-3, help="Stage 1 AdamW LR for in_patch + out_patch")
    p.add_argument("--lr", type=float, default=0.1, help="Stage 2 muP base LR (0.1 for 512px, 0.02 for 1024px)")
    p.add_argument("--stage2_lr_warmup", type=int, default=500, help="Linear LR warmup steps after unfreezing backbone")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)

    # Batch, resolution & perf
    p.add_argument("--crop_size", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--decode_workers", type=int, default=8)
    p.add_argument("--shuffle_buf", type=int, default=256)
    p.add_argument("--vae_chunk", type=int, default=8)
    p.add_argument("--cfg_drop", type=float, default=0.1)
    p.add_argument("--tag_dropout", type=float, default=0.1)
    p.add_argument("--no_tag_shuffle", action="store_true")
    p.add_argument("--max_steps", type=int, default=100000)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--activation_memory_budget", type=float, default=0.5)
    p.add_argument("--grad_ckpt", action="store_true", default=True)
    p.add_argument("--no_grad_ckpt", action="store_true")

    # Validation, checkpoints, W&B
    p.add_argument("--out_dir", type=str, default="/data/outputs/hdm_anima_vae_512")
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

    # 1. Load Anima Wan 2.1 16ch VAE
    print(f"[vae] Loading Anima Wan 2.1 16ch VAE from {args.anima_vae_repo}...", flush=True)
    wan_vae = AutoencoderKLWan.from_pretrained(
        args.anima_vae_repo, subfolder="vae", dtype=amp_dtype, token=hf_token
    ).to(device)
    wan_vae.eval().requires_grad_(False)
    wan_mean, wan_std = get_wan_vae_stats(wan_vae, device)

    # 2. Load Qwen3-0.6B Text Encoder
    print(f"[te] Loading Qwen3-0.6B from {args.hdm_repo}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.hdm_repo, subfolder="tokenizer", token=hf_token)
    qwen_raw = Qwen3Model.from_pretrained(
        args.hdm_repo, subfolder="text_encoder", dtype=amp_dtype, token=hf_token
    ).to(device)
    qwen_raw.eval().requires_grad_(False)
    te_layers = parse_te_layers(args.te_layers, int(qwen_raw.config.num_hidden_layers))
    text_encoder = MultiLayerTextEncoder(qwen_raw, te_layers).to(device).eval()

    # 3. Load HDM-340M (16ch, Conv3x3 in + Conv3x3+PixelShuffle out)
    init_local = args.init_ckpt_local
    if not args.resume and not init_local and args.init_ckpt_repo and args.init_ckpt_file:
        init_local = hf_hub_download(args.init_ckpt_repo, args.init_ckpt_file, token=hf_token)
    use_grad_ckpt = args.grad_ckpt and not args.no_grad_ckpt
    model, is_resumed_16ch = load_hdm_anima_vae(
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
        in_channels=int(wan_vae.config.z_dim),
        conv3x3_patch=(not args.no_conv3x3_patch),
    )

    global_step = int(args.start_step)
    in_stage1 = (not is_resumed_16ch or global_step < args.warmup_backbone_steps) and (global_step < args.warmup_backbone_steps)
    stage = 1 if in_stage1 else 2
    optimizer = _set_stage(model, stage, args, use_cuda=(device.type == "cuda"))
    base_group_lrs = [pg["lr"] for pg in optimizer.param_groups]

    train_model = torch.compile(model, mode="default") if args.compile else model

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
        atomic_save_safetensors(sd_cpu, out_dir / "hdm_anima_vae_latest.safetensors")
        tagged = out_dir / f"hdm_anima_vae_{tag}.safetensors"
        atomic_save_safetensors(cast_state_dict_floating(sd_cpu, save_dtype), tagged)
        removed = prune_old_checkpoints(out_dir, args.keep_last_n, prefix="hdm_anima_vae_")
        (out_dir / "train_state.json").write_text(
            json.dumps({"step": global_step, "stage": stage, "tag": tag, "time": time.time()}, indent=2),
            encoding="utf-8",
        )
        print(f"[ckpt] Saved {tagged.name} + hdm_anima_vae_latest.safetensors (pruned={len(removed)})", flush=True)

    stop_evt = threading.Event()
    last_val_t = time.time()
    last_save_t = time.time()
    t_step0 = time.time()
    accum_cnt = 0
    accum_losses: list[float] = []
    model.train()
    optimizer.zero_grad(set_to_none=True)

    try:
        for u8_cpu, y0_list, x0_list, fh_list, fw_list, caps in stream.batches(stop_evt):
            # Transition Stage 1 -> Stage 2 automatically
            if stage == 1 and global_step >= args.warmup_backbone_steps:
                _save_ckpt(f"stage1_end_step_{global_step:06d}")
                stage = 2
                optimizer = _set_stage(model, 2, args, use_cuda=(device.type == "cuda"))
                base_group_lrs = [pg["lr"] for pg in optimizer.param_groups]
                optimizer.zero_grad(set_to_none=True)
                accum_cnt = 0
                accum_losses.clear()

            # Stage 1 / Stage 2 linear LR warmup
            if stage == 1:
                lr_scale = min(1.0, float(global_step + 1) / 100.0)
            else:
                s2_step = max(0, global_step - args.warmup_backbone_steps)
                lr_scale = min(1.0, float(s2_step + 1) / float(max(1, args.stage2_lr_warmup)))
            for pg, base_lr in zip(optimizer.param_groups, base_group_lrs):
                pg["lr"] = base_lr * lr_scale

            u8 = u8_cpu.to(device, non_blocking=True)
            z0 = encode_wan_u8(wan_vae, u8, wan_mean, wan_std, amp_dtype, sample_mode="sample", chunk=args.vae_chunk)
            bsz = z0.shape[0]
            ctx = encode_hdm_text(text_encoder, tokenizer, caps, device, amp_dtype)

            pos_map = torch.stack(
                [
                    get_cached_cropped_pos(args.crop_size, y0, x0, fh, fw, device=device, dtype=amp_dtype)
                    for y0, x0, fh, fw in zip(y0_list, x0_list, fh_list, fw_list)
                ],
                dim=0,
            )
            log_ar = torch.tensor(
                [math.log(float(fw) / float(fh)) for fw, fh in zip(fw_list, fh_list)],
                device=device,
                dtype=amp_dtype,
            )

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
                        model, text_encoder, tokenizer, wan_vae, wan_mean, wan_std, out_dir, global_step,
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
