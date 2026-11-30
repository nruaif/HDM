"""
Prompt-Residual Binary Visual Tokenizer Trainer (Haruka-Tagger -> 32x12 bits -> Frozen HDM-340M).

Pipeline:
  1. Streams RGB images + Danbooru captions from `Shio-Koube/anima-turbo-512-wds` (0 GB disk)
     or local `.tar` shards (`--local_wds_dir`).
  2. Frozen encoders on GPU:
       - EQ-SDXL-VAE (`KBlueLeaf/HDM-xut-340M-anime/vae`) -> `[B, 4, H/8, W/8]` normalized latents
       - Qwen3-0.6B (`KBlueLeaf/HDM-xut-340M-anime/text_encoder`) -> `[B, L_txt, 1024]` text ctx
       - Haruka-Tagger (`KaraKaraWitch/haruka-tagger`, `eva02_base_patch14_448` backbone) -> `[B, 1025, 768]`
       - Frozen `XUDiT` (`Shio-Koube/HDM-xut-340M-anima-poc/hdm_epoch_002.safetensors`, crisp at 512px)
  3. Trainable `PromptResidualTokenizer` (~10.4M params, ONLY trainable module!):
       - 32 causal queries cross-attend to Haruka's 32x32 spatial + CLS tokens
       - Quantizes to `32 x 12` binary `{0, 1}` bits via STE (`2^12 = 4,096` codes/token, `384` bits total)
       - Applies structured left-to-right prefix masking (`k in 0..32`, replacing `k..31` with `[MASK]`)
       - Projects to `32` tokens of dim `1024` concatenated onto Qwen3 text: `cat([ctx_qwen, res_ctx], dim=1)`
  4. Validation:
       - 4 fixed held-out reference images rendered at 4 masking levels (`k = 0, 4, 16, 32`)
         from the exact same initial noise seed -> labeled 4x5 grid:
         `[Reference GT | k=0 (0b) | k=4 (48b) | k=16 (192b) | k=32 (384b)]`.

Usage:
    python3 -u scripts/train_hdm_haruka_residual.py \
        --hf_repo Shio-Koube/anima-turbo-512-wds \
        --num_shards 50 \
        --batch_size 16 \
        --steps 20000 \
        --val_every 500 \
        --out_dir /data/outputs/hdm_haruka_residual \
        --wandb_project hdm-haruka-residual
"""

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
import urllib.request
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
from diffusers import AutoencoderKL
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import get_token
from PIL import Image, ImageDraw
from safetensors.torch import load_file, save_file
from tqdm import tqdm
from transformers import AutoTokenizer, Qwen3Model

import xut.env
xut.env.TORCH_COMPILE = False
from xut.modules.axial_rope import make_axial_pos_no_cache
from xut.modules.residual_tokenizer import HarukaSpatialExtractor, PromptResidualTokenizer
from xut.xut import XUDiT


VAL_NEG_PROMPT = "worst quality, low quality, bad anatomy, old, early, watermark, signature"


# ---------------------------------------------------------------------------
# 1. Image & Caption Preprocessing (Dual 512px VAE + 448px Haruka Letterbox)
# ---------------------------------------------------------------------------
def composite_rgb(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return img.convert("RGB")


def pil_to_u8_tensor(img: Image.Image) -> torch.Tensor:
    """RGB PIL -> compact uint8 `[3, H, W]` (4x smaller PCIe transfer; VAE & Haruka prep run on GPU)."""
    arr = np.asarray(img, dtype=np.uint8).transpose(2, 0, 1).copy()
    return torch.from_numpy(arr)


def pil_to_haruka_448_u8(img: Image.Image, target_size: int = 448) -> torch.Tensor:
    """Exact `haruka_infer.py` letterbox-pad onto white 448x448 canvas -> uint8 `[3, 448, 448]` (for val refs)."""
    w, h = img.size
    if w != target_size or h != target_size:
        scale = min(target_size / w, target_size / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = img.resize((nw, nh), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (target_size, target_size), (255, 255, 255))
        canvas.paste(resized, ((target_size - nw) // 2, (target_size - nh) // 2))
        img = canvas
    arr = np.asarray(img, dtype=np.uint8).transpose(2, 0, 1).copy()
    return torch.from_numpy(arr)


def normalize_anima_caption(raw: str, tag_shuffle: bool = True, tag_dropout: float = 0.1) -> str:
    tags = [t.strip() for t in raw.split(",") if t.strip()]
    clean = [t[1:] if t.startswith("@") else t for t in tags]
    if tag_shuffle and len(clean) > 2:
        head, tail = clean[:2], clean[2:]
        random.shuffle(tail)
        clean = head + tail
    if tag_dropout > 0.0 and len(clean) > 3:
        kept = [t for t in clean if random.random() > tag_dropout]
        if kept:
            clean = kept
    return ", ".join(clean)


def get_eq_sdxl_stats(vae: AutoencoderKL, device: torch.device, dtype: torch.dtype):
    mean = torch.tensor(vae.config.latents_mean, device=device, dtype=dtype).view(1, -1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device, dtype=dtype).view(1, -1, 1, 1)
    return mean, std


@torch.no_grad()
def decode_eq_sdxl(
    vae: AutoencoderKL, latents: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
) -> list[Image.Image]:
    latents = latents * std + mean
    imgs = torch.cat([vae.decode(z.unsqueeze(0)).sample for z in latents], dim=0)
    imgs = (imgs.float() / 2.0 + 0.5).clamp(0.0, 1.0)
    imgs = (imgs.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype("uint8")
    return [Image.fromarray(arr) for arr in imgs]


# ---------------------------------------------------------------------------
# 2. Zero-Disk Streaming WDS Loader (Yields Dual 512px + 448px + Captions)
# ---------------------------------------------------------------------------
def list_wds_sources(hf_repo: str, local_wds_dir: str, num_shards: int, hf_token: str | None) -> tuple[bool, list[str]]:
    if local_wds_dir and Path(local_wds_dir).is_dir():
        files = sorted(str(p) for p in Path(local_wds_dir).glob("*.tar"))
        assert files, f"No .tar shards found in {local_wds_dir}!"
        return True, (files[:num_shards] if num_shards > 0 else files)
    api = HfApi(token=hf_token)
    files = sorted(
        f for f in api.list_repo_files(repo_id=hf_repo, repo_type="dataset")
        if f.endswith(".tar") and ("data-" in f or "shard" in f)
    )
    assert files, f"No .tar shards found in {hf_repo}!"
    return False, (files[:num_shards] if num_shards > 0 else files)


def _iter_tar_samples(
    is_local: bool,
    hf_repo: str,
    shard_path: str,
    hf_token: str | None = None,
    keep_cache: bool = False,
):
    """
    Fast local/Xet `.tar` reader: downloads via `hf_hub_download` (`HF_XET_HIGH_PERFORMANCE=1`,
    10-30x faster than single-connection urllib HTTP streaming!), reads at NVMe speed, and
    optionally deletes the downloaded blob afterward to stay low-disk.
    """
    pending: dict[str, dict] = {}
    local_tar = shard_path if is_local else hf_hub_download(
        repo_id=hf_repo, filename=shard_path, repo_type="dataset", token=hf_token
    )
    try:
        with tarfile.open(local_tar, "r") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                name = m.name.rsplit("/", 1)[-1]
                if "." not in name:
                    continue
                key, ext = name.rsplit(".", 1)
                ext_l = ext.lower()
                if ext_l not in ("webp", "png", "jpg", "jpeg", "txt"):
                    continue
                item = pending.setdefault(key, {})
                item[ext_l] = tf.extractfile(m).read()
                img_ext = next((e for e in ("webp", "png", "jpg", "jpeg") if e in item), None)
                if img_ext and "txt" in item:
                    img_b, txt_b = item[img_ext], item["txt"]
                    pending.pop(key, None)
                    yield key, img_b, txt_b
    finally:
        if (not is_local) and (not keep_cache):
            try:
                real_p = Path(local_tar).resolve()
                Path(local_tar).unlink(missing_ok=True)
                if real_p != Path(local_tar) and real_p.exists():
                    real_p.unlink(missing_ok=True)
            except Exception:
                pass


def load_or_collect_val_refs(
    out_dir: Path,
    is_local: bool,
    hf_repo: str,
    shard_path: str,
    hf_token: str | None,
    num_refs: int = 4,
    val_res: int = 512,
) -> tuple[list[Image.Image], torch.Tensor, list[str], set[str]]:
    """Load saved 4 validation reference images (or extract 4 square 512x512 refs from shard 0)."""
    ref_dir = out_dir / "val_refs"
    meta_file = ref_dir / "val_refs.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if len(meta) >= num_refs and all((ref_dir / r["file"]).exists() for r in meta[:num_refs]):
            pils, t448, prompts, keys = [], [], [], set()
            for r in meta[:num_refs]:
                im = Image.open(ref_dir / r["file"]).convert("RGB")
                pils.append(im.resize((val_res, val_res), Image.Resampling.LANCZOS))
                t448.append(pil_to_haruka_448_u8(im))
                prompts.append(r["prompt"])
                keys.add(r["key"])
            print(f"[val-refs] Loaded {num_refs} cached reference images from {ref_dir}", flush=True)
            return pils, torch.stack(t448), prompts, keys

    ref_dir.mkdir(parents=True, exist_ok=True)
    pils, t448, prompts, keys, meta = [], [], [], set(), []
    for key, img_b, txt_b in _iter_tar_samples(is_local, hf_repo, shard_path, hf_token=hf_token, keep_cache=True):
        try:
            im = composite_rgb(Image.open(io.BytesIO(img_b)))
            w, h = im.size
            # Prefer square images so the 4x5 validation grid has zero aspect distortion
            if abs(w - h) > 32:
                continue
            cap_raw = txt_b.decode("utf-8", errors="replace").strip()
            if not cap_raw:
                continue
            prompt = normalize_anima_caption(cap_raw, tag_shuffle=False, tag_dropout=0.0)
            fname = f"ref_{len(pils):02d}.png"
            im.save(ref_dir / fname)
            pils.append(im.resize((val_res, val_res), Image.Resampling.LANCZOS))
            t448.append(pil_to_haruka_448_u8(im))
            prompts.append(prompt)
            keys.add(key)
            meta.append({"key": key, "file": fname, "prompt": prompt})
            if len(pils) >= num_refs:
                break
        except Exception:
            continue

    assert len(pils) == num_refs, f"Could not collect {num_refs} validation references from {shard_path}!"
    meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "val_prompts.txt").write_text(
        "\n".join(f"[{i + 1}] {p}" for i, p in enumerate(prompts)), encoding="utf-8"
    )
    print(f"[val-refs] Saved {num_refs} held-out reference images -> {ref_dir}", flush=True)
    return pils, torch.stack(t448), prompts, keys


def stream_u8_ar_batches(
    is_local: bool,
    hf_repo: str,
    shard_paths: list[str],
    batch_size: int,
    hf_token: str | None = None,
    tag_dropout: float = 0.1,
    exclude_keys: set[str] | None = None,
    keep_wds_cache: bool = False,
):
    b_u8: dict[tuple[int, int], list[torch.Tensor]] = defaultdict(list)
    b_cap: dict[tuple[int, int], list[str]] = defaultdict(list)
    order = list(shard_paths)
    exclude = exclude_keys or set()

    while True:
        random.shuffle(order)
        for sp in order:
            try:
                for key, img_b, txt_b in _iter_tar_samples(
                    is_local, hf_repo, sp, hf_token=hf_token, keep_cache=keep_wds_cache
                ):
                    if key in exclude:
                        continue
                    try:
                        im = composite_rgb(Image.open(io.BytesIO(img_b)))
                        w, h = im.size
                        w16, h16 = (w // 16) * 16, (h // 16) * 16
                        if w16 < 64 or h16 < 64:
                            continue
                        im_c = im.crop((0, 0, w16, h16)) if (w != w16 or h != h16) else im
                        t_u8 = pil_to_u8_tensor(im_c)
                        cap_raw = txt_b.decode("utf-8", errors="replace").strip()
                        cap = normalize_anima_caption(cap_raw, tag_shuffle=True, tag_dropout=tag_dropout)
                    except Exception:
                        continue

                    bkey = (h16, w16)
                    b_u8[bkey].append(t_u8)
                    b_cap[bkey].append(cap)
                    if len(b_u8[bkey]) >= batch_size:
                        u8_b = torch.stack(b_u8[bkey][:batch_size])
                        cap_b = b_cap[bkey][:batch_size]
                        del b_u8[bkey][:batch_size]
                        del b_cap[bkey][:batch_size]
                        yield u8_b, cap_b, bkey, math.log(w16 / h16)
            except Exception as e:
                print(f"[stream warn] {sp}: {e}. Moving to next shard.", flush=True)
                continue


def prefetched_u8_batches(
    is_local: bool,
    hf_repo: str,
    shard_paths: list[str],
    batch_size: int,
    tokenizer,
    tok_lock: threading.Lock,
    max_ctx_len: int = 128,
    hf_token: str | None = None,
    tag_dropout: float = 0.1,
    num_workers: int = 4,
    queue_size: int = 12,
    exclude_keys: set[str] | None = None,
    pin_h2d: bool = True,
    keep_wds_cache: bool = False,
):
    """Multi-threaded Xet prefetch + Qwen3 tokenization + compact uint8 pinned staging."""
    q: queue.Queue = queue.Queue(maxsize=queue_size)
    n_workers = max(1, min(num_workers, len(shard_paths)))

    def _worker(w_shards: list[str], wid: int):
        random.seed(1337 + wid)
        gen = stream_u8_ar_batches(
            is_local=is_local,
            hf_repo=hf_repo,
            shard_paths=w_shards,
            batch_size=batch_size,
            hf_token=hf_token,
            tag_dropout=tag_dropout,
            exclude_keys=exclude_keys,
            keep_wds_cache=keep_wds_cache,
        )
        for u8_b, caps, hw_px, log_ar in gen:
            caps_drop = ["" if random.random() < 0.1 else c for c in caps]
            with tok_lock:
                toks = tokenizer(
                    caps_drop,
                    padding="longest",
                    pad_to_multiple_of=8,
                    truncation=True,
                    max_length=max_ctx_len,
                    return_tensors="pt",
                )
            inp_ids = toks.input_ids
            attn_m = toks.attention_mask
            if pin_h2d:
                u8_b = u8_b.pin_memory()
                inp_ids = inp_ids.pin_memory()
                attn_m = attn_m.pin_memory()
            q.put((u8_b, inp_ids, attn_m, hw_px, log_ar))

    for w in range(n_workers):
        threading.Thread(target=_worker, args=(shard_paths[w::n_workers], w), daemon=True).start()

    while True:
        yield q.get()


# ---------------------------------------------------------------------------
# 3. Frozen HDM Loading & 4-Image x 4-Mask-Level Validation Grid
# ---------------------------------------------------------------------------
def clean_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        if k.startswith("model."):
            k = k[len("model."):]
        k = k.replace("._orig_mod.", ".")
        out[k] = v
    return out


def load_frozen_hdm(
    hdm_repo: str,
    hdm_ckpt_repo: str,
    hdm_ckpt_file: str,
    hdm_ckpt_local: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    grad_ckpt: str | bool = False,
    hf_token: str | None = None,
) -> XUDiT:
    cfg_path = hf_hub_download(hdm_repo, "transformer/config.json", token=hf_token)
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    for k in list(cfg.keys()):
        if k.startswith("_"):
            cfg.pop(k)

    model = XUDiT(**cfg)
    if hdm_ckpt_local and Path(hdm_ckpt_local).exists():
        ckpt_path = hdm_ckpt_local
        src = hdm_ckpt_local
    elif hdm_ckpt_repo:
        ckpt_path = hf_hub_download(hdm_ckpt_repo, hdm_ckpt_file, token=hf_token)
        src = f"{hdm_ckpt_repo}/{hdm_ckpt_file}"
    else:
        ckpt_path = hf_hub_download(hdm_repo, "transformer/diffusion_pytorch_model.safetensors", token=hf_token)
        src = hdm_repo

    state_dict = clean_state_dict(load_file(ckpt_path, device="cpu"))
    model.load_state_dict(state_dict, strict=True)
    model.set_grad_ckpt(grad_ckpt)
    model.to(device=device, dtype=amp_dtype).eval().requires_grad_(False)
    print(f"[hdm] Loaded FROZEN EQ-SDXL XUDiT-340M from {src} (dtype={amp_dtype}, grad_ckpt={grad_ckpt})", flush=True)
    return model


@torch.no_grad()
def run_masked_residual_validation(
    hdm_model: XUDiT,
    haruka: HarukaSpatialExtractor,
    res_tok: PromptResidualTokenizer,
    text_encoder: nn.Module,
    tokenizer,
    vae: AutoencoderKL,
    vae_mean: torch.Tensor,
    vae_std: torch.Tensor,
    gt_pils: list[Image.Image],
    val_imgs_448: torch.Tensor,
    val_prompts: list[str],
    mask_levels: list[int],
    out_dir: Path,
    step: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    val_res: int = 512,
    num_steps: int = 24,
    cfg_scale: float = 3.5,
    tread_gamma2: float = 0.5,
    seed: int = 42,
) -> tuple[Path, dict[str, float]]:
    """
    Generate 4 validation images across 4 left-to-right masking levels (e.g. k = 0, 4, 16, 32)
    from the exact same initial noise seed -> labeled 4x5 grid: `[GT | k0 | k1 | k2 | k3]`.
    """
    haruka_was_train = haruka.training
    haruka.eval()
    res_tok.eval()
    n_img = len(val_prompts)
    neg_prompts = [VAL_NEG_PROMPT] * n_img

    pos_tok = tokenizer(val_prompts, padding="longest", pad_to_multiple_of=8, truncation=True, max_length=128, return_tensors="pt")
    neg_tok = tokenizer(neg_prompts, padding="longest", pad_to_multiple_of=8, truncation=True, max_length=128, return_tensors="pt")

    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        pos_qwen = text_encoder(
            input_ids=pos_tok.input_ids.to(device),
            attention_mask=pos_tok.attention_mask.to(device),
            use_cache=False,
        ).last_hidden_state
        neg_qwen = text_encoder(
            input_ids=neg_tok.input_ids.to(device),
            attention_mask=neg_tok.attention_mask.to(device),
            use_cache=False,
        ).last_hidden_state
        haruka_feats = haruka(val_imgs_448.to(device))
        bits, probs, _ = res_tok.encode_bits(haruka_feats)
        res_uncond = res_tok.decode_masked(bits, torch.zeros(n_img, dtype=torch.long, device=device))

    bit_stats = {
        "val/bit_active_rate": float(bits.float().mean().item()),
        "val/bit_std": float(bits.float().std(dim=0).mean().item()),
        "val/prob_confidence": float((probs.float() - 0.5).abs().mean().item() * 2.0),
    }

    lat_h, lat_w = val_res // 8, val_res // 8
    gen = torch.Generator(device=device).manual_seed(seed)
    z_init = torch.randn((n_img, 4, lat_h, lat_w), generator=gen, device=device, dtype=torch.float32)
    aspect_ratio = torch.zeros(n_img, device=device, dtype=amp_dtype)
    pos_map = make_axial_pos_no_cache(lat_h // 2, lat_w // 2, device=device, dtype=amp_dtype)[None].expand(n_img, -1, -1)
    uncond_ctx = torch.cat([neg_qwen, res_uncond], dim=1)

    cols_imgs: list[list[Image.Image]] = [gt_pils]
    dt = 1.0 / num_steps

    for k in mask_levels:
        k_t = torch.full((n_img,), int(k), dtype=torch.long, device=device)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            res_cond = res_tok.decode_masked(bits, k_t)
        cond_ctx = torch.cat([pos_qwen, res_cond], dim=1)

        z = z_init.clone()
        t_val = 1.0
        for _ in range(num_steps):
            t = torch.full((n_img,), t_val, device=device, dtype=amp_dtype)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                cond = hdm_model(
                    z.to(amp_dtype), t, ctx=cond_ctx.to(amp_dtype),
                    pos_map=pos_map, addon_info=aspect_ratio, tread_rate=0.0,
                ).float()
                uncond = hdm_model(
                    z.to(amp_dtype), t, ctx=uncond_ctx.to(amp_dtype),
                    pos_map=pos_map, addon_info=aspect_ratio, tread_rate=tread_gamma2,
                ).float()
            z = z - dt * (uncond + cfg_scale * (cond - uncond))
            t_val -= dt

        cols_imgs.append(decode_eq_sdxl(vae, z.to(vae_mean.dtype), vae_mean, vae_std))

    # Build labeled (n_img rows) x (1 + len(mask_levels) cols) grid
    header_h = 44
    n_cols = 1 + len(mask_levels)
    grid = Image.new("RGB", (val_res * n_cols, header_h + val_res * n_img), (18, 18, 22))
    draw = ImageDraw.Draw(grid)
    headers = ["Reference (GT)"] + [
        f"k={k}/{res_tok.num_tokens} ({k * res_tok.bits_per_token} bits)" for k in mask_levels
    ]
    for c_idx, title in enumerate(headers):
        draw.text((c_idx * val_res + 14, 14), title, fill=(240, 240, 245))
        for r_idx in range(n_img):
            grid.paste(cols_imgs[c_idx][r_idx], (c_idx * val_res, header_h + r_idx * val_res))

    grid_jpg = out_dir / f"val_step_{step:06d}_grid.jpg"
    grid.save(grid_jpg, "JPEG", quality=90, optimize=True)
    print(
        f"[val] Saved {n_img}x{n_cols} residual grid (levels={mask_levels}, "
        f"active={bit_stats['val/bit_active_rate']:.2f}, std={bit_stats['val/bit_std']:.2f}) -> {grid_jpg}",
        flush=True,
    )
    res_tok.train()
    if haruka_was_train:
        haruka.train()
    return grid_jpg, bit_stats


# ---------------------------------------------------------------------------
# 4. CLI & Main Training Loop
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Haruka-Tagger 32x12 Binary Prompt-Residual Tokenizer on Frozen HDM-340M")
    p.add_argument("--hf_repo", type=str, default="Shio-Koube/anima-turbo-512-wds")
    p.add_argument("--local_wds_dir", type=str, default="", help="Optional local folder of .tar shards")
    p.add_argument("--num_shards", type=int, default=50, help="Number of WDS shards (50 = 250k images)")
    p.add_argument("--hdm_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime")
    p.add_argument("--hdm_ckpt_repo", type=str, default="Shio-Koube/HDM-xut-340M-anima-poc", help="HF repo for 512px EQ-SDXL checkpoint (set '' for base hdm_repo)")
    p.add_argument("--hdm_ckpt_file", type=str, default="hdm_epoch_002.safetensors")
    p.add_argument("--hdm_ckpt_local", type=str, default="", help="Optional local .safetensors for frozen HDM backbone")
    p.add_argument("--haruka_repo", type=str, default="KaraKaraWitch/haruka-tagger")
    p.add_argument("--haruka_weights", type=str, default="", help="Optional local path to haruka-tagger.safetensors")
    p.add_argument("--train_haruka", action="store_true", default=True, help="Unfreeze & jointly fine-tune Haruka EVA02-448 backbone (default True)")
    p.add_argument("--freeze_haruka", dest="train_haruka", action="store_false", help="Freeze Haruka EVA02-448 backbone")
    p.add_argument("--haruka_lr", type=float, default=5e-5, help="Learning rate for Haruka EVA02 backbone when --train_haruka is enabled (default 0.1x tokenizer lr)")
    p.add_argument("--haruka_grad_ckpt", action="store_true", default=False, help="Enable gradient checkpointing inside Haruka EVA02 backbone")
    # Tokenizer architecture (32 tokens x 12 binary bits = 384 bits, 2^12 = 4096 codes/token)
    p.add_argument("--num_tokens", type=int, default=32, help="Number of ordered binary residual tokens")
    p.add_argument("--bits_per_token", type=int, default=12, help="Binary {0,1} channels per token (12 => 2^12=4096 codes/token)")
    p.add_argument("--enc_dim", type=int, default=512)
    p.add_argument("--enc_layers", type=int, default=2)
    p.add_argument("--dec_layers", type=int, default=1)
    p.add_argument("--p_mask_zero", type=float, default=0.15, help="Prob of masking all tokens (k=0, pure text)")
    p.add_argument("--p_mask_full", type=float, default=0.15, help="Prob of keeping all tokens (k=num_tokens)")
    p.add_argument("--balance_weight", type=float, default=0.25, help="Bit-utilization balance + variance hinge loss weight (prevents constant/dead bits)")
    # Training
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--tread_rate", type=float, default=0.5, help="TREAD drop rate during training through frozen HDM")
    p.add_argument("--tread_grid_size", type=int, default=4)
    p.add_argument("--tag_dropout", type=float, default=0.1)
    p.add_argument("--max_ctx_len", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--queue_size", type=int, default=12)
    p.add_argument("--keep_wds_cache", action="store_true", default=False, help="Keep downloaded .tar shards in HF_HOME cache (faster multi-epoch if disk permits)")
    p.add_argument("--grad_ckpt", type=str, default="false", choices=["false", "half", "true"], help="Optional grad ckpt on frozen HDM")
    p.add_argument("--compile", action="store_true", default=True)
    p.add_argument("--no_compile", dest="compile", action="store_false")
    p.add_argument("--compile_te", action="store_true", default=True)
    p.add_argument("--no_compile_te", dest="compile_te", action="store_false")
    p.add_argument("--compile_encoders", action="store_true", default=True, help="torch.compile frozen VAE encoder + Haruka EVA02 backbone for ~2x speedup")
    p.add_argument("--no_compile_encoders", dest="compile_encoders", action="store_false")
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--resume", type=str, default="", help="Optional haruka_residual_*.safetensors to resume")
    # Validation: 4 images x 4 masking levels
    p.add_argument("--val_num_images", type=int, default=4)
    p.add_argument("--val_mask_levels", type=str, default="0,4,16,32", help="4 left-to-right token counts to show in val grid")
    p.add_argument("--val_res", type=int, default=512)
    p.add_argument("--val_steps", type=int, default=24)
    p.add_argument("--val_cfg", type=float, default=3.5)
    p.add_argument("--val_tread_gamma2", type=float, default=0.5)
    p.add_argument("--val_every", type=int, default=500)
    p.add_argument("--val_every_minutes", type=float, default=30.0)
    p.add_argument("--val_step0", action="store_true", default=True)
    p.add_argument("--no_val_step0", dest="val_step0", action="store_false")
    p.add_argument("--save_every", type=int, default=2000)
    p.add_argument("--save_every_minutes", type=float, default=60.0)
    p.add_argument("--out_dir", type=str, default="./outputs/hdm_haruka_residual")
    p.add_argument("--wandb_project", type=str, default="")
    p.add_argument("--wandb_run_name", type=str, default="")
    p.add_argument("--wandb_run_id", type=str, default="")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        bf16_ok = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(device)[0] >= 8
        amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    else:
        amp_dtype = torch.float32
        vram_gb = 0.0

    grad_ckpt = True if args.grad_ckpt == "true" else ("half" if args.grad_ckpt == "half" else False)
    mask_levels = [int(x.strip()) for x in args.val_mask_levels.split(",") if x.strip()]
    for k in mask_levels:
        assert 0 <= k <= args.num_tokens, f"Mask level {k} outside [0, {args.num_tokens}]"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or get_token()
    print(
        f"Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'} ({vram_gb:.1f} GB) | "
        f"AMP={amp_dtype} | tokens={args.num_tokens}x{args.bits_per_token}b ({args.num_tokens * args.bits_per_token} bits) | "
        f"val_mask_levels={mask_levels}",
        flush=True,
    )

    wb = None
    if args.wandb_project:
        import wandb
        wb_kwargs = dict(project=args.wandb_project, name=args.wandb_run_name or None, config=vars(args))
        if args.wandb_run_id:
            wb_kwargs["id"] = args.wandb_run_id
            wb_kwargs["resume"] = "allow"
        wb = wandb.init(**wb_kwargs)
        print(f"W&B run initialized: {wb.url}", flush=True)

    # 1. List WDS shards & collect 4 held-out square validation reference images
    is_local, shard_paths = list_wds_sources(args.hf_repo, args.local_wds_dir, args.num_shards, hf_token)
    gt_pils, val_imgs_448, val_prompts, val_keys = load_or_collect_val_refs(
        out_dir, is_local, args.hf_repo, shard_paths[0], hf_token,
        num_refs=args.val_num_images, val_res=args.val_res,
    )

    # 2. Load frozen EQ-SDXL-VAE, frozen Qwen3-0.6B, frozen Haruka-Tagger, frozen XUDiT
    vae = AutoencoderKL.from_pretrained(args.hdm_repo, subfolder="vae", torch_dtype=amp_dtype, token=hf_token).to(
        device=device, memory_format=torch.channels_last
    ).eval().requires_grad_(False)
    vae_mean, vae_std = get_eq_sdxl_stats(vae, device, amp_dtype)

    tokenizer = AutoTokenizer.from_pretrained(args.hdm_repo, subfolder="tokenizer", token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    text_encoder = Qwen3Model.from_pretrained(
        args.hdm_repo, subfolder="text_encoder", torch_dtype=amp_dtype, token=hf_token
    ).to(device).eval().requires_grad_(False)

    # Grab Qwen3's neutral <pad> hidden state BEFORE compiling text_encoder
    with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        pad_tok = tokenizer([""], padding="max_length", max_length=8, return_tensors="pt")
        qwen_pad_vec = text_encoder(
            input_ids=pad_tok.input_ids.to(device),
            attention_mask=pad_tok.attention_mask.to(device),
            use_cache=False,
        ).last_hidden_state[0, -1].detach()

    if args.compile_te and device.type == "cuda":
        from torch import _dynamo
        _dynamo.config.cache_size_limit = max(getattr(_dynamo.config, "cache_size_limit", 8), 64)
        print("Compiling frozen Qwen3-0.6B (dynamic=True)...", flush=True)
        text_encoder = torch.compile(text_encoder, mode="default", dynamic=True)

    haruka_w = args.haruka_weights if (args.haruka_weights and Path(args.haruka_weights).exists()) else hf_hub_download(
        args.haruka_repo, "haruka-tagger.safetensors", token=hf_token
    )
    haruka = HarukaSpatialExtractor(
        weights_path=haruka_w,
        trainable=args.train_haruka,
        grad_ckpt=args.haruka_grad_ckpt,
    )
    if args.train_haruka:
        # Keep FP32 master weights for clean BF16 autocast + AdamW updates
        haruka = haruka.to(device=device, dtype=torch.float32)
    else:
        haruka = haruka.to(device=device, dtype=amp_dtype)
    print(
        f"[haruka] Loaded {'TRAINABLE (FP32 master, lr=' + f'{args.haruka_lr:.1e})' if args.train_haruka else 'FROZEN'} "
        f"EVA02-Base-448 backbone from {args.haruka_repo} (feat_dim={haruka.embed_dim})",
        flush=True,
    )
    if args.compile_encoders and device.type == "cuda":
        from torch import _dynamo
        _dynamo.config.cache_size_limit = max(getattr(_dynamo.config, "cache_size_limit", 8), 64)
        print("Compiling frozen EQ-SDXL VAE encoder (dynamic=True) + Haruka EVA02-448 backbone...", flush=True)
        vae.encoder = torch.compile(vae.encoder, mode="default", dynamic=True)
        haruka.backbone = torch.compile(haruka.backbone, mode="default")

    hdm_model = load_frozen_hdm(
        args.hdm_repo, args.hdm_ckpt_repo, args.hdm_ckpt_file, args.hdm_ckpt_local,
        device=device, amp_dtype=amp_dtype, grad_ckpt=grad_ckpt, hf_token=hf_token,
    )
    if getattr(hdm_model, "use_tread", False):
        hdm_model.dropout_ratio = args.tread_rate
        hdm_model.tread_grid_size = args.tread_grid_size
    if args.compile and device.type == "cuda":
        print("Compiling frozen XUDiT blocks (dynamic=True)...", flush=True)
        hdm_model.compile_blocks(mode="default", dynamic=True)

    # 3. Build trainable PromptResidualTokenizer (32 x 12 bits)
    res_tok = PromptResidualTokenizer(
        in_dim=haruka.embed_dim,
        ctx_dim=int(hdm_model.ctx_dim),
        num_tokens=args.num_tokens,
        bits_per_token=args.bits_per_token,
        enc_dim=args.enc_dim,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
    ).to(device)
    res_tok.init_neutral_token_from_qwen(qwen_pad_vec)

    start_step = 0
    if args.resume and Path(args.resume).exists():
        ckpt_sd = clean_state_dict(load_file(args.resume, device="cpu"))
        has_prefixed = any(k.startswith("res_tok.") for k in ckpt_sd)
        if has_prefixed:
            res_sd = {k[len("res_tok.") :]: v for k, v in ckpt_sd.items() if k.startswith("res_tok.")}
            har_sd = {k[len("haruka.") :]: v for k, v in ckpt_sd.items() if k.startswith("haruka.")}
            missing, unexpected = res_tok.load_state_dict(res_sd, strict=False)
            assert not missing and all(k == "bit_head.1.bias" for k in unexpected), (
                f"Resume res_tok mismatch: missing={missing}, unexpected={unexpected}"
            )
            if har_sd:
                har_target = getattr(haruka.backbone, "_orig_mod", haruka.backbone)
                bb_sd = {k[len("backbone.") :]: v for k, v in har_sd.items() if k.startswith("backbone.")}
                if bb_sd:
                    har_target.load_state_dict(bb_sd, strict=True)
        else:
            missing, unexpected = res_tok.load_state_dict(ckpt_sd, strict=False)
            assert not missing and all(k == "bit_head.1.bias" for k in unexpected), (
                f"Resume mismatch: missing={missing}, unexpected={unexpected}"
            )
        st_json = out_dir / "train_state.json"
        if st_json.exists():
            start_step = int(json.loads(st_json.read_text(encoding="utf-8")).get("step", 0))
        print(f"[resume] Loaded checkpoint from {args.resume} (start_step={start_step})", flush=True)

    tok_decay = [p for p in res_tok.parameters() if p.requires_grad and p.ndim >= 2]
    tok_nodecay = [p for p in res_tok.parameters() if p.requires_grad and p.ndim < 2]
    param_groups = [
        {"params": tok_decay, "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": tok_nodecay, "lr": args.lr, "weight_decay": 0.0},
    ]
    all_trainable_params = list(tok_decay) + list(tok_nodecay)
    if args.train_haruka:
        har_decay = [p for p in haruka.parameters() if p.requires_grad and p.ndim >= 2]
        har_nodecay = [p for p in haruka.parameters() if p.requires_grad and p.ndim < 2]
        param_groups.extend([
            {"params": har_decay, "lr": args.haruka_lr, "weight_decay": args.weight_decay},
            {"params": har_nodecay, "lr": args.haruka_lr, "weight_decay": 0.0},
        ])
        all_trainable_params.extend(har_decay)
        all_trainable_params.extend(har_nodecay)

    n_tok = sum(p.numel() for p in res_tok.parameters() if p.requires_grad)
    n_har = sum(p.numel() for p in haruka.parameters() if p.requires_grad)
    print(
        f"[trainable] PromptResidualTokenizer={n_tok / 1e6:.2f}M (lr={args.lr:.1e}) | "
        f"Haruka EVA02={n_har / 1e6:.2f}M (lr={args.haruka_lr:.1e}) | "
        f"Total={(n_tok + n_har) / 1e6:.2f}M (HDM + Qwen3 + VAE 100% FROZEN)",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        param_groups, lr=args.lr, betas=(0.9, 0.98), fused=(device.type == "cuda"),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    pos_map_cache: dict[tuple[int, int], torch.Tensor] = {}

    def get_pos_map(h_px: int, w_px: int, b: int) -> torch.Tensor:
        key = (h_px // 16, w_px // 16)
        pm = pos_map_cache.get(key)
        if pm is None:
            pm = make_axial_pos_no_cache(key[0], key[1], device=device, dtype=amp_dtype)
            pos_map_cache[key] = pm
        return pm.unsqueeze(0).expand(b, -1, -1)

    tok_lock = threading.Lock()
    last_val_t = time.time()
    last_save_t = time.time()

    def _do_val(step_idx: int):
        nonlocal last_val_t
        with tok_lock:
            grid_path, bstats = run_masked_residual_validation(
                hdm_model, haruka, res_tok, text_encoder, tokenizer,
                vae, vae_mean, vae_std,
                gt_pils, val_imgs_448, val_prompts, mask_levels,
                out_dir, step_idx, device, amp_dtype,
                val_res=args.val_res, num_steps=args.val_steps,
                cfg_scale=args.val_cfg, tread_gamma2=args.val_tread_gamma2,
                seed=args.seed,
            )
        if wb is not None:
            import wandb
            payload = {"val/grid": wandb.Image(str(grid_path), caption=f"Step {step_idx} | levels={mask_levels}")}
            payload.update(bstats)
            wb.log(payload, step=step_idx)
        last_val_t = time.time()

    def _save_ckpt(tag: str, step_idx: int):
        nonlocal last_save_t
        sd = {f"res_tok.{k}": v.detach().cpu() for k, v in clean_state_dict(res_tok.state_dict()).items()}
        if args.train_haruka:
            for k, v in clean_state_dict(haruka.state_dict()).items():
                sd[f"haruka.{k}"] = v.detach().cpu()
        latest_p = out_dir / "haruka_residual_latest.safetensors"
        tmp_p = out_dir / "haruka_residual_latest.safetensors.tmp"
        save_file(sd, str(tmp_p))
        os.replace(tmp_p, latest_p)

        tag_p = out_dir / f"haruka_residual_{tag}.safetensors"
        tag_tmp = out_dir / f"haruka_residual_{tag}.safetensors.tmp"
        save_file(sd, str(tag_tmp))
        os.replace(tag_tmp, tag_p)

        st_tmp = out_dir / "train_state.json.tmp"
        st_tmp.write_text(
            json.dumps(
                {
                    "step": step_idx,
                    "tag": tag,
                    "latest": latest_p.name,
                    "num_tokens": args.num_tokens,
                    "bits_per_token": args.bits_per_token,
                    "train_haruka": args.train_haruka,
                    "val_mask_levels": mask_levels,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(st_tmp, out_dir / "train_state.json")
        last_save_t = time.time()
        print(f"[ckpt] Saved {tag_p.name} ({tag_p.stat().st_size / 1e6:.1f} MB) at step {step_idx}", flush=True)

    if args.val_step0 and start_step == 0:
        _do_val(0)

    # 4. Start fast Xet + compact uint8 prefetcher & train!
    data_iter = prefetched_u8_batches(
        is_local=is_local,
        hf_repo=args.hf_repo,
        shard_paths=shard_paths,
        batch_size=args.batch_size,
        tokenizer=tokenizer,
        tok_lock=tok_lock,
        max_ctx_len=args.max_ctx_len,
        hf_token=hf_token,
        tag_dropout=args.tag_dropout,
        num_workers=args.num_workers,
        queue_size=args.queue_size,
        exclude_keys=val_keys,
        pin_h2d=(device.type == "cuda"),
        keep_wds_cache=args.keep_wds_cache,
    )

    res_tok.train()
    if args.train_haruka:
        haruka.train()
    zero_gpu = torch.zeros((), device=device, dtype=torch.float32)
    win_fm, win_bal, win_act, win_std, win_cnt = zero_gpu, zero_gpu, zero_gpu, zero_gpu, 0
    win_wait_s = 0.0
    ema_fm = None
    t0 = time.time()
    log_every = max(1, args.log_every)

    pbar = tqdm(range(start_step + 1, args.steps + 1), desc="Haruka Residual 32x12b")
    for step in pbar:
        optimizer.zero_grad(set_to_none=True)
        step_fm, step_bal, step_act, step_std = zero_gpu, zero_gpu, zero_gpu, zero_gpu
        scale = 1.0 / args.grad_accum

        for _ in range(args.grad_accum):
            tw0 = time.time()
            u8_b, inp_ids, attn_m, hw_px, log_ar = next(data_iter)
            win_wait_s += time.time() - tw0
            h_px, w_px = hw_px
            b = u8_b.shape[0]

            with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                imgs_u8 = u8_b.to(device=device, non_blocking=True)
                imgs_vae = (imgs_u8.to(dtype=amp_dtype) / 127.5 - 1.0).contiguous(memory_format=torch.channels_last)
                latents = ((vae.encode(imgs_vae).latent_dist.sample() - vae_mean) / vae_std).float()

                ctx_qwen = text_encoder(
                    input_ids=inp_ids.to(device, non_blocking=True),
                    attention_mask=attn_m.to(device, non_blocking=True),
                    use_cache=False,
                ).last_hidden_state

            pos_map = get_pos_map(h_px, w_px, b)
            log_ars = torch.full((b,), log_ar, device=device, dtype=amp_dtype)

            noise = torch.randn_like(latents, dtype=torch.float32)
            t = torch.sigmoid(torch.randn(b, 1, 1, 1, device=device))
            noisy = t * noise + (1.0 - t) * latents
            target = noise - latents

            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                # GPU 448x448 letterbox + compiled EVA02-Base-448 (trainable when --train_haruka!)
                har_feats = haruka(imgs_u8)
                tok_out = res_tok(har_feats, p_zero=args.p_mask_zero, p_full=args.p_mask_full)
                ctx_full = torch.cat([ctx_qwen, tok_out["res_ctx"].to(ctx_qwen.dtype)], dim=1)
                pred = hdm_model(
                    noisy.to(amp_dtype),
                    t.view(b).to(amp_dtype),
                    ctx=ctx_full,
                    pos_map=pos_map,
                    addon_info=log_ars,
                    tread_rate=args.tread_rate,
                )

            fm_loss = F.mse_loss(pred.float(), target)
            bal_loss = tok_out["balance_loss"]
            loss = (fm_loss + args.balance_weight * bal_loss) * scale
            scaler.scale(loss).backward()

            step_fm = step_fm + fm_loss.detach() * scale
            step_bal = step_bal + bal_loss.detach() * scale
            bits_d = tok_out["bits"].detach().float()
            step_act = step_act + bits_d.mean() * scale
            step_std = step_std + bits_d.std(dim=0).mean() * scale

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(all_trainable_params, args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        win_fm = win_fm + step_fm
        win_bal = win_bal + step_bal
        win_act = win_act + step_act
        win_std = win_std + step_std
        win_cnt += 1

        if win_cnt >= log_every or step == args.steps:
            avg_fm = float((win_fm / win_cnt).item())
            avg_bal = float((win_bal / win_cnt).item())
            avg_act = float((win_act / win_cnt).item())
            avg_std = float((win_std / win_cnt).item())
            alpha = 1.0 - (0.98 ** win_cnt)
            ema_fm = avg_fm if ema_fm is None else (1.0 - alpha) * ema_fm + alpha * avg_fm
            img_s = ((step - start_step) * args.batch_size * args.grad_accum) / max(1e-3, time.time() - t0)
            wait_ms = (win_wait_s / win_cnt) * 1000.0
            pbar.set_postfix(fm=f"{avg_fm:.4f}", ema=f"{ema_fm:.4f}", act=f"{avg_act:.2f}", bstd=f"{avg_std:.2f}", wait=f"{wait_ms:.0f}ms", img_s=f"{img_s:.1f}")
            if wb is not None:
                wb.log(
                    {
                        "train/fm_loss": avg_fm,
                        "train/ema_loss": ema_fm,
                        "train/balance_loss": avg_bal,
                        "bits/active_rate": avg_act,
                        "bits/batch_std": avg_std,
                        "train/data_wait_ms": wait_ms,
                        "train/img_s": img_s,
                    },
                    step=step,
                )
            win_fm, win_bal, win_act, win_std, win_cnt = zero_gpu, zero_gpu, zero_gpu, zero_gpu, 0
            win_wait_s = 0.0

        now = time.time()
        val_due = (args.val_every > 0 and step % args.val_every == 0) or (
            args.val_every_minutes > 0 and (now - last_val_t) >= args.val_every_minutes * 60.0
        )
        if val_due:
            _do_val(step)

        save_due = (args.save_every > 0 and step % args.save_every == 0) or (
            args.save_every_minutes > 0 and (time.time() - last_save_t) >= args.save_every_minutes * 60.0
        )
        if save_due:
            _save_ckpt(f"step_{step:06d}", step)

    _save_ckpt("final", args.steps)
    print(f"Done in {time.time() - t0:.1f}s! Checkpoints & 4x5 grids in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
