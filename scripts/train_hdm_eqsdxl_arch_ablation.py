"""
EQ-SDXL-VAE Architecture Ablation Trainer for HDM (XUDiT-340M, native 4ch p=2).

Isolates architecture changes from the FLUX.2 VAE change by training on native
EQ-SDXL 4ch latents (`Shio-Koube/anima-turbo-512-eqsdxl-latents`) with the OG
unshifted Flow Matching timestep schedule, while keeping ALL architecture and
training upgrades:
  - First-4 separate-attention MMDiT layers (`--mmdit_layers 4`, `--mmdit_separate_attn` / `--mmdit_joint_attn`)
  - 3-layer Qwen3-0.6B extraction (`--te_layers 10,19,28`) with zero-loss `ctx_proj` init
  - Optional Gemma-4-E2B Tag PLE (`--tag_ple`, opt-in, SparseAdam)
  - Cautious Weight Decay (`CautiousAdamW`, arXiv:2510.12402v2) + muP LR
  - Stratified 4x4 Grid TREAD Drop + `tread_gamma2=0.5`
  - Async tokenized pinned prefetch, deferred GPU loss sync, `torch.compile` on XUDiT & Qwen3
  - OG unshifted Logit-Normal(0, 1) training & uniform linear Euler validation

Usage (250k pre-encoded EQ-SDXL shards, downloads ~11.8 GB directly, 0 VAE encoding time):
    python3 -u scripts/train_hdm_eqsdxl_arch_ablation.py \
        --latents_repo Shio-Koube/anima-turbo-512-eqsdxl-latents \
        --num_shards 50 \
        --cache_dir /data/HDM/anima_eqsdxl_latents \
        --epochs 100 \
        --batch_size 16 \
        --val_every_minutes 60 \
        --save_every_minutes 60 \
        --out_dir /data/outputs/hdm_eqsdxl_arch_ablation \
        --wandb_project hdm-flux2-poc \
        --wandb_run_name eqsdxl-50sh-mmdit4-te3-ogt
"""

import argparse
import io
import json
import math
import os
import queue
import random
import re
import shutil
import sys
import tarfile
import threading
import time
from collections import defaultdict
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
from diffusers import AutoencoderKL
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import get_token
from PIL import Image
from safetensors.torch import load_file, save_file
from tqdm import tqdm
from transformers import AutoTokenizer, Qwen3Model

import xut.env
xut.env.TORCH_COMPILE = False
from xut.modules.axial_rope import make_axial_pos_no_cache
from xut.modules.tag_ple import DanbooruTagVocab
from xut.optim import CautiousAdamW
from xut.xut import XUDiT


VAL_PROMPTS = [
    (
        "1girl, solo, silver hair, blue eyes, white sundress, sunflower field, "
        "blue sky, clouds, wind, smile, looking at viewer, masterpiece, newest, general, safe"
    ),
    (
        "1girl, solo, witch hat, library, floating books, warm candlelight, "
        "cozy atmosphere, detailed background, masterpiece, newest, general, safe"
    ),
    (
        "1girl, solo, school uniform, standing on train station platform, sunset, "
        "golden hour, lens flare, anime scenery, masterpiece, newest, general, safe"
    ),
    (
        "1boy, 1girl, sitting at a cafe table, coffee cups, rain outside window, "
        "warm indoor lighting, slice of life, masterpiece, newest, general, safe"
    ),
]
VAL_NEG_PROMPT = "worst quality, low quality, bad anatomy, old, early, watermark, signature"


# ---------------------------------------------------------------------------
# 1. Native EQ-SDXL-VAE Helpers & Pre-Encoded Latent Download / Fallback Cache
# ---------------------------------------------------------------------------
def get_eq_sdxl_stats(vae: AutoencoderKL, device: torch.device, dtype: torch.dtype):
    mean = torch.tensor(vae.config.latents_mean, device=device, dtype=dtype).view(1, -1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device, dtype=dtype).view(1, -1, 1, 1)
    return mean, std


@torch.no_grad()
def decode_eq_sdxl(
    vae: AutoencoderKL, latents: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
) -> list[Image.Image]:
    """normalized [B, 4, H/8, W/8] -> list of PIL.Image."""
    latents = latents * std + mean
    imgs = torch.cat([vae.decode(z.unsqueeze(0)).sample for z in latents], dim=0)
    imgs = (imgs.float() / 2.0 + 0.5).clamp(0.0, 1.0)
    imgs = (imgs.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype("uint8")
    return [Image.fromarray(arr) for arr in imgs]


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.array(img.convert("RGB"), dtype=np.uint8, copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 127.5 - 1.0


def normalize_anima_caption(raw: str, tag_shuffle: bool = True, tag_dropout: float = 0.1) -> str:
    """Convert Anima `@artist` tags to HDM-style `artist` tags, with optional shuffle/dropout."""
    tags = [t.strip() for t in raw.split(",") if t.strip()]
    clean = [t[1:] if t.startswith("@") else t for t in tags]
    if tag_shuffle and len(clean) > 2:
        head = clean[:2]
        tail = clean[2:]
        random.shuffle(tail)
        clean = head + tail
    if tag_dropout > 0.0 and len(clean) > 3:
        kept = [t for t in clean if random.random() > tag_dropout]
        if kept:
            clean = kept
    return ", ".join(clean)


def fetch_preencoded_eqsdxl_shards(
    latents_repo: str,
    cache_dir: Path,
    num_shards: int,
    hf_token: str | None = None,
    workers: int = 4,
) -> list[tuple[Path, Path]]:
    """Download pre-encoded EQ-SDXL shards directly from HF (skips already-cached files)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=hf_token)
    files = set(api.list_repo_files(repo_id=latents_repo, repo_type="dataset"))
    stems = sorted(
        f[: -len("_latents.safetensors")]
        for f in files
        if f.endswith("_latents.safetensors") and f"{f[: -len('_latents.safetensors')]}_meta.json" in files
    )
    assert stems, f"No pre-encoded EQ-SDXL shard pairs found in {latents_repo}!"
    if num_shards > 0:
        stems = stems[:num_shards]

    todo: list[str] = []
    pairs: list[tuple[Path, Path]] = []
    for st in stems:
        lp = cache_dir / f"{st}_latents.safetensors"
        mp = cache_dir / f"{st}_meta.json"
        pairs.append((lp, mp))
        if not lp.exists():
            todo.append(f"{st}_latents.safetensors")
        if not mp.exists():
            todo.append(f"{st}_meta.json")

    if not todo:
        print(f"[eq-cache] All {len(pairs)} EQ-SDXL shards already cached in {cache_dir}.", flush=True)
        return pairs

    print(
        f"[eq-cache] Downloading {len(todo)} missing file(s) ({len(pairs)} shards total) "
        f"from {latents_repo} -> {cache_dir}...",
        flush=True,
    )
    t0 = time.time()

    def _dl(fname: str):
        dst = cache_dir / fname
        if dst.exists():
            return
        src = hf_hub_download(repo_id=latents_repo, filename=fname, repo_type="dataset", token=hf_token)
        tmp = cache_dir / f"{fname}.tmp"
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(tqdm(pool.map(_dl, todo), total=len(todo), desc="Downloading EQ-SDXL latents"))
    print(f"[eq-cache] Ready: {len(pairs)} shards in {time.time() - t0:.1f}s.", flush=True)
    return pairs


@torch.no_grad()
def encode_wds_to_eqsdxl_shards(
    hf_repo: str,
    cache_dir: Path,
    num_shards: int,
    vae: AutoencoderKL,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
    hf_token: str | None = None,
    vae_batch_size: int = 32,
) -> list[tuple[Path, Path]]:
    """Fallback encoder if `--latents_repo ""` is passed: streams WDS `.tar` -> EQ-SDXL FP16 latents."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=hf_token)
    tar_files = sorted(
        f for f in api.list_repo_files(repo_id=hf_repo, repo_type="dataset")
        if f.endswith(".tar") and ("data-" in f or "shard" in f)
    )
    if num_shards > 0:
        tar_files = tar_files[:num_shards]
    assert tar_files, f"No .tar shards found in {hf_repo}!"

    pairs: list[tuple[Path, Path]] = []
    todo: list[str] = []
    for rp in tar_files:
        st = Path(rp).stem
        lp, mp = cache_dir / f"{st}_latents.safetensors", cache_dir / f"{st}_meta.json"
        if lp.exists() and mp.exists():
            pairs.append((lp, mp))
        else:
            todo.append(rp)
    if not todo:
        return pairs

    vae.to(device=device, memory_format=torch.channels_last)
    for idx, rp in enumerate(todo):
        st = Path(rp).stem
        lp, mp = cache_dir / f"{st}_latents.safetensors", cache_dir / f"{st}_meta.json"
        t0 = time.time()
        local_tar = hf_hub_download(repo_id=hf_repo, filename=rp, repo_type="dataset", token=hf_token)
        b_imgs: dict[str, list[torch.Tensor]] = defaultdict(list)
        b_lats: dict[str, list[torch.Tensor]] = defaultdict(list)
        b_caps: dict[str, list[str]] = defaultdict(list)
        total = 0

        def _flush(bkey: str):
            imgs = b_imgs[bkey]
            if not imgs:
                return
            bt = torch.stack(imgs).to(device=device, dtype=amp_dtype, memory_format=torch.channels_last, non_blocking=True)
            imgs.clear()
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                z = vae.encode(bt).latent_dist.sample()
            b_lats[bkey].append(((z - mean) / std).to(torch.float16).cpu())

        pending: dict[str, dict] = {}
        with tarfile.open(local_tar, "r") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                name = m.name.rsplit("/", 1)[-1]
                if "." not in name:
                    continue
                k, ext = name.rsplit(".", 1)
                ext = ext.lower()
                if ext not in ("webp", "png", "jpg", "jpeg", "txt"):
                    continue
                item = pending.setdefault(k, {})
                item[ext] = tf.extractfile(m).read()
                img_ext = next((e for e in ("webp", "png", "jpg", "jpeg") if e in item), None)
                if img_ext and "txt" in item:
                    im = Image.open(io.BytesIO(item[img_ext])).convert("RGB")
                    w, h = im.size
                    w16, h16 = (w // 16) * 16, (h // 16) * 16
                    if w != w16 or h != h16:
                        im = im.crop((0, 0, w16, h16))
                    bkey = f"{w16}x{h16}"
                    b_imgs[bkey].append(pil_to_tensor(im))
                    b_caps[bkey].append(item["txt"].decode("utf-8", errors="replace").strip())
                    total += 1
                    pending.pop(k, None)
                    if len(b_imgs[bkey]) >= vae_batch_size:
                        _flush(bkey)
        for bkey in list(b_imgs.keys()):
            _flush(bkey)

        tensors = {f"lat_{bkey}": torch.cat(chunks, dim=0) for bkey, chunks in b_lats.items()}
        meta = {bkey: {"count": len(b_caps[bkey]), "captions": b_caps[bkey]} for bkey in b_lats}
        lp_tmp, mp_tmp = cache_dir / f"{st}_latents.safetensors.tmp", cache_dir / f"{st}_meta.json.tmp"
        save_file(tensors, str(lp_tmp))
        mp_tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        os.replace(lp_tmp, lp)
        os.replace(mp_tmp, mp)
        pairs.append((lp, mp))
        print(f"[eq-cache] Encoded {st} ({idx + 1}/{len(todo)}, {total:,} imgs) in {time.time() - t0:.1f}s", flush=True)
        try:
            Path(local_tar).resolve().unlink(missing_ok=True)
        except Exception:
            pass

    vae.to("cpu")
    torch.cuda.empty_cache()
    pair_map = {lp.stem.replace("_latents", ""): (lp, mp) for lp, mp in pairs}
    return [pair_map[Path(rp).stem] for rp in tar_files if Path(rp).stem in pair_map]


class ChunkedEqSdxlLatentStore:
    """
    RAM-safe AR-bucketed EQ-SDXL latent store.
    All 50 FP16 shards are only ~11.8 GB total, so default `max_ram_shards=50` keeps the
    entire 250k dataset in RAM for full global shuffling every epoch.
    """

    def __init__(self, cached_pairs: list[tuple[Path, Path]], max_ram_shards: int = 50):
        self.cached_pairs = list(cached_pairs)
        self.max_ram_shards = max(1, max_ram_shards)
        self.buckets: dict[str, dict] = {}
        self.bucket_keys: list[str] = []
        self._loaded_chunk_idx = -1
        self._chunks = [
            self.cached_pairs[i : i + self.max_ram_shards]
            for i in range(0, len(self.cached_pairs), self.max_ram_shards)
        ]
        self._chunk_bucket_counts: list[dict[str, int]] = []
        self._all_bucket_keys: set[str] = set()
        total_imgs = 0
        for chunk in self._chunks:
            counts: dict[str, int] = defaultdict(int)
            for _, meta_path in chunk:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                for bkey, info in meta.items():
                    c = len(info["captions"])
                    counts[bkey] += c
                    total_imgs += c
                    self._all_bucket_keys.add(bkey)
            self._chunk_bucket_counts.append(dict(counts))
        self.total_images = total_imgs
        print(
            f"[eq-store] Indexed {total_imgs:,} EQ-SDXL latents across {len(self.cached_pairs)} shards "
            f"({len(self._chunks)} RAM chunk(s), {len(self._all_bucket_keys)} AR buckets).",
            flush=True,
        )
        self._load_chunk(0)

    def _load_chunk(self, idx: int):
        idx = idx % len(self._chunks)
        if idx == self._loaded_chunk_idx:
            return
        self.buckets.clear()
        self.bucket_keys.clear()
        pairs = self._chunks[idx]
        total = 0
        for lat_path, meta_path in pairs:
            sd = load_file(str(lat_path), device="cpu")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for bkey, info in meta.items():
                t = sd[f"lat_{bkey}"]  # [N, 4, H/8, W/8] fp16
                if bkey not in self.buckets:
                    w, h = map(int, bkey.split("x"))
                    self.buckets[bkey] = {
                        "latents": [t],
                        "captions": list(info["captions"]),
                        "hw_px": (h, w),
                        "log_ar": math.log(w / h),
                    }
                else:
                    self.buckets[bkey]["latents"].append(t)
                    self.buckets[bkey]["captions"].extend(info["captions"])
                total += len(info["captions"])
        for bkey, b in self.buckets.items():
            b["latents"] = torch.cat(b["latents"], dim=0)
            self.bucket_keys.append(bkey)
        self._loaded_chunk_idx = idx
        print(
            f"[eq-store] Loaded chunk {idx + 1}/{len(self._chunks)} "
            f"({len(pairs)} shards, {total:,} latents, {len(self.bucket_keys)} AR buckets)",
            flush=True,
        )

    def epoch_num_batches(self, batch_size: int) -> int:
        return sum(c // batch_size for counts in self._chunk_bucket_counts for c in counts.values())

    def sample_val_prompts(self, n: int = 12, seed: int = 42) -> list[str]:
        rng = random.Random(seed)
        prompts = []
        keys = sorted(self.bucket_keys)
        for i in range(n):
            bkey = keys[i % len(keys)]
            caps = self.buckets[bkey]["captions"]
            raw = caps[rng.randrange(len(caps))]
            prompts.append(normalize_anima_caption(raw, tag_shuffle=False, tag_dropout=0.0))
        return prompts

    def iter_epoch_batches(self, batch_size: int, seed: int = 42, tag_dropout: float = 0.1):
        rng = np.random.default_rng(seed)
        chunk_order = list(range(len(self._chunks)))
        rng.shuffle(chunk_order)
        for cidx in chunk_order:
            self._load_chunk(int(cidx))
            all_batches = []
            for bkey in self.bucket_keys:
                n = len(self.buckets[bkey]["captions"])
                perm = rng.permutation(n)
                for start in range(0, n - batch_size + 1, batch_size):
                    all_batches.append((bkey, perm[start : start + batch_size]))
            rng.shuffle(all_batches)
            for bkey, idx_arr in all_batches:
                b = self.buckets[bkey]
                idx_t = torch.from_numpy(idx_arr)
                lats = b["latents"][idx_t]
                caps = [
                    normalize_anima_caption(b["captions"][int(i)], tag_shuffle=True, tag_dropout=tag_dropout)
                    for i in idx_arr
                ]
                yield lats, caps, b["hw_px"], b["log_ar"]


# ---------------------------------------------------------------------------
# 2. Multi-Layer Qwen3 TE, Native 4ch HDM Loading (MMDiT + Multi-TE + PLE), Optim
# ---------------------------------------------------------------------------
def clean_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        if k.startswith("model."):
            k = k[len("model."):]
        k = k.replace("._orig_mod.", ".")
        out[k] = v
    return out


def parse_te_layers(spec: str, num_hidden_layers: int) -> list[int]:
    if not spec or not spec.strip():
        return [num_hidden_layers]
    out: list[int] = []
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        idx = int(tok)
        if idx < 0:
            idx = num_hidden_layers + 1 + idx
        if not (1 <= idx <= num_hidden_layers):
            raise ValueError(f"TE layer index {tok!r} -> {idx} outside [1, {num_hidden_layers}]")
        if idx not in out:
            out.append(idx)
    return out or [num_hidden_layers]


class MultiLayerTextEncoder(nn.Module):
    def __init__(self, text_encoder: Qwen3Model, layers: list[int]):
        super().__init__()
        self.text_encoder = text_encoder
        self.num_hidden_layers = int(text_encoder.config.num_hidden_layers)
        self.layers = list(layers)
        self.single_last = len(self.layers) == 1 and self.layers[0] == self.num_hidden_layers

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.single_last:
            return self.text_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).last_hidden_state
        out = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=True,
        )
        hs = out.hidden_states
        chunks = []
        for l_idx in self.layers:
            if l_idx == self.num_hidden_layers:
                chunks.append(out.last_hidden_state)
            else:
                h = hs[l_idx]
                chunks.append(F.rms_norm(h, (h.size(-1),), eps=1e-6))
        return torch.cat(chunks, dim=-1)


def _adapt_ctx_proj_weight(
    state_dict: dict[str, torch.Tensor],
    model: XUDiT,
    te_layers: list[int],
    te_num_hidden_layers: int,
    base_ctx_dim: int,
) -> str | None:
    if model.ctx_proj is None or "ctx_proj.weight" not in state_dict:
        return None
    ckpt_w = state_dict["ctx_proj.weight"]
    tgt_w = model.ctx_proj.weight
    if ckpt_w.shape == tgt_w.shape:
        return None
    if ckpt_w.shape[0] == tgt_w.shape[0] and ckpt_w.shape[1] == base_ctx_dim and tgt_w.shape[1] == base_ctx_dim * len(te_layers):
        w_new = torch.zeros(tgt_w.shape, dtype=ckpt_w.dtype)
        last_slot = te_layers.index(te_num_hidden_layers) if te_num_hidden_layers in te_layers else (len(te_layers) - 1)
        s = last_slot * base_ctx_dim
        w_new[:, s : s + base_ctx_dim] = ckpt_w
        state_dict["ctx_proj.weight"] = w_new
        return f"expanded ctx_proj {tuple(ckpt_w.shape)} -> {tuple(w_new.shape)} (layer {te_layers[last_slot]} slot={last_slot}, others zero-init)"
    if ckpt_w.shape[0] == tgt_w.shape[0] and tgt_w.shape[1] == base_ctx_dim and ckpt_w.shape[1] % base_ctx_dim == 0:
        state_dict["ctx_proj.weight"] = ckpt_w[:, -base_ctx_dim:].clone()
        return f"sliced ctx_proj {tuple(ckpt_w.shape)} -> {tuple(tgt_w.shape)} (last layer columns)"
    return None


def _is_mmdit_txt_key(key: str) -> bool:
    return (
        "_txt" in key
        and (
            ".attn_txt_" in key
            or ".attn_pre_norm_txt." in key
            or ".mlp_txt." in key
            or ".mlp_pre_norm_txt." in key
            or ".xattn_txt_" in key
            or ".xattn_pre_norm_txt." in key
        )
    )


def load_hdm_eqsdxl(
    hdm_repo: str,
    device: torch.device,
    grad_ckpt: str | bool = False,
    resume_path: str = "",
    tag_ple_config: dict | None = None,
    mmdit_layers: int = 4,
    mmdit_separate_attn: bool = True,
    te_layers: list[int] | None = None,
    te_num_hidden_layers: int = 28,
) -> XUDiT:
    """Load native 4ch p=2 HDM-xut-340M (keeping pretrained in_patch/out_patch!) with arch upgrades."""
    cfg_path = hf_hub_download(hdm_repo, "transformer/config.json")
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    for k in list(cfg.keys()):
        if k.startswith("_"):
            cfg.pop(k)

    base_ctx_dim = int(cfg["ctx_dim"])
    te_layers = te_layers or [te_num_hidden_layers]
    cfg["ctx_dim"] = base_ctx_dim * len(te_layers)
    if tag_ple_config is not None:
        cfg["tag_ple_config"] = tag_ple_config
    if mmdit_layers > 0:
        cfg["mmdit_layers"] = int(mmdit_layers)
        cfg["mmdit_separate_attn"] = bool(mmdit_separate_attn)

    model = XUDiT(**cfg)

    src_path = resume_path if resume_path else hf_hub_download(hdm_repo, "transformer/diffusion_pytorch_model.safetensors")
    src_label = resume_path if resume_path else hdm_repo
    state_dict = clean_state_dict(load_file(src_path, device="cpu"))
    ctx_msg = _adapt_ctx_proj_weight(state_dict, model, te_layers, te_num_hidden_layers, base_ctx_dim)

    has_ple_in_ckpt = any(k.startswith("tag_ple.") for k in state_dict)
    has_mmdit_in_ckpt = any(_is_mmdit_txt_key(k) for k in state_dict)
    if tag_ple_config is None and has_ple_in_ckpt:
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("tag_ple.")}
    if mmdit_layers == 0 and has_mmdit_in_ckpt:
        state_dict = {k: v for k, v in state_dict.items() if not _is_mmdit_txt_key(k)}

    need_relaxed = (
        (tag_ple_config is not None and not has_ple_in_ckpt)
        or (mmdit_layers > 0 and not has_mmdit_in_ckpt)
    )
    if need_relaxed:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        bad_missing = [k for k in missing if not (k.startswith("tag_ple.") or _is_mmdit_txt_key(k))]
        assert not bad_missing and not unexpected, (
            f"Checkpoint mismatch loading {src_label}: missing={bad_missing}, unexpected={unexpected}"
        )
        n_cloned = model.clone_mmdit_txt_from_img() if (mmdit_layers > 0 and not has_mmdit_in_ckpt) else 0
        print(f"Loaded native 4ch EQ-SDXL HDM-340M from {src_label} (all patch & backbone weights preserved!).", flush=True)
        if ctx_msg:
            print(f"  Multi-layer TE: {ctx_msg}", flush=True)
        if n_cloned:
            print(f"  Initialized {n_cloned} MMDiT block(s) (cloned 1:1 from img stream).", flush=True)
        if tag_ple_config is not None and not has_ple_in_ckpt:
            print("  Initialized Gemma-4-E2B Tag PLE (alpha=0).", flush=True)
    else:
        model.load_state_dict(state_dict, strict=True)
        print(f"Resumed native 4ch EQ-SDXL HDM-340M from {src_label} (grad_ckpt={grad_ckpt}).", flush=True)

    mm_mode = "separate-attn" if getattr(model, "mmdit_separate_attn", True) else "joint-attn"
    tot_p = sum(p.numel() for p in model.parameters())
    print(
        f"[arch] Native EQ-SDXL (4ch, p=2) | Total: {tot_p / 1e6:.2f}M | "
        f"mmdit_layers={model.mmdit_layers} ({mm_mode}) | te_layers={te_layers} (ctx_dim={model.ctx_dim})",
        flush=True,
    )
    model.set_grad_ckpt(grad_ckpt)
    return model.to(device)


def get_sparse_ple_params(model: nn.Module) -> list[torch.nn.Parameter]:
    tag_ple = getattr(model, "tag_ple", None)
    if tag_ple is None or not getattr(tag_ple, "sparse", False):
        return []
    return [p for p in (tag_ple.base_emb.weight, tag_ple.ple_emb.weight) if p.requires_grad]


def build_mup_optimizer(
    model: nn.Module,
    base_lr: float,
    weight_decay: float = 0.01,
    use_cuda: bool = True,
    cautious_wd: bool = True,
    exclude_param_ids: set[int] | None = None,
) -> torch.optim.Optimizer:
    grouped: dict[tuple[float, float], list[torch.nn.Parameter]] = defaultdict(list)
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if exclude_param_ids and id(param) in exclude_param_ids:
            continue
        if "tag_ple.base_emb" in name or "tag_ple.ple_emb" in name:
            eff_lr = base_lr * 0.01
            eff_wd = 0.0
        else:
            if param.ndim < 2:
                fan_in = param.numel()
            elif param.ndim > 2:
                fan_in = math.prod(param.shape[1:])
            else:
                fan_in = param.shape[1]
            eff_lr = base_lr / fan_in
            eff_wd = 0.0 if param.ndim < 2 else weight_decay
        grouped[(eff_lr, eff_wd)].append(param)
    param_groups = [{"params": ps, "lr": lr_v, "weight_decay": wd_v} for (lr_v, wd_v), ps in grouped.items()]
    if cautious_wd:
        return CautiousAdamW(param_groups, lr=base_lr, betas=(0.9, 0.98), foreach=use_cuda)
    return torch.optim.AdamW(param_groups, lr=base_lr, betas=(0.9, 0.98), fused=use_cuda)


def set_arch_warmup_trainable(model: XUDiT, warmup: bool):
    """Optional Stage-1 warmup: unfreeze only new arch weights (`ctx_proj`, `mmdit_txt`, `tag_ple`)."""
    if not warmup:
        for p in model.parameters():
            p.requires_grad_(True)
        n_tot = sum(p.numel() for p in model.parameters())
        print(f"[trainable] Full model unfrozen ({n_tot / 1e6:.2f}M trainable).", flush=True)
        return

    unfrozen_ids: set[int] = set()
    names: list[str] = []
    if getattr(model, "ctx_proj", None) is not None:
        unfrozen_ids.update(id(p) for p in model.ctx_proj.parameters())
        names.append("ctx_proj")
    if getattr(model, "mmdit_layers", 0) > 0:
        for pname, p in model.named_parameters():
            if _is_mmdit_txt_key(pname):
                unfrozen_ids.add(id(p))
        names.append(f"mmdit_txt({model.mmdit_layers}L)")
    if getattr(model, "tag_ple", None) is not None:
        unfrozen_ids.update(id(p) for p in model.tag_ple.parameters())
        names.append("tag_ple")
    for p in model.parameters():
        p.requires_grad_(id(p) in unfrozen_ids)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"[trainable] Arch warmup: unfroze {n_tr / 1e6:.2f}M / {n_all / 1e6:.2f}M -> {names}", flush=True)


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
    prompts: list[str] | None = None,
    resolution: int = 512,
    num_steps: int = 24,
    cfg_scale: float = 3.5,
    tread_gamma2: float = 0.5,
    seed: int = 42,
    tag_vocab: DanbooruTagVocab | None = None,
    tag_ple_max_tags: int = 64,
) -> Path:
    """OG unshifted uniform Euler validation (t = 1.0 -> 0.0, dt = 1/num_steps)."""
    model.eval()
    prompts = prompts or VAL_PROMPTS
    neg_prompts = [VAL_NEG_PROMPT] * len(prompts)
    pos_tok = tokenizer(prompts, padding="longest", pad_to_multiple_of=8, truncation=True, max_length=128, return_tensors="pt")
    neg_tok = tokenizer(neg_prompts, padding="longest", pad_to_multiple_of=8, truncation=True, max_length=128, return_tensors="pt")
    pos_tag_ids = (
        tag_vocab.encode_batch(prompts, max_tags=tag_ple_max_tags, pad_to_multiple_of=8).to(device)
        if tag_vocab is not None
        else None
    )
    neg_tag_ids = (
        tag_vocab.encode_batch(neg_prompts, max_tags=tag_ple_max_tags, pad_to_multiple_of=8).to(device)
        if tag_vocab is not None
        else None
    )

    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        pos_emb = text_encoder(input_ids=pos_tok.input_ids.to(device), attention_mask=pos_tok.attention_mask.to(device))
        neg_emb = text_encoder(input_ids=neg_tok.input_ids.to(device), attention_mask=neg_tok.attention_mask.to(device))

    lat_h, lat_w = resolution // 8, resolution // 8
    gen = torch.Generator(device=device).manual_seed(seed)
    z = torch.randn((len(prompts), 4, lat_h, lat_w), generator=gen, device=device, dtype=torch.float32)
    aspect_ratio = torch.zeros(len(prompts), device=device, dtype=amp_dtype)
    pos_map = make_axial_pos_no_cache(lat_h // 2, lat_w // 2, device=device, dtype=amp_dtype)[None].expand(len(prompts), -1, -1)

    dt = 1.0 / num_steps
    t_val = 1.0
    for _ in range(num_steps):
        t = torch.full((len(prompts),), t_val, device=device, dtype=amp_dtype)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            cond = model(
                z.to(amp_dtype), t, ctx=pos_emb, pos_map=pos_map,
                addon_info=aspect_ratio, tread_rate=0.0, tag_ids=pos_tag_ids,
            ).float()
            uncond = model(
                z.to(amp_dtype), t, ctx=neg_emb, pos_map=pos_map,
                addon_info=aspect_ratio, tread_rate=tread_gamma2, tag_ids=neg_tag_ids,
            ).float()
        z = z - dt * (uncond + cfg_scale * (cond - uncond))
        t_val -= dt

    vae_was_cpu = next(vae.parameters()).device.type == "cpu"
    if vae_was_cpu:
        vae.to(device)
    imgs = decode_eq_sdxl(vae, z.to(mean.dtype), mean, std)
    if vae_was_cpu:
        vae.to("cpu")
    torch.cuda.empty_cache()

    cols = 4 if len(imgs) >= 4 else len(imgs)
    rows = math.ceil(len(imgs) / cols)
    grid = Image.new("RGB", (resolution * cols, resolution * rows))
    for idx, im in enumerate(imgs):
        grid.paste(im, ((idx % cols) * resolution, (idx // cols) * resolution))
    grid_jpg = out_dir / f"val_step_{step:05d}_grid.jpg"
    grid.save(grid_jpg, "JPEG", quality=88, optimize=True)
    print(f"[val] Saved {len(imgs)} EQ-SDXL samples ({cols}x{rows} @ {resolution}px, OG Euler) -> {grid_jpg}", flush=True)
    model.train()
    return grid_jpg


def load_val_prompts(prompts_file: str) -> list[str]:
    if prompts_file and Path(prompts_file).exists():
        lines = [l.strip() for l in Path(prompts_file).read_text(encoding="utf-8").splitlines() if l.strip()]
        return [re.sub(r"^\[\d+\]\s*", "", l) for l in lines]
    return list(VAL_PROMPTS)


# ---------------------------------------------------------------------------
# 3. CLI & Main Training Loop (OG Unshifted Logit-Normal(0, 1))
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="EQ-SDXL-VAE Arch Ablation Trainer (OG timestep + MMDiT4 + 3-layer Qwen3 TE)")
    p.add_argument("--latents_repo", type=str, default="Shio-Koube/anima-turbo-512-eqsdxl-latents", help="HF dataset repo of pre-encoded EQ-SDXL latents (set '' to encode from --hf_repo)")
    p.add_argument("--hf_repo", type=str, default="Shio-Koube/anima-turbo-512-wds", help="Fallback raw WDS repo if --latents_repo is empty")
    p.add_argument("--hdm_repo", type=str, default="KBlueLeaf/HDM-xut-340M-anime")
    p.add_argument("--num_shards", type=int, default=50, help="Number of 5k-image shards (50 = full 250k)")
    p.add_argument("--cache_dir", type=str, default="./cache/anima_eqsdxl_latents")
    p.add_argument("--max_ram_shards", type=int, default=50, help="Max EQ-SDXL shards kept in RAM at once (50 shards = ~11.8 GB)")
    p.add_argument("--dl_workers", type=int, default=4, help="Parallel download threads for pre-encoded EQ-SDXL shards")
    p.add_argument("--vae_batch_size", type=int, default=32, help="Fallback VAE batch size if encoding from WDS")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--start_epoch", type=int, default=1)
    p.add_argument("--warmup_arch_steps", type=int, default=0, help="Optional steps to train only new arch weights (ctx_proj + mmdit_txt + tag_ple) before full fine-tune")
    p.add_argument("--lr", type=float, default=0.05, help="Base muP LR (divides by fan_in)")
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--tread_rate", type=float, default=0.5)
    p.add_argument("--tread_grid_size", type=int, default=4)
    p.add_argument("--cautious_wd", action="store_true", default=True)
    p.add_argument("--no_cautious_wd", dest="cautious_wd", action="store_false")
    p.add_argument("--tag_dropout", type=float, default=0.1)
    p.add_argument("--max_ctx_len", type=int, default=128)
    p.add_argument("--te_layers", type=str, default="10,19,28", help="Comma-separated 1-indexed Qwen3 layers to extract & concat")
    p.add_argument("--mmdit_layers", type=int, default=4, help="First N layers converted to double-stream MMDiT (0 = off)")
    p.add_argument("--mmdit_separate_attn", action="store_true", default=True, help="Keep image & text self-attention separate in MMDiT layers (default True)")
    p.add_argument("--mmdit_joint_attn", dest="mmdit_separate_attn", action="store_false", help="Use joint image+text attention in MMDiT layers (exact 0.0 Step-0 identity)")
    p.add_argument("--tag_ple", action="store_true", default=False, help="Enable Gemma-4-E2B Per-Layer Tag Embeddings (opt-in)")
    p.add_argument("--no_tag_ple", dest="tag_ple", action="store_false")
    p.add_argument("--tag_ple_vocab_size", type=int, default=65536)
    p.add_argument("--tag_ple_dim", type=int, default=256)
    p.add_argument("--tag_ple_base_dim", type=int, default=256)
    p.add_argument("--tag_ple_max_tags", type=int, default=64)
    p.add_argument("--tag_ple_mask", action="store_true", default=False)
    p.add_argument("--tag_vocab", type=str, default="")
    p.add_argument("--tag_vocab_repo", type=str, default="Shio-Koube/danbooru2026-tags-uint32")
    p.add_argument("--grad_ckpt", type=str, default="false", choices=["auto", "true", "half", "false"])
    p.add_argument("--activation_memory_budget", type=float, default=1.0)
    p.add_argument("--compile", action="store_true", default=True)
    p.add_argument("--no_compile", dest="compile", action="store_false")
    p.add_argument("--compile_te", action="store_true", default=True)
    p.add_argument("--no_compile_te", dest="compile_te", action="store_false")
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--val_prompts_file", type=str, default="")
    p.add_argument("--val_num_prompts", type=int, default=12)
    p.add_argument("--val_res", type=int, default=512)
    p.add_argument("--val_every", type=int, default=0)
    p.add_argument("--val_every_minutes", type=float, default=60.0)
    p.add_argument("--val_step0", action="store_true", default=False, help="Run a validation grid before Step 1")
    p.add_argument("--save_every", type=int, default=1)
    p.add_argument("--save_every_minutes", type=float, default=60.0)
    p.add_argument("--val_steps", type=int, default=24)
    p.add_argument("--val_cfg", type=float, default=3.5)
    p.add_argument("--val_tread_gamma2", type=float, default=0.5)
    p.add_argument("--out_dir", type=str, default="./outputs/hdm_eqsdxl_arch_ablation")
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

    if args.grad_ckpt == "auto":
        grad_ckpt = False if vram_gb >= 22.0 else "half"
    elif args.grad_ckpt == "true":
        grad_ckpt = True
    elif args.grad_ckpt == "half":
        grad_ckpt = "half"
    else:
        grad_ckpt = False

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or get_token()
    print(f"Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'} ({vram_gb:.1f} GB) | AMP={amp_dtype} | grad_ckpt={grad_ckpt}", flush=True)

    wb = None
    if args.wandb_project:
        import wandb
        wb_kwargs = dict(project=args.wandb_project, name=args.wandb_run_name or None, config=vars(args))
        if args.wandb_run_id:
            wb_kwargs["id"] = args.wandb_run_id
            wb_kwargs["resume"] = "allow"
        wb = wandb.init(**wb_kwargs)
        print(f"W&B run initialized: {wb.url}", flush=True)

    # 1. Load native EQ-SDXL-VAE (kept on CPU during training, GPU only for val decode)
    print(f"Loading native EQ-SDXL-VAE from {args.hdm_repo}/vae...", flush=True)
    vae = AutoencoderKL.from_pretrained(args.hdm_repo, subfolder="vae", torch_dtype=amp_dtype).eval().requires_grad_(False)
    vae_mean, vae_std = get_eq_sdxl_stats(vae, device, amp_dtype)

    # 2. Download pre-encoded EQ-SDXL latents (or fallback-encode WDS)
    cache_dir = Path(args.cache_dir)
    if args.latents_repo and args.latents_repo.strip():
        cached_pairs = fetch_preencoded_eqsdxl_shards(
            latents_repo=args.latents_repo,
            cache_dir=cache_dir,
            num_shards=args.num_shards,
            hf_token=hf_token,
            workers=args.dl_workers,
        )
    else:
        cached_pairs = encode_wds_to_eqsdxl_shards(
            hf_repo=args.hf_repo,
            cache_dir=cache_dir,
            num_shards=args.num_shards,
            vae=vae,
            mean=vae_mean,
            std=vae_std,
            device=device,
            amp_dtype=amp_dtype,
            hf_token=hf_token,
            vae_batch_size=args.vae_batch_size,
        )
    store = ChunkedEqSdxlLatentStore(cached_pairs, max_ram_shards=args.max_ram_shards)

    # 3. Load Qwen3-0.6B Multi-Layer Text Encoder + Native 4ch HDM-340M with arch changes
    tokenizer = AutoTokenizer.from_pretrained(args.hdm_repo, subfolder="tokenizer")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    raw_te = Qwen3Model.from_pretrained(
        args.hdm_repo, subfolder="text_encoder", torch_dtype=amp_dtype
    ).to(device).eval().requires_grad_(False)
    te_num_layers = int(raw_te.config.num_hidden_layers)
    te_layers = parse_te_layers(args.te_layers, te_num_layers)
    text_encoder: nn.Module = MultiLayerTextEncoder(raw_te, te_layers).to(device).eval().requires_grad_(False)
    print(f"[te] Qwen3-0.6B layers={te_layers}/{te_num_layers} (out_dim={int(raw_te.config.hidden_size) * len(te_layers)})", flush=True)
    if args.compile_te and device.type == "cuda":
        from torch import _dynamo
        _dynamo.config.cache_size_limit = max(getattr(_dynamo.config, "cache_size_limit", 8), 64)
        print("Compiling Qwen3-0.6B multi-layer text encoder (dynamic=True)...", flush=True)
        text_encoder = torch.compile(text_encoder, mode="default", dynamic=True)

    use_sparse_ple = bool(args.tag_ple and amp_dtype != torch.float16)
    tag_ple_config = (
        {
            "vocab_size": args.tag_ple_vocab_size,
            "d_ple": args.tag_ple_dim,
            "d_base": args.tag_ple_base_dim,
            "sparse": use_sparse_ple,
            "use_mask": args.tag_ple_mask,
        }
        if args.tag_ple
        else None
    )
    model = load_hdm_eqsdxl(
        args.hdm_repo,
        device=device,
        grad_ckpt=grad_ckpt,
        resume_path=args.resume,
        tag_ple_config=tag_ple_config,
        mmdit_layers=args.mmdit_layers,
        mmdit_separate_attn=args.mmdit_separate_attn,
        te_layers=te_layers,
        te_num_hidden_layers=te_num_layers,
    )
    tag_vocab = None
    if args.tag_ple:
        vocab_cache = out_dir / f"tag_vocab_{args.tag_ple_vocab_size}.json"
        fallback_caps = (
            [c for b in store.buckets.values() for c in b["captions"]]
            if not (args.tag_vocab and Path(args.tag_vocab).exists()) and not vocab_cache.exists()
            else None
        )
        tag_vocab = DanbooruTagVocab.load_or_build(
            vocab_path=args.tag_vocab,
            vocab_repo=args.tag_vocab_repo,
            cache_file=vocab_cache,
            fallback_captions=fallback_caps,
            vocab_size=args.tag_ple_vocab_size,
            hf_token=hf_token,
        )
    if getattr(model, "use_tread", False):
        model.dropout_ratio = args.tread_rate
        model.tread_grid_size = args.tread_grid_size
        print(f"[tread] dropout_ratio={model.dropout_ratio} | grid_size={model.tread_grid_size}x{model.tread_grid_size}", flush=True)
    if args.compile and device.type == "cuda":
        act_budget = max(0.0, min(1.0, float(args.activation_memory_budget)))
        print(f"Compiling XUDiT blocks (dynamic=True, functorch.activation_memory_budget={act_budget})...", flush=True)
        model.compile_blocks(mode="default", dynamic=True, activation_memory_budget=act_budget)

    val_prompts = (
        load_val_prompts(args.val_prompts_file)
        if args.val_prompts_file and Path(args.val_prompts_file).exists()
        else store.sample_val_prompts(n=args.val_num_prompts, seed=args.seed)
    )
    (out_dir / "val_prompts.txt").write_text("\n".join(f"[{i + 1}] {p}" for i, p in enumerate(val_prompts)), encoding="utf-8")

    pos_map_cache: dict[tuple[int, int], torch.Tensor] = {}

    def get_pos_map(h_px: int, w_px: int, b: int) -> torch.Tensor:
        key = (h_px // 16, w_px // 16)
        pm = pos_map_cache.get(key)
        if pm is None:
            pm = make_axial_pos_no_cache(key[0], key[1], device=device, dtype=amp_dtype)
            pos_map_cache[key] = pm
        return pm.unsqueeze(0).expand(b, -1, -1)

    in_warmup = (args.warmup_arch_steps > 0) and (not args.resume)
    set_arch_warmup_trainable(model, warmup=in_warmup)

    sparse_params = get_sparse_ple_params(model)
    sparse_ids = {id(p) for p in sparse_params}
    sparse_optimizer = (
        torch.optim.SparseAdam(sparse_params, lr=args.lr * 0.01, betas=(0.9, 0.98))
        if sparse_params
        else None
    )
    dense_params = [p for p in model.parameters() if p.requires_grad and id(p) not in sparse_ids]
    optimizer = build_mup_optimizer(
        model,
        base_lr=args.lr,
        use_cuda=(device.type == "cuda"),
        cautious_wd=args.cautious_wd,
        exclude_param_ids=sparse_ids,
    )
    print(
        f"[optim] {'CautiousAdamW' if args.cautious_wd else 'AdamW'} | muP base_lr={args.lr} | "
        f"dense_groups={len(optimizer.param_groups)} | schedule=OG unshifted Logit-Normal(0,1) + linear Euler",
        flush=True,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    tok_lock = threading.Lock()
    pin_h2d = device.type == "cuda"
    zero_gpu = torch.zeros((), device=device, dtype=torch.float32)

    def _do_val(tag_num: int, caption: str, wb_step: int, extra_log: dict | None = None):
        nonlocal last_val_t
        with tok_lock:
            g_path = run_validation(
                model, text_encoder, tokenizer, vae, vae_mean, vae_std,
                out_dir, tag_num, device, amp_dtype,
                prompts=val_prompts, resolution=args.val_res,
                num_steps=args.val_steps, cfg_scale=args.val_cfg,
                tread_gamma2=args.val_tread_gamma2, seed=args.seed,
                tag_vocab=tag_vocab, tag_ple_max_tags=args.tag_ple_max_tags,
            )
        if wb is not None:
            import wandb
            payload = {"val/grid": wandb.Image(str(g_path), caption=caption)}
            if extra_log:
                payload.update(extra_log)
            wb.log(payload, step=wb_step)
        last_val_t = time.time()

    def _save_ckpt(tag: str, epoch_idx: int, step_idx: int):
        nonlocal last_save_t
        clean_sd = clean_state_dict(model.state_dict())
        latest_path = out_dir / "hdm_eqsdxl_latest.safetensors"
        latest_tmp = out_dir / "hdm_eqsdxl_latest.safetensors.tmp"
        save_file(clean_sd, str(latest_tmp))
        os.replace(latest_tmp, latest_path)

        tag_path = out_dir / f"hdm_eqsdxl_{tag}.safetensors"
        tag_tmp = out_dir / f"hdm_eqsdxl_{tag}.safetensors.tmp"
        save_file(clean_sd, str(tag_tmp))
        os.replace(tag_tmp, tag_path)

        state_tmp = out_dir / "train_state.json.tmp"
        state_tmp.write_text(
            json.dumps(
                {
                    "epoch": epoch_idx,
                    "step": step_idx,
                    "tag": tag,
                    "latest": latest_path.name,
                    "vae": "eq-sdxl-4ch",
                    "schedule": "og_unshifted_logit_normal",
                    "mmdit_layers": args.mmdit_layers,
                    "mmdit_separate_attn": args.mmdit_separate_attn,
                    "te_layers": te_layers,
                    "tag_ple_config": tag_ple_config,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(state_tmp, out_dir / "train_state.json")
        last_save_t = time.time()
        print(f"[ckpt] Saved {tag_path.name} & hdm_eqsdxl_latest.safetensors (epoch={epoch_idx}, step={step_idx})", flush=True)

    def _async_tokenize_prefetch(batch_iter, max_prefetch: int = 4):
        q: queue.Queue = queue.Queue(maxsize=max_prefetch)
        stop_ev = threading.Event()
        sentinel = object()

        def _producer():
            try:
                for batch_x, captions, hw_px, log_ar in batch_iter:
                    if stop_ev.is_set():
                        break
                    captions_drop = ["" if random.random() < 0.1 else c for c in captions]
                    with tok_lock:
                        toks = tokenizer(
                            captions_drop,
                            padding="longest",
                            pad_to_multiple_of=8,
                            truncation=True,
                            max_length=args.max_ctx_len,
                            return_tensors="pt",
                        )
                    inp_ids = toks.input_ids
                    attn_m = toks.attention_mask
                    tag_ids = (
                        tag_vocab.encode_batch(captions_drop, max_tags=args.tag_ple_max_tags, pad_to_multiple_of=8)
                        if tag_vocab is not None
                        else None
                    )
                    if pin_h2d:
                        batch_x = batch_x.pin_memory()
                        inp_ids = inp_ids.pin_memory()
                        attn_m = attn_m.pin_memory()
                        if tag_ids is not None:
                            tag_ids = tag_ids.pin_memory()
                    item = (batch_x, inp_ids, attn_m, tag_ids, hw_px, log_ar)
                    while not stop_ev.is_set():
                        try:
                            q.put(item, timeout=0.2)
                            break
                        except queue.Full:
                            continue
            except Exception as exc:
                q.put(exc)
            finally:
                while True:
                    try:
                        q.put(sentinel, timeout=0.2)
                        break
                    except queue.Full:
                        if stop_ev.is_set():
                            break

        th = threading.Thread(target=_producer, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop_ev.set()

    def _micro_step(batch_x, input_ids, attention_mask, tag_ids, hw_px, log_ar, scale_loss: float):
        h_px, w_px = hw_px
        b = batch_x.shape[0]
        latents = batch_x.to(device=device, dtype=torch.float32, non_blocking=True)

        with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            ctx = text_encoder(
                input_ids=input_ids.to(device, non_blocking=True),
                attention_mask=attention_mask.to(device, non_blocking=True),
            )

        tag_ids_gpu = tag_ids.to(device, non_blocking=True) if tag_ids is not None else None
        pos_map = get_pos_map(h_px, w_px, b)
        log_ars = torch.full((b,), log_ar, device=device, dtype=amp_dtype)

        # OG unshifted Logit-Normal(0, 1) Rectified Flow
        noise = torch.randn_like(latents, dtype=torch.float32)
        t = torch.sigmoid(torch.randn(b, 1, 1, 1, device=device))
        noisy = t * noise + (1.0 - t) * latents
        target = noise - latents

        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            pred = model(
                noisy.to(amp_dtype),
                t.view(b).to(amp_dtype),
                ctx=ctx,
                pos_map=pos_map,
                addon_info=log_ars,
                tag_ids=tag_ids_gpu,
            )

        fm_loss = F.mse_loss(pred.float(), target)
        loss = fm_loss * scale_loss
        scaler.scale(loss).backward()
        return fm_loss.detach() * scale_loss

    def _maybe_unfreeze(next_opt_step: int):
        nonlocal in_warmup, optimizer, dense_params
        if in_warmup and next_opt_step > args.warmup_arch_steps:
            in_warmup = False
            print(f"\n=== Unfreezing full EQ-SDXL XUDiT backbone at step {next_opt_step} ===", flush=True)
            optimizer = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
            set_arch_warmup_trainable(model, warmup=False)
            dense_params = [p for p in model.parameters() if p.requires_grad and id(p) not in sparse_ids]
            optimizer = build_mup_optimizer(
                model,
                base_lr=args.lr,
                use_cuda=(device.type == "cuda"),
                cautious_wd=args.cautious_wd,
                exclude_param_ids=sparse_ids,
            )

    last_val_t = time.time()
    last_save_t = time.time()
    if args.val_step0:
        _do_val(0, "EQ-SDXL Step 0", 0)

    model.train()
    ema_fm = None
    t0 = time.time()
    log_every = max(1, args.log_every)
    n_ep_batches = store.epoch_num_batches(args.batch_size)
    steps_per_ep = max(1, n_ep_batches // args.grad_accum)
    global_step = max(0, args.start_epoch - 1) * steps_per_ep
    run_steps = 0

    for epoch in range(args.start_epoch, args.epochs + 1):
        ep_t0 = time.time()
        ep_fm_sum = torch.zeros((), device=device, dtype=torch.float32)
        ep_step_cnt = 0
        win_fm_sum = torch.zeros((), device=device, dtype=torch.float32)
        win_cnt = 0

        optimizer.zero_grad(set_to_none=True)
        if sparse_optimizer is not None:
            sparse_optimizer.zero_grad(set_to_none=True)
        accum_cnt = 0
        step_fm_t = torch.zeros((), device=device, dtype=torch.float32)

        raw_src = store.iter_epoch_batches(args.batch_size, seed=args.seed + epoch, tag_dropout=args.tag_dropout)
        pbar = tqdm(_async_tokenize_prefetch(raw_src), total=n_ep_batches, desc=f"EQ-SDXL Ep {epoch}/{args.epochs}")
        for batch_x, inp_ids, attn_m, tag_ids, hw_px, log_ar in pbar:
            if accum_cnt == 0:
                _maybe_unfreeze(global_step + 1)
            l_fm = _micro_step(batch_x, inp_ids, attn_m, tag_ids, hw_px, log_ar, scale_loss=1.0 / args.grad_accum)
            step_fm_t = step_fm_t + l_fm
            accum_cnt += 1

            if accum_cnt == args.grad_accum:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(dense_params, args.grad_clip)
                scaler.step(optimizer)
                if sparse_optimizer is not None:
                    sparse_optimizer.step()
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if sparse_optimizer is not None:
                    sparse_optimizer.zero_grad(set_to_none=True)

                global_step += 1
                run_steps += 1
                ep_step_cnt += 1
                ep_fm_sum = ep_fm_sum + step_fm_t
                win_fm_sum = win_fm_sum + step_fm_t
                win_cnt += 1
                accum_cnt = 0
                step_fm_t = zero_gpu

                if win_cnt >= log_every or global_step % 50 == 0:
                    avg_fm = float((win_fm_sum / win_cnt).item())
                    alpha = 1.0 - (0.98 ** win_cnt)
                    ema_fm = avg_fm if ema_fm is None else (1.0 - alpha) * ema_fm + alpha * avg_fm
                    img_s = (run_steps * args.batch_size * args.grad_accum) / max(1e-3, time.time() - t0)
                    pbar.set_postfix(fm=f"{avg_fm:.4f}", ema=f"{ema_fm:.4f}", img_s=f"{img_s:.1f}")
                    if wb is not None and global_step % 50 == 0:
                        wb.log(
                            {
                                "train/fm_loss": avg_fm,
                                "train/ema_loss": ema_fm,
                                "train/epoch": epoch,
                                "train/img_s": img_s,
                            },
                            step=global_step,
                        )
                    win_fm_sum = zero_gpu
                    win_cnt = 0

                now = time.time()
                val_due = (args.val_every > 0 and global_step % args.val_every == 0) or (
                    args.val_every_minutes > 0 and (now - last_val_t) >= args.val_every_minutes * 60.0
                )
                if val_due:
                    _do_val(global_step, f"EQ-SDXL Ep{epoch} Step {global_step}", global_step)

                save_due = args.save_every_minutes > 0 and (time.time() - last_save_t) >= args.save_every_minutes * 60.0
                if save_due:
                    _save_ckpt(f"step_{global_step:06d}", epoch, global_step)

        ep_dt = time.time() - ep_t0
        mean_ep_fm = float((ep_fm_sum / max(1, ep_step_cnt)).item())
        if ema_fm is None:
            ema_fm = mean_ep_fm
        print(
            f"=== EQ-SDXL Epoch {epoch}/{args.epochs} DONE ({ep_dt:.1f}s) | mean_fm={mean_ep_fm:.4f} | ema_fm={ema_fm:.4f} | step={global_step} ===",
            flush=True,
        )
        _do_val(
            epoch,
            f"EQ-SDXL Epoch {epoch}",
            global_step,
            extra_log={
                "epoch/mean_fm_loss": mean_ep_fm,
                "epoch/ema_loss": ema_fm,
                "epoch/time_sec": ep_dt,
                "epoch": epoch,
            },
        )
        if args.save_every > 0 and (epoch % args.save_every == 0 or epoch == args.epochs):
            _save_ckpt(f"epoch_{epoch:03d}", epoch, global_step)
        else:
            clean_sd = clean_state_dict(model.state_dict())
            latest_tmp = out_dir / "hdm_eqsdxl_latest.safetensors.tmp"
            save_file(clean_sd, str(latest_tmp))
            os.replace(latest_tmp, out_dir / "hdm_eqsdxl_latest.safetensors")

    save_file(clean_state_dict(model.state_dict()), str(out_dir / "hdm_eqsdxl_final.safetensors"))
    print(f"Done in {time.time() - t0:.1f}s! Checkpoints & grids in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
