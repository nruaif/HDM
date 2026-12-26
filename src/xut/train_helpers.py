"""
Shared reusable helpers for HDM / REG training & Danbooru2026 WebDataset pre-caching.

Centralizes common utilities so training & caching scripts never duplicate boilerplate:
  - Image/Danbooru utilities: `composite_rgb`, `format_danbooru_as_anima_prompt`,
    `normalize_anima_caption`, `CompactDanbooruIndex`, shard listing/cleanup.
  - HDM Shifted Square Crop: `shifted_square_crop_pil`, `shifted_square_crop_latent`,
    `get_cached_cropped_pos`, `resize_snap_short_side_pil`.
  - EQ-SDXL-VAE helpers: `get_eq_sdxl_stats`, `encode_eq_sdxl_u8`, `decode_eq_sdxl`.
  - CroCo v2 ViT-Base Encoder (`CroCoV2Encoder`): lightweight encoder-only pure-PyTorch
    `RoPE2D` ViT-B loading official Naver `CroCo_V2_ViTBase_*.pth` weights (86M params,
    skips decoder!) to extract mean-pooled 768-dim semantic CLS vectors + dense patches.
  - Qwen3 Multi-Layer TE (`MultiLayerTextEncoder`), `load_hdm_eqsdxl`, `build_mup_optimizer`,
    checkpoint rotation & atomic safetensors helpers.
"""

from __future__ import annotations

import json
import math
import mmap
import os
import random
import re
import time
import urllib.request
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
from safetensors.torch import load_file, save_file
from tqdm import tqdm

from xut.modules.axial_rope import make_cropped_pos
from xut.optim import CautiousAdamW
from xut.xut import XUDiT

Image.MAX_IMAGE_PIXELS = 200_000_000

SHARD_ID_RE = re.compile(r"data-(\d+)")
POST_ID_RE = re.compile(r"(\d+)$")
COUNT_RE = re.compile(r"^([1-6]\+?(girl|boy|other)s?|multiple_(girls|boys|others)|no_humans)$")
KAOMOJI_CHARS = set("^><=;:")
ANIMA_RATING_MAP = {"g": "safe", "s": "sensitive", "q": "nsfw", "e": "explicit"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

CROCO_V2_BASE_URLS = {
    "CroCo_V2_ViTBase_SmallDecoder.pth": "https://download.europe.naverlabs.com/ComputerVision/CroCo/CroCo_V2_ViTBase_SmallDecoder.pth",
    "CroCo_V2_ViTBase_BaseDecoder.pth": "https://download.europe.naverlabs.com/ComputerVision/CroCo/CroCo_V2_ViTBase_BaseDecoder.pth",
}

# 12 diverse high-score real `nyanko-devs/danbooru2026` prompts (formatted via `format_danbooru_as_anima_prompt`,
# covering solo portraits, 2girls/group scenes, action/skating, painterly style, indoor/outdoor & multi-series).
VAL_PROMPTS = [
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, ayase momo, dandadan, spykeee, "
        "bag, blue skirt, bow, brown eyes, brown hair, ceiling light, duffel bag, dutch angle, earrings, indoors, "
        "jewelry, loafers, looking at viewer, loose socks, medium hair, open mouth, pink sweater, red bow, shoes, "
        "skirt, socks, solo, standing, sweater"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, yat sen (azur lane), "
        "yat sen (paragon of celestial grace) (azur lane), azur lane, black hair, box, chinese clothes, "
        "closed mouth, cloud, cloudy sky, dress, fence, flower, hair flower, hair ornament, hands up, hanfu, "
        "holding, holding box, holding umbrella, light blush, long hair, looking at viewer, oil-paper umbrella, "
        "outdoors, qixiong ruqun, red eyes, sky, solo, thighhighs, umbrella, white dress, white flower"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, navia (genshin impact), "
        "genshin impact, akramness, bare shoulders, boots, choker, closed eyes, closed mouth, corset, "
        "detached sleeves, dress, drill hair, feet out of frame, fingernails, flower, frilled dress, frills, "
        "from side, garter straps, gun, hat, hat flower, holding, holding gun, holding weapon, jewelry, leaf, "
        "lips, long hair, necklace, profile, rose, sepia, shotgun, sleeves past wrists, smoke, solo, strapless dress"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, takeba yukari, persona, "
        "persona 3, persona 3 reload, konchi (63438789), apron, arm support, bed, bed sheet, black dress, blush, "
        "brown eyes, brown hair, closed mouth, collared shirt, cowboy shot, desk lamp, dress, earrings, eyelashes, "
        "frilled apron, frilled hairband, frilled thighhighs, frills, hairband, head tilt, indoors, jewelry, "
        "juliet sleeves, lamp, lips, long sleeves, looking at viewer, maid, maid apron, maid headdress, puffy sleeves"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 2girls, multiple girls, kuroki tomoko, "
        "uchi emiri, watashi ga motenai no wa dou kangaetemo omaera ga warui!, hepari, :d, alternate costume, "
        "alternate hairstyle, bags under eyes, black hair, black kimono, blonde hair, blush, braid, "
        "cherry blossoms, crepe, food, green eyes, half updo, holding, holding crepe, holding food, "
        "holding umbrella, japanese clothes, kimono, long hair, long sleeves, looking at another, "
        "oil-paper umbrella, open mouth, petals, pink kimono, profile, short hair, smile, tree, umbrella"
    ),
    (
        "year 2025, newest, masterpiece, best quality, highres, safe, 1girl, kamisaki hikaru, medalist (manga), "
        "alohayuja, black dress, black gloves, black hair, dress, elbow gloves, figure skating, gloves, "
        "ice skates, ice skating, long hair, looking at viewer, outstretched arms, ponytail, skates, skating, "
        "skating rink, sleeveless, sleeveless dress, solo, spotlight, spread arms, yellow eyes"
    ),
    (
        "year 2025, newest, masterpiece, best quality, highres, safe, 1girl, hina (blue archive), "
        "hina (dress) (blue archive), blue archive, keke (user djyu7823), black halo, bouquet, demon girl, "
        "demon horns, demon wings, earrings, halo, holding, holding bouquet, horns, indoors, jewelry, "
        "long hair, looking at viewer, night, purple eyes, solo, standing, white hair, wings"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, souryuu asuka langley, "
        "neon genesis evangelion, yuta zzyy, bow (music), brown background, closed eyes, closed mouth, "
        "facing viewer, hair between eyes, hair ornament, holding, holding bow (music), holding instrument, "
        "holding violin, impressionism, instrument, interface headset (evangelion), long hair, no lineart, "
        "orange hair, painterly, playing instrument, red ribbon, ribbon, school uniform, solo, two side up, "
        "upper body, violin"
    ),
    (
        "year 2024, newest, masterpiece, best quality, highres, safe, 1girl, makise kurisu, science adventure, "
        "steins;gate, takubon, arm belt, brown jacket, can, collared shirt, dr pepper, drink can, "
        "hair between eyes, jacket, long hair, looking at viewer, mahjong tile, orange hair, parted lips, "
        "poker chip, poker table, shadow, shirt, sidelocks, soda can, solo, table, very long hair, white shirt"
    ),
    (
        "year 2025, newest, masterpiece, best quality, highres, safe, 2girls, multiple girls, "
        "agnes tachyon (umamusume), jungle pocket (umamusume), umamusume, mazu1kan, ahoge, animal ears, "
        "brown hair, brown shoes, closed eyes, closed mouth, coat, computer, crossed bangs, hair ornament, "
        "hairclip, horse ears, horse girl, horse tail, lab coat, laptop, long sleeves, open clothes, open coat, "
        "pleated skirt, purple shirt, red eyes, school uniform, shirt, shoes, sitting, skirt, stairs, tail, thighhighs"
    ),
    (
        "year 2025, newest, masterpiece, best quality, safe, 2girls, multiple girls, fuwawa abyssgard, "
        "fuwawa abyssgard (casual), mococo abyssgard, mococo abyssgard (casual), hololive, hololive english, "
        "stemiomio, :d, animal ear fluff, animal ears, bare shoulders, blonde hair, blue eyes, blue jacket, "
        "blue nails, blue streaks, dog ears, dog girl, dog tail, fang, hair intakes, hair ornament, halterneck, "
        "jacket, long hair, midriff, multicolored hair, nail polish, one eye closed, pink eyes, pink jacket, "
        "siblings, sisters, skirt, smile, streaked hair, tail"
    ),
    (
        "year 2025, newest, masterpiece, best quality, highres, safe, 1boy, 2girls, multiple girls, "
        "beatrice_(re:zero), natsuki subaru, rem_(re:zero), re:zero_kara_hajimeru_isekai_seikatsu, "
        "s (hdru2332), backpack, bag, beret, black hat, black skirt, blonde hair, blush, butterfly-shaped pupils, "
        "buttons, character doll, closed mouth, collared shirt, cowboy shot, doll, drill hair, frilled ribbon, "
        "frills, frown, hair ribbon, hat, holding strap, long hair, looking at viewer, neck ribbon, pantyhose, "
        "parted bangs, pink ribbon, pleated skirt, puffy sleeves, randoseru, red bag, ribbon, shirt"
    ),
]
VAL_NEG_PROMPT = "worst quality, low quality, bad anatomy, old, early, watermark, signature"


# ---------------------------------------------------------------------------
# 1. Image & Danbooru2026 Caption / Index Helpers
# ---------------------------------------------------------------------------
def composite_rgb(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return img.convert("RGB")


def _clean_tag_anima(tag: str) -> str:
    t = tag.strip().lower()
    return t if any(ch in t for ch in KAOMOJI_CHARS) else t.replace("_", " ")


def format_danbooru_as_anima_prompt(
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
    """Format real `nyanko-devs/danbooru2026` metadata in exact Anima prompt tag order."""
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
        sections.extend(_clean_tag_anima(t) for t in art_s.split() if t)
    sections.extend(gens[:max_general_tags])
    return ", ".join(sections)


_META_RECENCY = frozenset({"newest", "recent", "mid", "early", "old"})
_META_QUALITY = frozenset({"masterpiece", "best quality", "good quality", "normal quality", "low quality", "worst quality", "highres"})
_META_RATING = frozenset({"safe", "sensitive", "nsfw", "explicit", "general", "questionable"})

_FAD_CACHE: dict[str, dict] = {}


def load_fad_stats(path: str | Path | None) -> dict | None:
    if not path:
        return None
    key = str(path)
    if key not in _FAD_CACHE:
        p = Path(path)
        if not p.is_file():
            return None
        _FAD_CACHE[key] = torch.load(str(p), map_location="cpu", weights_only=False)
    return _FAD_CACHE[key]


def normalize_anima_caption(
    raw: str,
    tag_shuffle: bool = True,
    tag_dropout: float = 0.1,
    required_tag: str | None = None,
    fad_stats: dict | None = None,
    fad_p_min: float = 0.05,
    fad_p_max: float = 0.78,
    fad_alpha: float = 10.0,
    fad_center: float = 0.35,
    short_prompt_prob: float = 0.15,
) -> str:
    tags = [t.strip() for t in raw.split(",") if t.strip()]
    clean = [t[1:] if t.startswith("@") else t for t in tags]
    if required_tag and required_tag not in clean:
        clean.append(required_tag)

    if fad_stats is None:
        if tag_shuffle and len(clean) > 2:
            head, tail = clean[:2], clean[2:]
            random.shuffle(tail)
            clean = head + tail
        if tag_dropout > 0.0 and len(clean) > 3:
            kept = [t for t in clean if (t == required_tag) or (random.random() > tag_dropout)]
            if kept:
                clean = kept
        return ", ".join(clean)

    # Frequency-Aware Dropout (FAD, arXiv:2603.27199v1) + Category-Aware Metadata Dropout + Short-Prompt Exposure
    char_set = fad_stats["char_tags"]
    artist_set = fad_stats["artist_tags"]
    copy_set = fad_stats["copy_tags"]
    char_cooc = fad_stats["char_cooc"]
    global_freq = fad_stats["global_freq"]

    meta_year, meta_qual, meta_rat = [], [], []
    chars, copies, artists, generals = [], [], [], []
    for t in clean:
        if t.startswith("year ") or t in _META_RECENCY:
            meta_year.append(t)
        elif t in _META_QUALITY:
            meta_qual.append(t)
        elif t in _META_RATING:
            meta_rat.append(t)
        elif t in char_set:
            chars.append(t)
        elif t in copy_set:
            copies.append(t)
        elif t in artist_set:
            artists.append(t)
        else:
            generals.append(t)

    # 1. Whole-group metadata dropout (prevents over-reliance on boilerplate metadata)
    if meta_year and random.random() < 0.25:
        meta_year = []
    if meta_qual and random.random() < 0.15:
        meta_qual = []
    if meta_rat and random.random() < 0.25:
        meta_rat = []
    if copies and random.random() < 0.20:
        copies = []
    if artists and random.random() < 0.25:
        artists = []

    # 2. Protect character triggers (95% keep) so identities bind directly to trigger tags
    if chars:
        kept_chars = [c for c in chars if (c == required_tag) or (random.random() > 0.05)]
        chars = kept_chars if kept_chars else chars[:1]

    # 3. FAD sigmoid dropout on general tags based on max(P(w | char), P_global(w))
    active_coocs = [char_cooc[c] for c in chars if c in char_cooc]
    dp = fad_p_max - fad_p_min
    kept_gen = []
    for w in generals:
        if w == required_tag:
            kept_gen.append(w)
            continue
        r_eff = global_freq.get(w, 0.0)
        for co in active_coocs:
            rc = co.get(w, 0.0)
            if rc > r_eff:
                r_eff = rc
        p_drop = fad_p_min + dp / (1.0 + math.exp(-fad_alpha * (r_eff - fad_center)))
        if random.random() > p_drop:
            kept_gen.append(w)

    # 4. Short-prompt exposure (15%): cap general tags to 2..6 so short user prompts are in-distribution
    if len(kept_gen) > 6 and random.random() < short_prompt_prob:
        random.shuffle(kept_gen)
        kept_gen = kept_gen[: random.randint(2, 6)]
        if required_tag and required_tag not in kept_gen and required_tag not in chars and required_tag not in artists and required_tag not in copies:
            kept_gen.append(required_tag)
    elif tag_shuffle and len(kept_gen) > 1:
        random.shuffle(kept_gen)

    # 5. Order: 50% structured Anima section order, 50% shuffled tail after year/recency
    tail = meta_qual + meta_rat + chars + copies + artists + kept_gen
    if tag_shuffle and len(tail) > 1 and random.random() < 0.5:
        random.shuffle(tail)
    out = meta_year + tail
    return ", ".join(out) if out else ", ".join(clean[:4])


class CompactDanbooruIndex:
    """Memory-mapped flat binary index mapping Danbooru `post_id -> Anima-formatted caption`."""

    INDEX_VERSION = 1

    def __init__(self, index_dir: Path):
        self.index_dir = Path(index_dir)
        self.ids = np.load(self.index_dir / "ids.npy", mmap_mode="r")
        self.offsets = np.load(self.index_dir / "offsets.npy", mmap_mode="r")
        self._blob_file = open(self.index_dir / "captions.bin", "rb")
        self._blob = mmap.mmap(self._blob_file.fileno(), 0, access=mmap.ACCESS_READ)
        self._n = int(self.ids.shape[0])

    def __len__(self) -> int:
        return self._n

    def get(self, post_id: int) -> str | None:
        if self._n == 0:
            return None
        idx = int(np.searchsorted(self.ids, post_id))
        if idx < self._n and int(self.ids[idx]) == post_id:
            s = int(self.offsets[idx])
            e = int(self.offsets[idx + 1])
            return self._blob[s:e].decode("utf-8")
        return None

    def close(self):
        for attr in ("ids", "offsets"):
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
    def build_from_pairs(
        cls,
        index_dir: Path,
        pairs: list[tuple[int, str]],
        meta_dict: dict | None = None,
    ) -> "CompactDanbooruIndex":
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        pairs.sort(key=lambda kv: kv[0])
        n = len(pairs)
        ids_arr = np.empty(n, dtype=np.int64)
        off_arr = np.empty(n + 1, dtype=np.uint64)
        blob_tmp = index_dir / "captions.bin.tmp"
        cur = 0
        with open(blob_tmp, "wb") as bf:
            for i, (pid, cap) in enumerate(pairs):
                ids_arr[i] = pid
                off_arr[i] = cur
                b = cap.encode("utf-8")
                bf.write(b)
                cur += len(b)
            off_arr[n] = cur

        ids_tmp = index_dir / "ids.npy.tmp"
        off_tmp = index_dir / "offsets.npy.tmp"
        with open(ids_tmp, "wb") as f:
            np.save(f, ids_arr)
        with open(off_tmp, "wb") as f:
            np.save(f, off_arr)
        os.replace(blob_tmp, index_dir / "captions.bin")
        os.replace(ids_tmp, index_dir / "ids.npy")
        os.replace(off_tmp, index_dir / "offsets.npy")

        meta = dict(meta_dict or {})
        meta["version"] = cls.INDEX_VERSION
        meta["count"] = n
        meta_tmp = index_dir / "index_meta.json.tmp"
        meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(meta_tmp, index_dir / "index_meta.json")
        return cls(index_dir)

    @classmethod
    def load_or_build(
        cls,
        index_dir: Path,
        danbooru_repo: str = "nyanko-devs/danbooru2026",
        meta_parquet: str = "",
        rating_filter: str = "",
        min_score: int = -999999,
        min_year: int = 0,
        hf_token: str | None = None,
    ) -> "CompactDanbooruIndex":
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
            and (index_dir / "ids.npy").exists()
            and (index_dir / "offsets.npy").exists()
            and (index_dir / "captions.bin").exists()
        ):
            try:
                saved = json.loads(meta_path.read_text(encoding="utf-8"))
                if all(saved.get(k) == v for k, v in expected_meta.items()):
                    idx = cls(index_dir)
                    print(f"[danbooru] Loaded cached mmap index ({len(idx):,} posts) from {index_dir}", flush=True)
                    return idx
            except Exception:
                pass

        import pyarrow.parquet as pq

        if meta_parquet and Path(meta_parquet).is_file():
            pq_path = meta_parquet
        else:
            print(f"[danbooru] Downloading metadata/posts-snapshot.parquet from {danbooru_repo}...", flush=True)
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
                "id", "created_at", "rating", "score", "image_width", "image_height",
                "tag_string_artist", "tag_string_character", "tag_string_copyright", "tag_string_general",
            )
            if c in avail
        ]

        t0 = time.time()
        index_dir.mkdir(parents=True, exist_ok=True)
        raw_ids: list[np.ndarray] = []
        raw_lens: list[np.ndarray] = []
        unsorted_blob = index_dir / "captions_unsorted.bin.tmp"

        with open(unsorted_blob, "wb") as bf:
            for rg in tqdm(range(pf.num_row_groups), desc="Indexing Danbooru2026 (Anima format)"):
                tbl = pf.read_row_group(rg, columns=cols)
                ids = tbl["id"].to_pylist()
                n_rg = len(ids)
                ratings = tbl["rating"].to_pylist() if "rating" in avail else [""] * n_rg
                scores = tbl["score"].to_pylist() if "score" in avail else [0] * n_rg
                widths = tbl["image_width"].to_pylist() if "image_width" in avail else [0] * n_rg
                heights = tbl["image_height"].to_pylist() if "image_height" in avail else [0] * n_rg
                arts = tbl["tag_string_artist"].to_pylist() if "tag_string_artist" in avail else [""] * n_rg
                chars = tbl["tag_string_character"].to_pylist() if "tag_string_character" in avail else [""] * n_rg
                copys = tbl["tag_string_copyright"].to_pylist() if "tag_string_copyright" in avail else [""] * n_rg
                gens = tbl["tag_string_general"].to_pylist() if "tag_string_general" in avail else [""] * n_rg
                createds = tbl["created_at"].to_pylist() if "created_at" in avail else [None] * n_rg

                rg_ids: list[int] = []
                rg_lens: list[int] = []
                chunks_b = bytearray()

                for pid, rat, sc, iw, ih, art, ch, cp, gn, cr in zip(
                    ids, ratings, scores, widths, heights, arts, chars, copys, gens, createds
                ):
                    rat_l = (rat or "").lower()
                    if allowed_ratings and rat_l not in allowed_ratings:
                        continue
                    sc_i = int(sc or 0)
                    if min_score > -999999 and sc_i < min_score:
                        continue
                    yr = None
                    if cr is not None:
                        if hasattr(cr, "year"):
                            yr = int(cr.year)
                        else:
                            try:
                                yr = int(str(cr)[:4])
                            except ValueError:
                                yr = None
                    if min_year > 0 and yr is not None and yr < min_year:
                        continue
                    if not (gn or ch or cp):
                        continue
                    cap = format_danbooru_as_anima_prompt(
                        ch or "", cp or "", art or "", gn or "", rat_l, sc_i, yr,
                        img_w=int(iw or 0), img_h=int(ih or 0),
                    )
                    if not cap:
                        continue
                    enc = cap.encode("utf-8")
                    rg_ids.append(int(pid))
                    rg_lens.append(len(enc))
                    chunks_b.extend(enc)

                if rg_ids:
                    bf.write(chunks_b)
                    raw_ids.append(np.asarray(rg_ids, dtype=np.int64))
                    raw_lens.append(np.asarray(rg_lens, dtype=np.uint32))

        if not raw_ids:
            unsorted_blob.unlink(missing_ok=True)
            raise RuntimeError(f"Danbooru2026 index matched 0 posts with filters {expected_meta}!")

        ids_all = np.concatenate(raw_ids)
        lens_all = np.concatenate(raw_lens)
        del raw_ids, raw_lens

        if np.all(ids_all[:-1] <= ids_all[1:]):
            off_arr = np.empty(len(ids_all) + 1, dtype=np.uint64)
            off_arr[0] = 0
            np.cumsum(lens_all, dtype=np.uint64, out=off_arr[1:])
            os.replace(unsorted_blob, index_dir / "captions.bin")
        else:
            src_off = np.empty(len(ids_all) + 1, dtype=np.uint64)
            src_off[0] = 0
            np.cumsum(lens_all, dtype=np.uint64, out=src_off[1:])
            order = np.argsort(ids_all, kind="mergesort")
            ids_all = ids_all[order]
            sorted_lens = lens_all[order]
            off_arr = np.empty(len(ids_all) + 1, dtype=np.uint64)
            off_arr[0] = 0
            np.cumsum(sorted_lens, dtype=np.uint64, out=off_arr[1:])

            blob_tmp = index_dir / "captions.bin.tmp"
            with open(unsorted_blob, "rb") as sf, open(blob_tmp, "wb") as df:
                smm = mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ)
                try:
                    buf = bytearray()
                    for idx_i in order.tolist():
                        buf.extend(smm[int(src_off[idx_i]) : int(src_off[idx_i + 1])])
                        if len(buf) >= 16 * 1024 * 1024:
                            df.write(buf)
                            buf.clear()
                    if buf:
                        df.write(buf)
                finally:
                    smm.close()
            unsorted_blob.unlink(missing_ok=True)
            os.replace(blob_tmp, index_dir / "captions.bin")

        ids_tmp = index_dir / "ids.npy.tmp"
        off_tmp = index_dir / "offsets.npy.tmp"
        with open(ids_tmp, "wb") as f:
            np.save(f, ids_all)
        with open(off_tmp, "wb") as f:
            np.save(f, off_arr)
        os.replace(ids_tmp, index_dir / "ids.npy")
        os.replace(off_tmp, index_dir / "offsets.npy")

        expected_meta["count"] = int(len(ids_all))
        meta_tmp = index_dir / "index_meta.json.tmp"
        meta_tmp.write_text(json.dumps(expected_meta, indent=2), encoding="utf-8")
        os.replace(meta_tmp, meta_path)
        print(f"[danbooru] Built mmap index: {len(ids_all):,} posts in {time.time() - t0:.1f}s -> {index_dir}", flush=True)
        return cls(index_dir)


# ---------------------------------------------------------------------------
# 2. Shard Listing & HDM Shifted Square Crop Helpers
# ---------------------------------------------------------------------------
def extract_shard_id(path_str: str) -> int | None:
    m = SHARD_ID_RE.search(Path(path_str).name)
    return int(m.group(1)) if m else None


def filter_shard_range(paths: list[str], start_shard: int, num_shards: int) -> list[str]:
    end_excl = start_shard + num_shards if num_shards > 0 else 10**9
    selected: list[tuple[int, str]] = []
    for p in paths:
        sid = extract_shard_id(p)
        if sid is not None and start_shard <= sid < end_excl:
            selected.append((sid, p))
    selected.sort(key=lambda kv: kv[0])
    return [p for _, p in selected]


def list_local_tar_shards(local_dir: str | Path, start_shard: int = 0, num_shards: int = 0) -> list[str]:
    root = Path(local_dir)
    if not root.is_dir():
        return []
    tars = sorted(
        str(p) for p in root.rglob("*.tar")
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(root).parts)
    )
    if not tars:
        return []
    chosen = filter_shard_range(tars, start_shard, num_shards)
    if chosen:
        return chosen
    return tars[start_shard : start_shard + num_shards] if num_shards > 0 else tars


def list_danbooru_shards(
    danbooru_repo: str,
    start_shard: int = 0,
    num_shards: int = 0,
    hf_token: str | None = None,
) -> list[str]:
    api = HfApi(token=hf_token)
    all_files = api.list_repo_files(repo_id=danbooru_repo, repo_type="dataset")
    orig_tars = [f for f in all_files if f.startswith("original/") and f.endswith(".tar")]
    if not orig_tars:
        orig_tars = [f for f in all_files if f.endswith(".tar") and ("data-" in f or "shard" in f)]
    chosen = filter_shard_range(orig_tars, start_shard, num_shards)
    if not chosen and num_shards <= 0:
        chosen = sorted(orig_tars)
    assert chosen, f"No .tar shards found in {danbooru_repo}!"
    return chosen


def list_anima_shards(
    hf_repo: str,
    local_dir: str = "",
    start_shard: int = 120,
    num_shards: int = 80,
    hf_token: str | None = None,
) -> tuple[bool, list[str]]:
    """List Anima-gen paired img+txt `.tar` shards from `local_dir` (if present) or HF `hf_repo`."""
    if local_dir:
        local_tars = list_local_tar_shards(local_dir, start_shard, num_shards)
        if local_tars:
            return True, local_tars
    api = HfApi(token=hf_token)
    all_files = [
        f for f in api.list_repo_files(repo_id=hf_repo, repo_type="dataset")
        if f.endswith(".tar") and ("data-" in f or "shard" in f)
    ]
    chosen = filter_shard_range(all_files, start_shard, num_shards)
    if not chosen and num_shards <= 0:
        chosen = sorted(all_files)
    assert chosen, (
        f"No .tar shards found in {hf_repo} for range [{start_shard:04d}..{start_shard + num_shards - 1:04d}]! "
        f"(Total tar files in repo: {len(all_files)})"
    )
    return False, chosen


def download_tar_xet(hf_repo: str, rel_path: str, hf_token: str | None) -> str:
    return hf_hub_download(repo_id=hf_repo, filename=rel_path, repo_type="dataset", token=hf_token)


def cleanup_cached_tar(local_path: str):
    try:
        p = Path(local_path)
        real_p = p.resolve()
        p.unlink(missing_ok=True)
        if real_p != p and real_p.exists():
            real_p.unlink(missing_ok=True)
    except Exception:
        pass


_CROP_POS_CACHE: dict[tuple[int, int, int, int], torch.Tensor] = {}


def get_cached_cropped_pos(crop_h_tok: int, crop_w_tok: int, target_h_tok: int, target_w_tok: int) -> torch.Tensor:
    key = (crop_h_tok, crop_w_tok, target_h_tok, target_w_tok)
    pm = _CROP_POS_CACHE.get(key)
    if pm is None:
        pm = make_cropped_pos(crop_h_tok, crop_w_tok, target_h_tok, target_w_tok)
        _CROP_POS_CACHE[key] = pm
    return pm


def resize_snap_short_side_pil(
    img: Image.Image,
    short_side: int = 512,
    snap_multiple: int = 16,
    max_long_side: int = 1024,
) -> Image.Image:
    """
    Resize shortest side to `short_side` (preserving aspect ratio, capping long side to `max_long_side`),
    center-cropping to exact multiples of `snap_multiple` (16px = 2x EQ-SDXL patch stride).
    Used when pre-caching full-AR EQ-SDXL latents for on-the-fly HDM Shifted Square Crop!
    """
    img = composite_rgb(img)
    w, h = img.size
    scale = float(short_side) / float(min(w, h))
    new_w = max(short_side, int(round(w * scale)))
    new_h = max(short_side, int(round(h * scale)))
    if new_w != w or new_h != h:
        img = img.resize((new_w, new_h), Image.Resampling.BILINEAR, reducing_gap=3.0)
    w, h = img.size
    target_w = min(max_long_side, max(short_side, (w // snap_multiple) * snap_multiple))
    target_h = min(max_long_side, max(short_side, (h // snap_multiple) * snap_multiple))
    if target_w != w or target_h != h:
        x0 = (w - target_w) // 2
        y0 = (h - target_h) // 2
        img = img.crop((x0, y0, x0 + target_w, y0 + target_h))
    return img


def shifted_square_crop_pil(
    img: Image.Image,
    crop_size: int = 512,
    token_stride: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """
    HDM Shifted Square Crop (TechReport Sec. 3.5) on a PIL image:
      1. Resize shortest side to `crop_size` (preserving AR).
      2. Snap `(target_h, target_w)` to multiples of `token_stride` (`16` for EQ-SDXL p=2).
      3. Extract a random token-aligned `crop_size x crop_size` square crop.
      4. Return `(u8_crop [3, S, S], pos_map [(S/16)^2, 2], log_ar)`.
    """
    if img.mode != "RGB":
        img = composite_rgb(img)
    w, h = img.size
    if min(w, h) != crop_size:
        scale = float(crop_size) / float(min(w, h))
        new_w = max(crop_size, int(round(w * scale)))
        new_h = max(crop_size, int(round(h * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.BILINEAR, reducing_gap=3.0)
        w, h = new_w, new_h

    target_w = max(crop_size, (w // token_stride) * token_stride)
    target_h = max(crop_size, (h // token_stride) * token_stride)
    if target_w != w or target_h != h:
        x0 = (w - target_w) // 2
        y0 = (h - target_h) // 2
        img = img.crop((x0, y0, x0 + target_w, y0 + target_h))

    log_ar = math.log(float(target_w) / float(target_h))
    crop_h_tok, crop_w_tok = 0, 0
    if target_h > target_w:
        max_steps = (target_h - target_w) // token_stride
        crop_h_tok = random.randint(0, max_steps) if max_steps > 0 else 0
        y0 = crop_h_tok * token_stride
        crop = img.crop((0, y0, crop_size, y0 + crop_size))
    elif target_w > target_h:
        max_steps = (target_w - target_h) // token_stride
        crop_w_tok = random.randint(0, max_steps) if max_steps > 0 else 0
        x0 = crop_w_tok * token_stride
        crop = img.crop((x0, 0, x0 + crop_size, crop_size))
    else:
        crop = img

    u8_crop = torch.from_numpy(np.asarray(crop, dtype=np.uint8).transpose(2, 0, 1).copy())
    pos_map = get_cached_cropped_pos(
        crop_h_tok, crop_w_tok, target_h // token_stride, target_w // token_stride
    )
    return u8_crop, pos_map, log_ar


def shifted_square_crop_latent(
    z: torch.Tensor,
    crop_lat_size: int = 64,
    patch_size: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """
    On-the-fly HDM Shifted Square Crop directly in latent space `[4, lat_h, lat_w]`:
    extracts a random patch-aligned `[4, crop_lat_size, crop_lat_size]` crop + `pos_map` + `log_ar`.
    """
    _, lat_h, lat_w = z.shape
    lat_h = (lat_h // patch_size) * patch_size
    lat_w = (lat_w // patch_size) * patch_size
    z = z[:, :lat_h, :lat_w]
    if min(lat_h, lat_w) != crop_lat_size:
        scale = float(crop_lat_size) / float(min(lat_h, lat_w))
        new_h = max(crop_lat_size, int(round(lat_h * scale / patch_size)) * patch_size)
        new_w = max(crop_lat_size, int(round(lat_w * scale / patch_size)) * patch_size)
        z = F.interpolate(z.unsqueeze(0).float(), size=(new_h, new_w), mode="bilinear", align_corners=False).squeeze(0).to(z.dtype)
        lat_h, lat_w = new_h, new_w

    log_ar = math.log(float(lat_w) / float(lat_h))
    crop_h_tok, crop_w_tok = 0, 0
    if lat_h > lat_w:
        max_steps = (lat_h - lat_w) // patch_size
        crop_h_tok = random.randint(0, max_steps) if max_steps > 0 else 0
        y0 = crop_h_tok * patch_size
        z_crop = z[:, y0 : y0 + crop_lat_size, :crop_lat_size]
    elif lat_w > lat_h:
        max_steps = (lat_w - lat_h) // patch_size
        crop_w_tok = random.randint(0, max_steps) if max_steps > 0 else 0
        x0 = crop_w_tok * patch_size
        z_crop = z[:, :crop_lat_size, x0 : x0 + crop_lat_size]
    else:
        z_crop = z[:, :crop_lat_size, :crop_lat_size]

    pos_map = get_cached_cropped_pos(
        crop_h_tok, crop_w_tok, lat_h // patch_size, lat_w // patch_size
    )
    return z_crop.contiguous(), pos_map, log_ar


# ---------------------------------------------------------------------------
# 3. EQ-SDXL-VAE Helpers
# ---------------------------------------------------------------------------
def get_eq_sdxl_stats(vae: AutoencoderKL, device: torch.device, dtype: torch.dtype):
    mean = torch.tensor(vae.config.latents_mean, device=device, dtype=dtype).view(1, -1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device, dtype=dtype).view(1, -1, 1, 1)
    return mean, std


@torch.no_grad()
def encode_eq_sdxl_u8(
    vae: AutoencoderKL,
    u8_imgs: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    amp_dtype: torch.dtype,
    sample_mode: str = "sample",
) -> torch.Tensor:
    """Compact uint8 `[B, 3, H, W]` on GPU -> normalized EQ-SDXL `[B, 4, H/8, W/8]` FP32."""
    x = u8_imgs.to(dtype=amp_dtype).mul_(1.0 / 127.5).sub_(1.0)
    with torch.amp.autocast(u8_imgs.device.type, dtype=amp_dtype, enabled=(u8_imgs.device.type == "cuda")):
        dist = vae.encode(x).latent_dist
        z = dist.sample() if sample_mode == "sample" else dist.mode()
    return (z.float() - mean.float()) / std.float()


@torch.no_grad()
def decode_eq_sdxl(
    vae: AutoencoderKL, latents: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
) -> list[Image.Image]:
    latents = latents.to(mean.dtype) * std + mean
    imgs = torch.cat([vae.decode(z.unsqueeze(0)).sample for z in latents], dim=0)
    imgs = (imgs.float() / 2.0 + 0.5).clamp(0.0, 1.0)
    imgs = (imgs.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype("uint8")
    return [Image.fromarray(arr) for arr in imgs]


# ---------------------------------------------------------------------------
# 4. Lightweight Encoder-Only CroCo v2 ViT-Base (86M params, RoPE100, exact Naver weights)
# ---------------------------------------------------------------------------
class _CroCoRoPE2D(nn.Module):
    def __init__(self, freq: float = 100.0, head_dim: int = 64, max_grid: int = 64):
        super().__init__()
        d = head_dim // 2
        inv_freq = 1.0 / (float(freq) ** (torch.arange(0, d, 2, dtype=torch.float32) / float(d)))
        t = torch.arange(max_grid, dtype=torch.float32)
        freqs = torch.cat((torch.einsum("i,j->ij", t, inv_freq),) * 2, dim=-1)
        self.register_buffer("_cos", freqs.cos(), persistent=False)
        self.register_buffer("_sin", freqs.sin(), persistent=False)

    @staticmethod
    def _rot_half(x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 2
        return torch.cat((-x[..., h:], x[..., :h]), dim=-1)

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        cos = self._cos.to(device=tokens.device, dtype=tokens.dtype)
        sin = self._sin.to(device=tokens.device, dtype=tokens.dtype)
        y, x = tokens.chunk(2, dim=-1)
        cy = F.embedding(positions[:, :, 0], cos).unsqueeze(1)
        sy = F.embedding(positions[:, :, 0], sin).unsqueeze(1)
        cx = F.embedding(positions[:, :, 1], cos).unsqueeze(1)
        sx = F.embedding(positions[:, :, 1], sin).unsqueeze(1)
        return torch.cat((y * cy + self._rot_half(y) * sy, x * cx + self._rot_half(x) * sx), dim=-1)


class _CroCoEncMlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _CroCoEncAttn(nn.Module):
    def __init__(self, dim: int, num_heads: int, rope: _CroCoRoPE2D):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.rope = rope

    def forward(self, x: torch.Tensor, xpos: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self.rope(qkv[0], xpos), self.rope(qkv[1], xpos), qkv[2]
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class _CroCoEncBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, rope: _CroCoRoPE2D, norm_layer):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = _CroCoEncAttn(dim, num_heads, rope)
        self.norm2 = norm_layer(dim)
        self.mlp = _CroCoEncMlp(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor, xpos: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), xpos)
        x = x + self.mlp(self.norm2(x))
        return x


class _CroCoPatchEmbed(nn.Module):
    def __init__(self, img_size: int = 224, patch_size: int = 16, embed_dim: int = 768):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        g = img_size // patch_size
        ys, xs = torch.arange(g, dtype=torch.long), torch.arange(g, dtype=torch.long)
        self.register_buffer("_default_pos", torch.cartesian_prod(ys, xs).view(1, g * g, 2), persistent=False)
        self._default_g = g

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = x.size(0)
        f = self.proj(x)
        gh, gw = f.shape[2], f.shape[3]
        if gh == self._default_g and gw == self._default_g:
            pos = self._default_pos.to(device=x.device).expand(b, -1, 2)
        else:
            ys = torch.arange(gh, device=x.device, dtype=torch.long)
            xs = torch.arange(gw, device=x.device, dtype=torch.long)
            pos = torch.cartesian_prod(ys, xs).view(1, gh * gw, 2).expand(b, -1, 2)
        return f.flatten(2).transpose(1, 2), pos


class CroCoV2Encoder(nn.Module):
    """
    Encoder-only CroCo v2 ViT-Base (`86M` params, `RoPE100`, `dim=768`).
    Loads encoder keys directly (`strict=True` on encoder keys) from official Naver
    `CroCo_V2_ViTBase_SmallDecoder.pth` or `CroCo_V2_ViTBase_BaseDecoder.pth`.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        rope_freq: float = 100.0,
    ):
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.img_size = int(img_size)
        self.embed_dim = int(embed_dim)
        self.patch_embed = _CroCoPatchEmbed(img_size, patch_size, embed_dim)
        self.rope = _CroCoRoPE2D(freq=rope_freq, head_dim=embed_dim // num_heads)
        self.enc_blocks = nn.ModuleList([
            _CroCoEncBlock(embed_dim, num_heads, mlp_ratio, self.rope, norm_layer) for _ in range(depth)
        ])
        self.enc_norm = norm_layer(embed_dim)
        self.register_buffer("_img_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_img_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def load_croco_checkpoint(self, ckpt_path: str | Path):
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        raw_sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        enc_sd = {
            k: v for k, v in raw_sd.items()
            if k.startswith(("patch_embed.", "enc_blocks.", "enc_norm."))
        }
        missing, unexpected = self.load_state_dict(enc_sd, strict=True)
        assert not missing and not unexpected, f"CroCoV2Encoder mismatch: missing={missing}, unexpected={unexpected}"

    @torch.no_grad()
    def encode_tokens(self, u8_imgs: torch.Tensor) -> torch.Tensor:
        """`[B, 3, H, W]` uint8 (`0..255`) or float (`0..1`) -> `[B, N_patches, 768]`."""
        x = u8_imgs.float()
        if u8_imgs.dtype == torch.uint8:
            x = x.mul_(1.0 / 255.0)
        if x.shape[-2] != self.img_size or x.shape[-1] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False, antialias=True)
        mean = self._img_mean.to(device=x.device, dtype=x.dtype)
        std = self._img_std.to(device=x.device, dtype=x.dtype)
        x = (x - mean) / std
        target_dtype = self.patch_embed.proj.weight.dtype
        feat, pos = self.patch_embed(x.to(dtype=target_dtype))
        for blk in self.enc_blocks:
            feat = blk(feat, pos)
        return self.enc_norm(feat)

    @torch.no_grad()
    def encode_cls(self, u8_imgs: torch.Tensor) -> torch.Tensor:
        """Mean-pooled CroCo v2 ViT-Base global semantic vector `[B, 768]` in FP32."""
        return self.encode_tokens(u8_imgs).float().mean(dim=1)


def download_croco_v2_base(
    cache_dir: str | Path = "/data/hf_cache/croco",
    model_name: str = "CroCo_V2_ViTBase_SmallDecoder.pth",
) -> Path:
    """Download official Naver CroCo v2 ViT-Base checkpoint (uses curl if available, else urllib)."""
    import shutil
    import subprocess

    url = CROCO_V2_BASE_URLS[model_name]
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / model_name
    if dst.is_file() and dst.stat().st_size > 100_000_000:
        return dst
    tmp = dst.with_suffix(".pth.tmp")
    print(f"[croco] Downloading {model_name} from Naver Labs...", flush=True)
    curl_bin = shutil.which("curl")
    if curl_bin:
        subprocess.run([curl_bin, "-L", "--retry", "3", "--connect-timeout", "20", "-o", str(tmp), url], check=True)
    else:
        urllib.request.urlretrieve(url, str(tmp))
    os.replace(tmp, dst)
    print(f"[croco] Downloaded -> {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
    return dst


# ---------------------------------------------------------------------------
# 5. Qwen3 Multi-Layer TE, HDM Model Loader, Optimizer & Checkpoint Helpers
# ---------------------------------------------------------------------------
def parse_te_layers(spec: str, num_hidden_layers: int) -> list[int]:
    if not spec or not spec.strip():
        return [num_hidden_layers]
    layers = [int(x.strip()) for x in spec.split(",") if x.strip()]
    for l_idx in layers:
        assert 1 <= l_idx <= num_hidden_layers, f"Invalid TE layer {l_idx} (must be in 1..{num_hidden_layers})"
    return layers


class MultiLayerTextEncoder(nn.Module):
    """Concatenates selected Qwen3 layers (RMSNorm on intermediate layers, native final RMSNorm on last)."""

    def __init__(self, qwen_model: nn.Module, layers: list[int]):
        super().__init__()
        self.qwen = qwen_model
        self.layers = list(layers)
        self.num_layers = int(qwen_model.config.num_hidden_layers)
        self.need_hidden = any(l_idx != self.num_layers for l_idx in self.layers)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.qwen(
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


def clean_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        if k.startswith(("vae.", "vae_mean", "vae_std", "te.")):
            continue
        nk = k.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
        for pfx in ("unet.model.", "unet.", "model.", "xudit."):
            if nk.startswith(pfx):
                nk = nk[len(pfx) :]
        out[nk] = v
    return out


def _adapt_ctx_proj_weight(
    state_dict: dict[str, torch.Tensor],
    model: XUDiT,
    te_layers: list[int],
    num_hidden_layers: int,
    base_ctx_dim: int,
) -> str | None:
    k = "ctx_proj.weight"
    if k not in state_dict or model.ctx_proj is None:
        return None
    w_ckpt = state_dict[k]
    w_model = model.ctx_proj.weight
    if w_ckpt.shape == w_model.shape:
        return None
    if w_ckpt.shape[0] == w_model.shape[0] and w_ckpt.shape[1] == base_ctx_dim and w_model.shape[1] == base_ctx_dim * len(te_layers):
        w_new = torch.zeros_like(w_model, dtype=w_ckpt.dtype, device=w_ckpt.device)
        slot = te_layers.index(num_hidden_layers) if num_hidden_layers in te_layers else (len(te_layers) - 1)
        w_new[:, slot * base_ctx_dim : (slot + 1) * base_ctx_dim] = w_ckpt
        state_dict[k] = w_new
        return f"widened ctx_proj {tuple(w_ckpt.shape)} -> {tuple(w_new.shape)} (pretrained in layer-{te_layers[slot]} slot)"
    raise RuntimeError(f"Incompatible {k}: checkpoint={tuple(w_ckpt.shape)} vs model={tuple(w_model.shape)}")


def _is_mmdit_txt_key(key: str) -> bool:
    return "_txt" in key and (
        ".attn_txt_" in key
        or ".attn_pre_norm_txt." in key
        or ".mlp_txt." in key
        or ".mlp_pre_norm_txt." in key
        or ".xattn_txt_" in key
        or ".xattn_pre_norm_txt." in key
    )


def load_hdm_eqsdxl(
    hdm_repo: str = "KBlueLeaf/HDM-xut-340M-anime",
    device: torch.device | str = "cpu",
    grad_ckpt: str | bool = False,
    resume_path: str = "",
    init_ckpt_local: str = "",
    hf_token: str | None = None,
    mmdit_layers: int = 4,
    mmdit_separate_attn: bool = True,
    te_layers: list[int] | None = None,
    te_num_hidden_layers: int = 28,
    reg_cls_dim: int = 0,
    tread_grid_size: int = 4,
    tread_rate: float | None = None,
) -> XUDiT:
    """
    Load native 4ch p=2 `XUDiT` from base `KBlueLeaf/HDM-xut-340M-anime` (or `resume_path`/`init_ckpt_local`)
    with MMDiT4 + 3-layer Qwen3-0.6B + 4x4 Stratified TREAD + optional REG CLS (`reg_cls_dim=768`).
    """
    cfg_path = hf_hub_download(hdm_repo, "transformer/config.json", token=hf_token)
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    for k in list(cfg.keys()):
        if k.startswith("_"):
            cfg.pop(k)

    base_ctx_dim = int(cfg["ctx_dim"])
    te_layers = te_layers or [te_num_hidden_layers]
    cfg["ctx_dim"] = base_ctx_dim * len(te_layers)
    if mmdit_layers > 0:
        cfg["mmdit_layers"] = int(mmdit_layers)
        cfg["mmdit_separate_attn"] = bool(mmdit_separate_attn)
    if reg_cls_dim > 0:
        cfg["reg_cls_dim"] = int(reg_cls_dim)
    if cfg.get("tread_config") is not None:
        tc = dict(cfg["tread_config"])
        if tread_grid_size is not None and int(tread_grid_size) > 0:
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
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith(("tag_ple.", "d_emb.", "w_emb.", "lfq_cond."))}

    has_mmdit = any(_is_mmdit_txt_key(k) for k in state_dict)
    has_reg = any(k.startswith("reg_cls_") for k in state_dict)
    has_addon = any(k.startswith("addon_info_embs_proj.") for k in state_dict)
    if mmdit_layers == 0 and has_mmdit:
        state_dict = {k: v for k, v in state_dict.items() if not _is_mmdit_txt_key(k)}
    if reg_cls_dim == 0 and has_reg:
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("reg_cls_")}

    need_clone_mmdit = mmdit_layers > 0 and not has_mmdit
    need_init_reg = reg_cls_dim > 0 and not has_reg
    need_init_addon = hasattr(model, "addon_info_embs_proj") and not has_addon
    if need_clone_mmdit or need_init_reg or need_init_addon:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        bad_missing = [
            k for k in missing
            if not (need_clone_mmdit and _is_mmdit_txt_key(k))
            and not (need_init_reg and k.startswith("reg_cls_"))
            and not (need_init_addon and k.startswith("addon_info_embs_proj."))
        ]
        assert not bad_missing and not unexpected, f"Checkpoint mismatch loading {src_label}: missing={bad_missing}, unexpected={unexpected}"
        if need_init_addon:
            print("  [arch] Initialized zero-output `addon_info_embs_proj` (not in 512px stage ckpt).", flush=True)
        if need_clone_mmdit:
            n_cloned = model.clone_mmdit_txt_from_img()
            print(f"  [arch] Cloned {n_cloned} MMDiT block(s) 1:1 from img stream.", flush=True)
        if need_init_reg:
            print(f"  [reg] Freshly initialized REG CLS entanglement modules (cls_dim={reg_cls_dim}, x-prediction head zero-init).", flush=True)
    else:
        model.load_state_dict(state_dict, strict=True)

    print(
        f"Loaded HDM-340M from {src_label} (tot={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M, "
        f"reg_cls_dim={reg_cls_dim}, tread_grid={model.tread_grid_size})",
        flush=True,
    )
    if ctx_msg:
        print(f"  [te] {ctx_msg}", flush=True)
    model.set_grad_ckpt(grad_ckpt)
    return model.to(device)


def build_mup_optimizer(
    model: nn.Module,
    base_lr: float,
    weight_decay: float = 0.01,
    use_cuda: bool = True,
    cautious_wd: bool = True,
    reg_cls_lr: float | None = None,
) -> torch.optim.Optimizer:
    grouped: dict[tuple[float, float], list[nn.Parameter]] = defaultdict(list)
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if reg_cls_lr is not None and name.startswith("reg_cls_"):
            eff_lr = float(reg_cls_lr)
            eff_wd = 0.0 if (param.ndim < 2 or "norm" in name or "pos" in name) else weight_decay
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


def load_val_prompts(prompts_file: str, num_prompts: int = 12) -> list[str]:
    if prompts_file and Path(prompts_file).exists():
        lines = [l.strip() for l in Path(prompts_file).read_text(encoding="utf-8").splitlines() if l.strip()]
        return [re.sub(r"^\[\d+\]\s*", "", l) for l in lines][:num_prompts]
    return list(VAL_PROMPTS[:num_prompts])


def cast_state_dict_floating(sd: dict[str, torch.Tensor], dtype: torch.dtype | None) -> dict[str, torch.Tensor]:
    if dtype is None:
        return sd
    return {k: (v.to(dtype=dtype) if v.is_floating_point() else v) for k, v in sd.items()}


def atomic_save_safetensors(sd: dict[str, torch.Tensor], dst: Path):
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    save_file(sd, str(tmp))
    os.replace(tmp, dst)


def prune_old_checkpoints(out_dir: Path, keep_last_n: int, prefix: str = "hdm_reg_") -> list[str]:
    if keep_last_n <= 0:
        return []
    tagged = [
        p for p in out_dir.glob(f"{prefix}*.safetensors")
        if p.is_file() and not p.name.endswith("_latest.safetensors")
    ]
    if len(tagged) <= keep_last_n:
        return []
    tagged.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    removed = []
    for old_p in tagged[keep_last_n:]:
        try:
            old_p.unlink(missing_ok=True)
            removed.append(old_p.name)
        except Exception:
            pass
    return removed
