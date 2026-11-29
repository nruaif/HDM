"""
Gemma-4-E2B Style Per-Layer Embeddings (PLE) for Unordered Danbooru Tags.

Injects layer-specific, context-gated tag embeddings directly into the `K` unordered
tag token slots concatenated inside `XUDiT`'s residual stream (`x = [x_img, x_qwen, x_tags]`):

    At Layer 0:
        e0      = base_emb(tag_ids)                                  # [B, K, d_base]
        x_tags  = in_proj(e0) * valid_mask                           # [B, K, D]
        ple_all = (ple_emb(tag_ids) + per_layer_model_proj(e0)) / sqrt(2)
                                                                     # [B, K, L, d_ple]

    At Every Block l in 0 .. L-1 (right before SelfAttention):
        gate    = gelu(gate_l(h_tags))                               # [B, K, d_ple]
        delta   = norm_l(proj_l(gate * ple_all[:, :, l, :]))         # [B, K, D]
        h_tags  = h_tags + (alpha_l * delta) * valid_mask            # [B, K, D]

Key properties:
  - 100% permutation-invariant on unordered tag sets (zero causal order bias)
  - Exact Step-0 identity on pretrained XUDiT weights (`alpha_l = 0`, clean O(1) Step-1 grads,
    no `RMSNorm(0)` gradient explosion)
  - Rare-tag generalization via Gemma 4 E2B's `1/sqrt(2)` blend of shared base embedding +
    layer-specific PLE table
  - Lookup table is 0 FLOPs and offloadable to CPU RAM at inference
"""

from __future__ import annotations

import json
import math
import subprocess
import tarfile
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class _FusedRMSNorm(nn.Module):
    """Dtype-matched RMSNorm so PyTorch dispatches to the fused BF16/FP32 kernel with zero warnings."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)


class TagPLEInjector(nn.Module):
    """Per-block Gemma-4-E2B context-sensitive GeLU gate + up-projection (`d_ple -> D`)."""

    def __init__(self, dim: int, d_ple: int = 256):
        super().__init__()
        self.gate = nn.Linear(dim, d_ple, bias=True)
        self.proj = nn.Linear(d_ple, dim, bias=False)
        self.norm = _FusedRMSNorm(dim)
        # Zero-init residual scale OUTSIDE RMSNorm => exact Step-0 identity with clean O(1) Step-1 grads
        self.alpha = nn.Parameter(torch.zeros(dim))
        nn.init.normal_(self.gate.weight, mean=0.0, std=1.0 / math.sqrt(dim))
        nn.init.constant_(self.gate.bias, 0.5)
        nn.init.normal_(self.proj.weight, mean=0.0, std=1.0 / math.sqrt(d_ple))

    def forward(
        self,
        h_tags: torch.Tensor,
        ple_l: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        g = F.gelu(self.gate(h_tags))
        delta = self.norm(self.proj(g * ple_l.to(g.dtype)))
        return h_tags + (self.alpha.to(delta.dtype) * delta).to(h_tags.dtype) * valid_mask.to(h_tags.dtype)


class TagPLEEmbedder(nn.Module):
    """
    Gemma-4-E2B Per-Layer Tag Embedding module for `XUDiT`.
    Stores:
      - `base_emb`             : shared `Embedding(V, d_base)`
      - `in_proj`              : `Linear(d_base, dim)` for Layer-0 residual stream init
      - `ple_emb`              : packed `Embedding(V, num_layers * d_ple)` (0-FLOP lookup)
      - `per_layer_model_proj` : Gemma 4 E2B shared-base -> per-layer blend (`1 / sqrt(2)`)
      - `injectors`            : `num_layers` per-block `TagPLEInjector` modules
    """

    def __init__(
        self,
        vocab_size: int = 65536,
        num_layers: int = 20,
        dim: int = 1024,
        d_ple: int = 256,
        d_base: int = 256,
        sparse: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.dim = dim
        self.d_ple = d_ple
        self.d_base = d_base
        self.sparse = sparse

        self.base_emb = nn.Embedding(vocab_size, d_base, padding_idx=0, sparse=sparse)
        self.in_proj = nn.Linear(d_base, dim, bias=False)
        self.ple_emb = nn.Embedding(vocab_size, num_layers * d_ple, padding_idx=0, sparse=sparse)
        self.per_layer_model_proj = nn.Linear(d_base, num_layers * d_ple, bias=False)
        self.ple_norm = _FusedRMSNorm(d_ple)
        self.injectors = nn.ModuleList([TagPLEInjector(dim, d_ple) for _ in range(num_layers)])

        nn.init.normal_(self.base_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.ple_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.base_emb.weight[0].zero_()
            self.ple_emb.weight[0].zero_()
        nn.init.normal_(self.in_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.per_layer_model_proj.weight, mean=0.0, std=1.0 / math.sqrt(d_base))

    def embed(
        self, tag_ids: torch.Tensor, target_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            tag_ids: `[B, K]` int64 tag IDs (`0` = `<pad>`).
        Returns:
            x_tags    : `[B, K, dim]` Layer-0 tag embeddings to concat into `x`.
            ple_all   : `[B, K, num_layers, d_ple]` per-layer tag embeddings.
            tag_valid : `[B, K, 1]` float/amp mask (`1` for real tag, `0` for `<pad>`).
        """
        b, k = tag_ids.shape
        e0 = self.base_emb(tag_ids)  # [B, K, d_base]
        x_tags = self.in_proj(e0).to(target_dtype)
        valid = (tag_ids != 0).unsqueeze(-1).to(x_tags.dtype)  # [B, K, 1]
        x_tags = x_tags * valid

        ple_raw = self.ple_emb(tag_ids).view(b, k, self.num_layers, self.d_ple)
        ple_shared = self.per_layer_model_proj(e0).view(b, k, self.num_layers, self.d_ple)
        ple_all = (ple_raw.to(ple_shared.dtype) + ple_shared) * (1.0 / math.sqrt(2.0))
        ple_all = self.ple_norm(ple_all).to(target_dtype) * valid.unsqueeze(-2)
        return x_tags, ple_all, valid


class DanbooruTagVocab:
    """
    Canonical frequency-sorted Danbooru tag vocabulary (`0 = <pad>`, `1..vocab_size-1`).
    Maps both underscore (`blue_hair`) and space (`blue hair`) / `@artist` tag forms.
    """

    def __init__(self, tags: list[str], vocab_size: int = 65536):
        self.vocab_size = vocab_size
        trimmed = tags[: vocab_size - 1]
        self.id_to_tag: list[str] = ["<pad>"] + trimmed
        self.tag_to_id: dict[str, int] = {}
        for idx, t in enumerate(trimmed, start=1):
            tl = t.strip().lower()
            if not tl:
                continue
            self.tag_to_id.setdefault(tl, idx)
            # Also register space-normalized variant so captions with spaces match underscore vocab.tsv
            t_sp = tl.replace("_", " ")
            self.tag_to_id.setdefault(t_sp, idx)

    def save_json(self, path: str | Path):
        Path(path).write_text(json.dumps(self.id_to_tag[1:], ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_file(cls, path: str | Path, vocab_size: int = 65536) -> "DanbooruTagVocab":
        p = Path(path)
        if p.suffix.lower() == ".json":
            tags = json.loads(p.read_text(encoding="utf-8"))
            return cls(tags, vocab_size=vocab_size)
        # TSV format from danbooru2026_tags_uint32 (`id\ttag\tcategory\tcount`)
        tags: list[str] = []
        with p.open("r", encoding="utf-8") as f:
            first = f.readline()
            parts0 = first.rstrip("\n").split("\t")
            if len(parts0) >= 2 and parts0[0].isdigit():
                tags.append(parts0[1])
            elif len(parts0) == 1 and parts0[0].strip() and parts0[0].strip().lower() != "tag":
                tags.append(parts0[0].strip())
            for line in f:
                if len(tags) >= vocab_size - 1:
                    break
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2:
                    tags.append(parts[1])
                elif parts and parts[0].strip():
                    tags.append(parts[0].strip())
        return cls(tags, vocab_size=vocab_size)

    @classmethod
    def load_or_build(
        cls,
        vocab_path: str = "",
        vocab_repo: str = "Shio-Koube/danbooru2026-tags-uint32",
        cache_file: Path | None = None,
        fallback_captions: list[str] | None = None,
        vocab_size: int = 65536,
        hf_token: str | None = None,
    ) -> "DanbooruTagVocab":
        # 1. Explicit local file
        if vocab_path and Path(vocab_path).exists():
            v = cls.from_file(vocab_path, vocab_size=vocab_size)
            print(f"[tag-vocab] Loaded {len(v.id_to_tag) - 1:,} tags from {vocab_path}", flush=True)
            return v

        # 2. Cached JSON inside out_dir/cache_dir
        if cache_file is not None and cache_file.exists():
            v = cls.from_file(cache_file, vocab_size=vocab_size)
            print(f"[tag-vocab] Loaded cached {len(v.id_to_tag) - 1:,} tags from {cache_file}", flush=True)
            return v

        # 3. Extract canonical vocab.tsv from HF `Shio-Koube/danbooru2026-tags-uint32`
        if vocab_repo:
            try:
                from huggingface_hub import hf_hub_download

                print(f"[tag-vocab] Fetching canonical vocab.tsv from {vocab_repo}...", flush=True)
                archive = hf_hub_download(
                    repo_id=vocab_repo,
                    filename="danbooru2026_tags_uint32.tar.zst",
                    repo_type="dataset",
                    token=hf_token,
                )
                extracted_tsv = (cache_file.parent if cache_file else Path(".")) / "_danbooru_vocab.tsv"
                extracted_tsv.parent.mkdir(parents=True, exist_ok=True)
                ok = False
                # Try Python `zstandard` streaming first (stops as soon as vocab.tsv is read)
                try:
                    import zstandard as zstd

                    with open(archive, "rb") as fh:
                        dctx = zstd.ZstdDecompressor()
                        with dctx.stream_reader(fh) as reader:
                            with tarfile.open(fileobj=reader, mode="r|") as tf:
                                for m in tf:
                                    if m.isfile() and m.name.endswith("vocab.tsv"):
                                        extracted_tsv.write_bytes(tf.extractfile(m).read())
                                        ok = True
                                        break
                except Exception:
                    pass

                # Fallback to system `tar --zstd` / `zstd -dc`
                if not ok:
                    cmd = f'zstd -dc "{archive}" | tar -xOf - --wildcards "*vocab.tsv"'
                    res = subprocess.run(["bash", "-c", cmd], capture_output=True)
                    if res.returncode == 0 and res.stdout:
                        extracted_tsv.write_bytes(res.stdout)
                        ok = True

                if ok and extracted_tsv.exists():
                    v = cls.from_file(extracted_tsv, vocab_size=vocab_size)
                    if cache_file is not None:
                        cache_file.parent.mkdir(parents=True, exist_ok=True)
                        v.save_json(cache_file)
                    try:
                        extracted_tsv.unlink()
                    except Exception:
                        pass
                    print(f"[tag-vocab] Extracted canonical Danbooru2026 top-{len(v.id_to_tag) - 1:,} vocab -> {cache_file}", flush=True)
                    return v
            except Exception as e:
                print(f"[tag-vocab warn] Could not extract vocab.tsv from {vocab_repo}: {e}", flush=True)

        # 4. Fallback: build deterministic frequency-sorted vocab from dataset captions
        counts: Counter[str] = Counter()
        for cap in (fallback_captions or []):
            for raw_t in cap.split(","):
                t = raw_t.strip().lstrip("@").lower()
                if t:
                    counts[t.replace(" ", "_")] += 1
        tags = [t for t, _ in counts.most_common(vocab_size - 1)]
        v = cls(tags, vocab_size=vocab_size)
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            v.save_json(cache_file)
        print(f"[tag-vocab] Built fallback vocab with {len(v.id_to_tag) - 1:,} tags -> {cache_file}", flush=True)
        return v

    def encode_caption(self, caption: str, max_tags: int = 64) -> list[int]:
        if not caption:
            return []
        ids: list[int] = []
        seen: set[int] = set()
        for raw_t in caption.split(","):
            t = raw_t.strip()
            if not t:
                continue
            if t.startswith("@"):
                t = t[1:]
            tl = t.lower()
            tid = self.tag_to_id.get(tl)
            if tid is None:
                tid = self.tag_to_id.get(tl.replace(" ", "_"))
            if tid is not None and tid not in seen:
                seen.add(tid)
                ids.append(tid)
                if len(ids) >= max_tags:
                    break
        return ids

    def encode_batch(
        self,
        captions: list[str],
        max_tags: int = 64,
        pad_to_multiple_of: int = 8,
    ) -> torch.Tensor:
        """Encode a batch of captions into `[B, K]` int64 unordered tag IDs (`0 = <pad>`)."""
        rows = [self.encode_caption(c, max_tags=max_tags) for c in captions]
        max_len = max((len(r) for r in rows), default=0)
        max_len = max(1, max_len)
        if pad_to_multiple_of > 1:
            max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
            max_len = min(max_len, max(max_tags, pad_to_multiple_of))
        out = torch.zeros((len(captions), max_len), dtype=torch.long)
        for i, r in enumerate(rows):
            if r:
                out[i, : len(r)] = torch.tensor(r, dtype=torch.long)
        return out
