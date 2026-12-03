"""
CroCo-LFQ: Cross-View Completion (naver/croco v2, RoPE2D) adapted with a
32-token x 12-bit (2^12 = 4,096 codes/token) Lookup-Free Quantization (LFQ)
bottleneck for real anime images, plus the Stage-3 DiT conditioner.

Architecture (Stage 1):
  1. Shared CroCo v2 ViT Encoder (exact naver/croco parameter names -> loads
     pretrained `CroCo_V2_ViTBase_BaseDecoder.pth` / `CroCo_V2_ViTLarge_BaseDecoder.pth`
     directly!):
       - Encodes heavily masked target `img1` (90% random patch masking).
       - Encodes unmasked reference `img2` (full/large view).
  2. 32-Token Causal Bottleneck Resampler + Exact MagViT-v2 LFQ (`2^12 = 4,096`):
       - 32 learnable queries cross-attend to `img2`'s encoder patches (augmented with
         2D sin-cos spatial cues) with CAUSAL self-attention across the 32 queries so
         tokens are naturally ordered coarse-to-fine for Stage-2 Qwen3 generation.
       - Projects each token to 12 dims -> Lookup-Free Quantization (`{-1, +1}^12`)
         via Straight-Through Estimator (STE), yielding integer indices in `[0..4095]`.
       - Exact 4,096-way MagViT-v2 entropy penalty (`per_sample_entropy - gamma * batch_entropy`)
         + commitment MSE loss, always computed in FP32 for numerical stability.
  3. CroCo v2 Cross-Attention Masked Decoder (exact naver/croco parameter names):
       - Self-attention over `img1` visible + `[MASK]` patches keeps RoPE2D.
       - Cross-attention attends ONLY to the 32 quantized LFQ tokens from `img2`
         (with `kpos=None` since the 32 LFQ tokens are abstract 1D semantic tokens).
       - Reconstructs masked patches of `img1` via CroCo's `MaskedMSE` criterion
         (`norm_pix_loss=False` by default so anime palette/lighting are preserved;
         `norm_pix_loss=True` toggleable to match original CroCo paper verbatim).

Stage 3 Conditioner (`CroCoLFQConditioner`):
  - Maps 32 discrete `2^12` codes (`[B, 32]` in `0..4095`) into `XUDiT`'s `ctx_dim`
    using a hybrid 12-bit binary MLP + residual 4,096-codebook embedding + bidirectional
    Transformer formatter, zero-initialized on top of Qwen3's neutral `<pad>` vector
    for zero-disruption fine-tuning from pretrained `XUDiT` checkpoints.
"""

from __future__ import annotations

import json
import math
import urllib.request
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

CROCO_V2_PRESETS: dict[str, dict] = {
    "vit_base": {
        "enc_embed_dim": 768,
        "enc_depth": 12,
        "enc_num_heads": 12,
        "dec_embed_dim": 768,
        "dec_depth": 12,
        "dec_num_heads": 12,
        "pos_embed": "RoPE100",
        "url": "https://download.europe.naverlabs.com/ComputerVision/CroCo/CroCo_V2_ViTBase_BaseDecoder.pth",
        "filename": "CroCo_V2_ViTBase_BaseDecoder.pth",
    },
    "vit_base_small_dec": {
        "enc_embed_dim": 768,
        "enc_depth": 12,
        "enc_num_heads": 12,
        "dec_embed_dim": 512,
        "dec_depth": 8,
        "dec_num_heads": 16,
        "pos_embed": "RoPE100",
        "url": "https://download.europe.naverlabs.com/ComputerVision/CroCo/CroCo_V2_ViTBase_SmallDecoder.pth",
        "filename": "CroCo_V2_ViTBase_SmallDecoder.pth",
    },
    "vit_large": {
        "enc_embed_dim": 1024,
        "enc_depth": 24,
        "enc_num_heads": 16,
        "dec_embed_dim": 768,
        "dec_depth": 12,
        "dec_num_heads": 12,
        "pos_embed": "RoPE100",
        "url": "https://download.europe.naverlabs.com/ComputerVision/CroCo/CroCo_V2_ViTLarge_BaseDecoder.pth",
        "filename": "CroCo_V2_ViTLarge_BaseDecoder.pth",
    },
    "scratch": {
        "enc_embed_dim": 768,
        "enc_depth": 12,
        "enc_num_heads": 12,
        "dec_embed_dim": 768,
        "dec_depth": 12,
        "dec_num_heads": 12,
        "pos_embed": "RoPE100",
        "url": "",
        "filename": "",
    },
}


# ---------------------------------------------------------------------------
# 1. Exact CroCo v2 Positional Embeddings (2D Sin-Cos & Pure-PyTorch RoPE2D)
# ---------------------------------------------------------------------------
def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000.0 ** omega)
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1).astype(np.float32)


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: tuple[int, int]) -> np.ndarray:
    grid_h = np.arange(grid_size[0], dtype=np.float32)
    grid_w = np.arange(grid_size[1], dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # w first, matching MAE / CroCo
    grid = np.stack(grid, axis=0).reshape(2, 1, grid_size[0], grid_size[1])
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)  # [H*W, D]


class RoPE2D(nn.Module):
    """Pure-PyTorch vectorized 2D Rotary Positional Embedding matching naver/croco (100% torch.compile fullgraph safe)."""

    def __init__(
        self,
        freq: float = 100.0,
        f0: float = 1.0,
        max_grid: int = 64,
        head_dims: tuple[int, ...] = (64,),
    ):
        super().__init__()
        self.base = float(freq)
        self.f0 = float(f0)
        self.max_grid = int(max_grid)
        self._precomputed_ds: set[int] = set()
        for hd in set(int(h) for h in head_dims):
            assert hd % 2 == 0
            d = hd // 2
            cos, sin = self._build_cos_sin(d, self.max_grid, torch.device("cpu"))
            self.register_buffer(f"_cos_{d}", cos, persistent=False)
            self.register_buffer(f"_sin_{d}", sin, persistent=False)
            self._precomputed_ds.add(d)

    def _build_cos_sin(self, d: int, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.f0 / (self.base ** (torch.arange(0, d, 2, device=device, dtype=torch.float32) / float(d)))
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        freqs = torch.cat((freqs, freqs), dim=-1)
        return freqs.cos(), freqs.sin()

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def _apply_rope1d(
        self, tokens: torch.Tensor, pos1d: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        c = F.embedding(pos1d, cos).unsqueeze(1)  # [B, 1, N, D]
        s = F.embedding(pos1d, sin).unsqueeze(1)
        return (tokens * c) + (self._rotate_half(tokens) * s)

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: `[B, H, N, head_dim]`
            positions: `[B, N, 2]` integer `(y, x)` patch coordinates (`< max_grid`).
        """
        assert tokens.size(-1) % 2 == 0
        d = tokens.size(-1) // 2
        if d in self._precomputed_ds:
            cos = getattr(self, f"_cos_{d}").to(device=tokens.device, dtype=tokens.dtype)
            sin = getattr(self, f"_sin_{d}").to(device=tokens.device, dtype=tokens.dtype)
        else:
            cos, sin = self._build_cos_sin(d, self.max_grid, tokens.device)
            cos, sin = cos.to(dtype=tokens.dtype), sin.to(dtype=tokens.dtype)
        y, x = tokens.chunk(2, dim=-1)
        y = self._apply_rope1d(y, positions[:, :, 0], cos, sin)
        x = self._apply_rope1d(x, positions[:, :, 1], cos, sin)
        return torch.cat((y, x), dim=-1)


# ---------------------------------------------------------------------------
# 2. Exact CroCo v2 Encoder / Decoder Blocks (1:1 Weight Names + Fast SDPA)
# ---------------------------------------------------------------------------
def _to_2tuple(x):
    if isinstance(x, (tuple, list)):
        return tuple(x)
    return (x, x)


class _DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        if keep > 0.0:
            mask.div_(keep)
        return x * mask


class CroCoMlp(nn.Module):
    """Exact naver/croco `Mlp` parameter names (`fc1`, `fc2`)."""

    def __init__(self, in_features: int, hidden_features: int | None = None, out_features: int | None = None, drop: float = 0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features, bias=True)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class CroCoAttention(nn.Module):
    """Exact naver/croco `Attention` parameter names (`qkv`, `proj`) with Flash/SDPA."""

    def __init__(
        self,
        dim: int,
        rope: RoPE2D | None = None,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop_p = float(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rope = rope

    def forward(self, x: torch.Tensor, xpos: torch.Tensor | None) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.rope is not None and xpos is not None:
            q = self.rope(q, xpos)
            k = self.rope(k, xpos)
        drop_p = self.attn_drop_p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out))


class CroCoBlock(nn.Module):
    """Exact naver/croco Encoder `Block`."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        rope: RoPE2D | None = None,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = CroCoAttention(dim, rope=rope, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = _DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = CroCoMlp(dim, int(dim * mlp_ratio), drop=drop)

    def forward(self, x: torch.Tensor, xpos: torch.Tensor | None) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), xpos))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class CroCoCrossAttention(nn.Module):
    """Exact naver/croco `CrossAttention` parameter names (`projq`, `projk`, `projv`, `proj`)."""

    def __init__(
        self,
        dim: int,
        rope: RoPE2D | None = None,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim
        self.projq = nn.Linear(dim, dim, bias=qkv_bias)
        self.projk = nn.Linear(dim, dim, bias=qkv_bias)
        self.projv = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop_p = float(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rope = rope

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        qpos: torch.Tensor | None,
        kpos: torch.Tensor | None,
    ) -> torch.Tensor:
        b, nq, c = query.shape
        nk = key.shape[1]
        q = self.projq(query).reshape(b, nq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.projk(key).reshape(b, nk, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.projv(value).reshape(b, nk, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        # Only apply 2D RoPE in cross-attention when BOTH qpos and kpos are 2D patch grids.
        # For 1D abstract LFQ tokens (`kpos is None`), attend purely by content + learned slot pos!
        if self.rope is not None and qpos is not None and kpos is not None:
            q = self.rope(q, qpos)
            k = self.rope(k, kpos)
        drop_p = self.attn_drop_p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)
        out = out.transpose(1, 2).reshape(b, nq, c)
        return self.proj_drop(self.proj(out))


class CroCoDecoderBlock(nn.Module):
    """Exact naver/croco `DecoderBlock` (`norm1`, `attn`, `norm2`, `norm_y`, `cross_attn`, `norm3`, `mlp`)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        norm_mem: bool = True,
        rope: RoPE2D | None = None,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = CroCoAttention(dim, rope=rope, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.cross_attn = CroCoCrossAttention(dim, rope=rope, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = _DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.norm3 = norm_layer(dim)
        self.mlp = CroCoMlp(dim, int(dim * mlp_ratio), drop=drop)
        self.norm_y = norm_layer(dim) if norm_mem else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        xpos: torch.Tensor | None,
        ypos: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = x + self.drop_path(self.attn(self.norm1(x), xpos))
        y_ = self.norm_y(y)
        x = x + self.drop_path(self.cross_attn(self.norm2(x), y_, y_, xpos, ypos))
        x = x + self.drop_path(self.mlp(self.norm3(x)))
        return x, y


class CroCoPatchEmbed(nn.Module):
    """Exact naver/croco `PatchEmbed` (`proj`, `norm`) with static-cached + dynamic 2D grid coordinates."""

    def __init__(self, img_size: int = 224, patch_size: int = 16, in_chans: int = 3, embed_dim: int = 768):
        super().__init__()
        self.img_size = _to_2tuple(img_size)
        self.patch_size = _to_2tuple(patch_size)
        self.grid_size = (self.img_size[0] // self.patch_size[0], self.img_size[1] // self.patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.norm = nn.Identity()
        ys = torch.arange(self.grid_size[0], dtype=torch.long)
        xs = torch.arange(self.grid_size[1], dtype=torch.long)
        self.register_buffer("_default_pos", torch.cartesian_prod(ys, xs).view(1, self.num_patches, 2), persistent=False)

    def _get_pos(self, b: int, gh: int, gw: int, device: torch.device) -> torch.Tensor:
        if gh == self.grid_size[0] and gw == self.grid_size[1]:
            return self._default_pos.to(device=device).expand(b, -1, 2)
        ys = torch.arange(gh, device=device, dtype=torch.long)
        xs = torch.arange(gw, device=device, dtype=torch.long)
        return torch.cartesian_prod(ys, xs).view(1, gh * gw, 2).expand(b, -1, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        feat = self.proj(x)
        gh, gw = feat.shape[2], feat.shape[3]
        pos = self._get_pos(b, gh, gw, x.device)
        feat = self.norm(feat.flatten(2).transpose(1, 2))
        return feat, pos

    def init_weights(self):
        w = self.proj.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)


class RandomMask(nn.Module):
    """Exact naver/croco random patch masker (`mask_ratio=0.90`)."""

    def __init__(self, mask_ratio: float = 0.90):
        super().__init__()
        self.mask_ratio = float(mask_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        num_mask = int(round(self.mask_ratio * n))
        num_mask = max(0, min(n - 1, num_mask))
        noise = torch.rand(b, n, device=x.device)
        argsort = torch.argsort(noise, dim=1)
        return argsort < num_mask


class MaskedMSE(nn.Module):
    """Exact naver/croco MaskedMSE criterion."""

    def __init__(self, norm_pix_loss: bool = False, masked: bool = True):
        super().__init__()
        self.norm_pix_loss = bool(norm_pix_loss)
        self.masked = bool(masked)

    def forward(self, pred: torch.Tensor, mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_f = pred.float()
        tgt_f = target.float()
        if self.norm_pix_loss:
            mean = tgt_f.mean(dim=-1, keepdim=True)
            var = tgt_f.var(dim=-1, keepdim=True)
            tgt_f = (tgt_f - mean) / (var + 1e-6).sqrt()
        loss = (pred_f - tgt_f).pow(2).mean(dim=-1)  # [B, N]
        if self.masked:
            m = mask.float()
            return (loss * m).sum() / m.sum().clamp_min(1.0)
        return loss.mean()


# ---------------------------------------------------------------------------
# 3. 32-Token Causal Bottleneck Resampler & Exact 2^12 Lookup-Free Quantizer
# ---------------------------------------------------------------------------
class _BottleneckBlock(nn.Module):
    """Cross-attention to reference image patches + (causal) self-attention among 32 tokens + MLP."""

    def __init__(self, dim: int, kv_dim: int, num_heads: int = 12, mlp_ratio: float = 4.0, causal: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim
        self.causal = bool(causal)

        self.x_norm_q = nn.LayerNorm(dim, eps=1e-6)
        self.x_norm_kv = nn.LayerNorm(kv_dim, eps=1e-6)
        self.x_q = nn.Linear(dim, dim, bias=False)
        self.x_kv = nn.Linear(kv_dim, dim * 2, bias=False)
        self.x_out = nn.Linear(dim, dim)

        self.s_norm = nn.LayerNorm(dim, eps=1e-6)
        self.s_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.s_out = nn.Linear(dim, dim)

        hid = int(dim * mlp_ratio)
        self.m_norm = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = CroCoMlp(dim, hid)

    def forward(self, q_toks: torch.Tensor, kv_feats: torch.Tensor) -> torch.Tensor:
        b, nq, d = q_toks.shape
        nk = kv_feats.shape[1]
        h, hd = self.num_heads, self.head_dim

        q = self.x_q(self.x_norm_q(q_toks)).view(b, nq, h, hd).transpose(1, 2)
        k, v = self.x_kv(self.x_norm_kv(kv_feats)).chunk(2, dim=-1)
        k = k.view(b, nk, h, hd).transpose(1, 2)
        v = v.view(b, nk, h, hd).transpose(1, 2)
        x_attn = F.scaled_dot_product_attention(q, k, v)
        q_toks = q_toks + self.x_out(x_attn.transpose(1, 2).reshape(b, nq, d))

        sq, sk, sv = self.s_qkv(self.s_norm(q_toks)).chunk(3, dim=-1)
        sq = sq.view(b, nq, h, hd).transpose(1, 2)
        sk = sk.view(b, nq, h, hd).transpose(1, 2)
        sv = sv.view(b, nq, h, hd).transpose(1, 2)
        s_attn = F.scaled_dot_product_attention(sq, sk, sv, is_causal=self.causal)
        q_toks = q_toks + self.s_out(s_attn.transpose(1, 2).reshape(b, nq, d))

        q_toks = q_toks + self.mlp(self.m_norm(q_toks))
        return q_toks


class _BidirectionalTokenBlock(nn.Module):
    """Lightweight bidirectional Transformer block over the 32 discrete tokens."""

    def __init__(self, dim: int, num_heads: int = 12, mlp_ratio: float = 2.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = CroCoMlp(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h, hd = self.num_heads, self.head_dim
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = q.view(b, n, h, hd).transpose(1, 2)
        k = k.view(b, n, h, hd).transpose(1, 2)
        v = v.view(b, n, h, hd).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.out(a.transpose(1, 2).reshape(b, n, d))
        x = x + self.mlp(self.norm2(x))
        return x


class LFQQuantizer(nn.Module):
    """
    Exact MagViT-v2 Lookup-Free Quantization (LFQ) for `num_bits = 12` (`2^12 = 4,096` codes).

    - Projects `[B, N, in_dim]` -> `[B, N, 12]` continuous latents `z`.
    - Quantizes each bit independently to `{-s, +s}` (`s = 1.0` for standard LFQ,
      or `1/sqrt(12)` when `spherical=True` for BSQ) using Straight-Through Estimator (STE).
    - Computes EXACT 4,096-way MagViT-v2 entropy loss in FP32:
        `L_ent = E[H(p(c|z))] + diversity_gamma * (ln(4096) - H(E[p(c|z)]))`
      (shifted by constant `ln(4096)` so minimum is `0.0` with identical gradients!)
      plus commitment MSE `F.mse_loss(z, q.detach())`.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_bits: int = 12,
        entropy_loss_weight: float = 0.01,
        commitment_loss_weight: float = 0.05,
        diversity_gamma: float = 1.0,
        inv_temperature: float = 1.0,
        spherical: bool = False,
        soft_clamp: float = 0.0,
    ):
        super().__init__()
        assert 1 <= num_bits <= 16, f"LFQ exact 2^K codebook supports 1..16 bits, got {num_bits}"
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.num_bits = int(num_bits)
        self.codebook_size = 1 << self.num_bits
        self.entropy_loss_weight = float(entropy_loss_weight)
        self.commitment_loss_weight = float(commitment_loss_weight)
        self.diversity_gamma = float(diversity_gamma)
        self.spherical = bool(spherical)
        self.codebook_scale = (self.num_bits ** -0.5) if self.spherical else 1.0
        # For spherical BSQ, vectors lie on unit sphere so default inv_temperature ~ 10.0 works best.
        self.inv_temperature = float(inv_temperature)
        self.soft_clamp = float(soft_clamp)

        self.project_in = nn.Sequential(
            nn.LayerNorm(in_dim, eps=1e-6),
            nn.Linear(in_dim, self.num_bits, bias=True),
        )
        self.project_out = nn.Sequential(
            nn.Linear(self.num_bits, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
        )

        # Precompute binary weights [1, 2, 4, ..., 2^(K-1)] and exact 2^K hypercube corners
        powers = (1 << torch.arange(self.num_bits, dtype=torch.int64))
        all_idx = torch.arange(self.codebook_size, dtype=torch.int64)
        all_bits = ((all_idx.unsqueeze(-1) >> torch.arange(self.num_bits, dtype=torch.int64)) & 1).float()
        codebook = (all_bits * 2.0 - 1.0) * self.codebook_scale  # [4096, 12]
        self.register_buffer("powers", powers, persistent=False)
        self.register_buffer("codebook", codebook, persistent=False)

    def indices_to_bits(self, indices: torch.Tensor) -> torch.Tensor:
        """Deterministically unpack integer codes `[..., N]` in `0..2^K-1` -> `[..., N, K]` in `{-s, +s}`."""
        shifts = torch.arange(self.num_bits, device=indices.device, dtype=torch.int64)
        bits01 = ((indices.to(torch.int64).unsqueeze(-1) >> shifts) & 1).float()
        return (bits01 * 2.0 - 1.0) * self.codebook_scale

    def bits_to_indices(self, q_bits: torch.Tensor) -> torch.Tensor:
        """Pack `{-s, +s}` or `{0, 1}` bits `[..., K]` -> integer indices `[...]` in `0..2^K-1`."""
        return ((q_bits > 0).to(torch.int64) * self.powers.to(q_bits.device)).sum(dim=-1)

    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        """Map integer codes `[B, N]` directly to `out_dim` embeddings `[B, N, out_dim]`."""
        q_bits = self.indices_to_bits(indices).to(dtype=self.project_out[0].weight.dtype)
        return self.project_out(q_bits)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        in_dtype = x.dtype
        z = self.project_in(x).float()  # Always quantize in FP32!
        if self.soft_clamp > 0.0:
            z = self.soft_clamp * torch.tanh(z / self.soft_clamp)
        if self.spherical:
            z = F.normalize(z, dim=-1, eps=1e-6)

        q_hard = torch.where(z > 0.0, self.codebook_scale, -self.codebook_scale)
        q_ste = z + (q_hard - z).detach()
        bits01 = (q_hard > 0.0).to(torch.int64)
        indices = (bits01 * self.powers.to(z.device)).sum(dim=-1)  # [B, N]

        # Exact 4,096-way MagViT-v2 entropy loss + commitment loss in FP32
        z_flat = z.reshape(-1, self.num_bits)
        cb = self.codebook.to(device=z.device, dtype=torch.float32)
        # -||z - c||^2 = 2 * z·c + const (||c||^2 is constant across all 2^K corners!)
        logits = (2.0 * self.inv_temperature) * (z_flat @ cb.t())  # [B*N, 4096]
        log_prob = F.log_softmax(logits, dim=-1)
        prob = log_prob.exp()

        per_sample_entropy = -(prob * log_prob).sum(dim=-1).mean()
        avg_prob = prob.mean(dim=0)
        codebook_entropy = -(avg_prob * avg_prob.clamp_min(1e-8).log()).sum()
        max_ent = math.log(float(self.codebook_size))
        # Shifted by constant `diversity_gamma * ln(4096)` -> min = 0.0, exact same gradient!
        entropy_loss = per_sample_entropy + self.diversity_gamma * (max_ent - codebook_entropy)
        commit_loss = F.mse_loss(z, q_hard.detach())
        aux_loss = (
            self.entropy_loss_weight * entropy_loss
            + self.commitment_loss_weight * commit_loss
        )

        q_out = self.project_out(q_ste.to(in_dtype))
        with torch.no_grad():
            bits_f = bits01.float()
            bit_mean = bits_f.mean()
            bit_std = bits_f.std(dim=0, unbiased=False).mean() if bits_f.size(0) > 1 else torch.zeros((), device=z.device)
            perplexity = codebook_entropy.exp()

        return {
            "quantized_out": q_out,
            "q_bits": q_ste,
            "indices": indices,
            "aux_loss": aux_loss,
            "entropy_loss": entropy_loss.detach(),
            "commit_loss": commit_loss.detach(),
            "per_sample_entropy": per_sample_entropy.detach(),
            "codebook_entropy": codebook_entropy.detach(),
            "perplexity": perplexity.detach(),
            "bit_mean": bit_mean.detach(),
            "bit_std": bit_std.detach(),
        }


# ---------------------------------------------------------------------------
# 4. CroCo-LFQ Full Model (Stage 1)
# ---------------------------------------------------------------------------
class CroCoLFQ(nn.Module):
    """
    CroCo v2 adapted with a 32-token x 12-bit (`2^12 = 4,096`) LFQ bottleneck.

    All ViT encoder and cross-attention decoder weights keep exact `naver/croco`
    state_dict names so official pretrained checkpoints (`CroCo_V2_ViTBase_BaseDecoder.pth`,
    `CroCo_V2_ViTLarge_BaseDecoder.pth`) load directly with zero key remapping.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        mask_ratio: float = 0.95,
        enc_embed_dim: int = 768,
        enc_depth: int = 12,
        enc_num_heads: int = 12,
        dec_embed_dim: int = 768,
        dec_depth: int = 12,
        dec_num_heads: int = 12,
        mlp_ratio: float = 4.0,
        norm_im2_in_dec: bool = True,
        pos_embed: str = "RoPE100",
        num_tokens: int = 32,
        num_bits: int = 12,
        bottleneck_layers: int = 4,
        bottleneck_causal: bool = True,
        post_q_layers: int = 2,
        entropy_loss_weight: float = 0.01,
        commitment_loss_weight: float = 0.05,
        diversity_gamma: float = 1.0,
        inv_temperature: float = 1.0,
        spherical: bool = False,
        soft_clamp: float = 0.0,
        grad_ckpt: bool = False,
    ):
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.img_size = int(img_size)
        self.patch_size = int(patch_size)
        self.mask_ratio = float(mask_ratio)
        self.enc_embed_dim = int(enc_embed_dim)
        self.enc_depth = int(enc_depth)
        self.enc_num_heads = int(enc_num_heads)
        self.dec_embed_dim = int(dec_embed_dim)
        self.dec_depth = int(dec_depth)
        self.dec_num_heads = int(dec_num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.norm_im2_in_dec = bool(norm_im2_in_dec)
        self.pos_embed = str(pos_embed)
        self.num_tokens = int(num_tokens)
        self.num_bits = int(num_bits)
        self.codebook_size = 1 << self.num_bits
        self.bottleneck_layers = int(bottleneck_layers)
        self.bottleneck_causal = bool(bottleneck_causal)
        self.post_q_layers = int(post_q_layers)
        self.grad_ckpt = bool(grad_ckpt)

        # 1. CroCo PatchEmbed & Masking
        self.patch_embed = CroCoPatchEmbed(img_size, patch_size, 3, enc_embed_dim)
        self.mask_generator = RandomMask(mask_ratio)

        if pos_embed == "cosine":
            enc_pe = get_2d_sincos_pos_embed(enc_embed_dim, self.patch_embed.grid_size)
            dec_pe = get_2d_sincos_pos_embed(dec_embed_dim, self.patch_embed.grid_size)
            self.register_buffer("enc_pos_embed", torch.from_numpy(enc_pe).float())
            self.register_buffer("dec_pos_embed", torch.from_numpy(dec_pe).float())
            self.rope = None
        elif pos_embed.startswith("RoPE"):
            self.enc_pos_embed = None
            self.dec_pos_embed = None
            freq = float(pos_embed[len("RoPE") :])
            enc_hd = enc_embed_dim // enc_num_heads
            dec_hd = dec_embed_dim // dec_num_heads
            self.rope = RoPE2D(freq=freq, head_dims=(enc_hd, dec_hd))
        else:
            raise ValueError(f"Unsupported pos_embed={pos_embed!r}")

        # 2. CroCo Shared ViT Encoder
        self.enc_blocks = nn.ModuleList([
            CroCoBlock(enc_embed_dim, enc_num_heads, mlp_ratio=mlp_ratio, qkv_bias=True, norm_layer=norm_layer, rope=self.rope)
            for _ in range(enc_depth)
        ])
        self.enc_norm = norm_layer(enc_embed_dim)

        # 3. 32-Token Causal Bottleneck Resampler + Exact 2^12 LFQ
        res_pe = get_2d_sincos_pos_embed(enc_embed_dim, self.patch_embed.grid_size)
        self.register_buffer("bottleneck_kv_pos_embed", torch.from_numpy(res_pe).float(), persistent=False)
        self.bottleneck_queries = nn.Parameter(torch.randn(1, num_tokens, enc_embed_dim) * 0.02)
        self.bottleneck_blocks = nn.ModuleList([
            _BottleneckBlock(
                dim=enc_embed_dim,
                kv_dim=enc_embed_dim,
                num_heads=enc_num_heads,
                mlp_ratio=mlp_ratio,
                causal=bottleneck_causal,
            )
            for _ in range(bottleneck_layers)
        ])
        self.lfq = LFQQuantizer(
            in_dim=enc_embed_dim,
            out_dim=dec_embed_dim,
            num_bits=num_bits,
            entropy_loss_weight=entropy_loss_weight,
            commitment_loss_weight=commitment_loss_weight,
            diversity_gamma=diversity_gamma,
            inv_temperature=inv_temperature,
            spherical=spherical,
            soft_clamp=soft_clamp,
        )
        self.tok_pos_emb = nn.Parameter(torch.randn(1, num_tokens, dec_embed_dim) * 0.02)
        self.post_q_blocks = nn.ModuleList([
            _BidirectionalTokenBlock(dec_embed_dim, num_heads=dec_num_heads, mlp_ratio=2.0)
            for _ in range(post_q_layers)
        ])

        # 4. CroCo Cross-Attention Masked Decoder (exact naver/croco names)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_embed_dim))
        self.decoder_embed = nn.Linear(enc_embed_dim, dec_embed_dim, bias=True)
        # Non-zero 2D absolute pos residual for decoder target patches so even 100%-masked
        # tokens have unique (y, x) coordinates at layer 0 to query the 32 1D LFQ tokens!
        dec_abs_pe = get_2d_sincos_pos_embed(dec_embed_dim, self.patch_embed.grid_size)
        self.register_buffer("dec_abs_sincos", torch.from_numpy(dec_abs_pe).float(), persistent=False)
        self.dec_abs_pos_scale = nn.Parameter(torch.full((1, 1, dec_embed_dim), 0.15))

        self.dec_blocks = nn.ModuleList([
            CroCoDecoderBlock(
                dec_embed_dim,
                dec_num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=True,
                norm_layer=norm_layer,
                norm_mem=norm_im2_in_dec,
                rope=self.rope,
            )
            for _ in range(dec_depth)
        ])
        self.dec_norm = norm_layer(dec_embed_dim)
        self.prediction_head = nn.Linear(dec_embed_dim, (patch_size ** 2) * 3, bias=True)

        # Non-persistent ImageNet normalization buffers for GPU uint8 -> normalized float helper
        self.register_buffer("_img_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_img_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

        self.initialize_weights()

    def get_config(self) -> dict:
        return {
            "img_size": self.img_size,
            "patch_size": self.patch_size,
            "mask_ratio": self.mask_ratio,
            "enc_embed_dim": self.enc_embed_dim,
            "enc_depth": self.enc_depth,
            "enc_num_heads": self.enc_num_heads,
            "dec_embed_dim": self.dec_embed_dim,
            "dec_depth": self.dec_depth,
            "dec_num_heads": self.dec_num_heads,
            "mlp_ratio": self.mlp_ratio,
            "norm_im2_in_dec": self.norm_im2_in_dec,
            "pos_embed": self.pos_embed,
            "num_tokens": self.num_tokens,
            "num_bits": self.num_bits,
            "bottleneck_layers": self.bottleneck_layers,
            "bottleneck_causal": self.bottleneck_causal,
            "post_q_layers": self.post_q_layers,
            "entropy_loss_weight": self.lfq.entropy_loss_weight,
            "commitment_loss_weight": self.lfq.commitment_loss_weight,
            "diversity_gamma": self.lfq.diversity_gamma,
            "inv_temperature": self.lfq.inv_temperature,
            "spherical": self.lfq.spherical,
            "soft_clamp": self.lfq.soft_clamp,
        }

    def initialize_weights(self):
        self.patch_embed.init_weights()
        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.normal_(self.bottleneck_queries, std=0.02)
        nn.init.normal_(self.tok_pos_emb, std=0.02)
        self.apply(self._init_module)
        nn.init.constant_(self.dec_abs_pos_scale, 0.15)

    @staticmethod
    def _init_module(m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def load_pretrained_croco(self, ckpt_path: str | Path) -> tuple[list[str], list[str]]:
        """
        Load official `naver/croco` pretrained weights (`CroCo_V2_ViTBase_BaseDecoder.pth`, etc.).
        Verifies all CroCo encoder/decoder backbone keys load cleanly while leaving the
        newly added 32-token bottleneck + LFQ layers freshly initialized.
        """
        ckpt_path = Path(ckpt_path)
        if ckpt_path.suffix == ".safetensors":
            from safetensors.torch import load_file
            raw_sd = load_file(str(ckpt_path), device="cpu")
        else:
            ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            raw_sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

        clean_sd = {}
        for k, v in raw_sd.items():
            nk = k.replace("._orig_mod.", ".")
            if nk.startswith("module."):
                nk = nk[len("module.") :]
            clean_sd[nk] = v

        # Handle pos_embed mismatch gracefully if loading a cosine checkpoint into RoPE or vice versa
        if self.enc_pos_embed is None:
            clean_sd.pop("enc_pos_embed", None)
            clean_sd.pop("dec_pos_embed", None)

        missing, unexpected = self.load_state_dict(clean_sd, strict=False)
        new_prefixes = ("bottleneck_", "lfq.", "tok_pos_emb", "post_q_blocks.", "dec_abs_pos_scale")
        bad_missing = [k for k in missing if not k.startswith(new_prefixes)]
        if bad_missing:
            raise RuntimeError(f"CroCo pretrained load missing core backbone keys: {bad_missing[:10]}")
        return missing, unexpected

    def preprocess_u8(self, u8_imgs: torch.Tensor) -> torch.Tensor:
        """Convert `[B, 3, H, W]` uint8 (`0..255`) or float (`0..1`) -> ImageNet-normalized `[B, 3, S, S]`."""
        x = u8_imgs.float()
        if u8_imgs.dtype == torch.uint8:
            x = x.mul_(1.0 / 255.0)
        if x.shape[-2] != self.img_size or x.shape[-1] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False, antialias=True)
        mean = self._img_mean.to(device=x.device, dtype=x.dtype)
        std = self._img_std.to(device=x.device, dtype=x.dtype)
        return (x - mean) / std

    def denormalize_rgb(self, imgs: torch.Tensor) -> torch.Tensor:
        """Inverse of ImageNet normalization -> `[0, 1]` float RGB `[B, 3, H, W]`."""
        mean = self._img_mean.to(device=imgs.device, dtype=imgs.dtype)
        std = self._img_std.to(device=imgs.device, dtype=imgs.dtype)
        return (imgs * std + mean).clamp(0.0, 1.0)

    def _encode_image(
        self, image: torch.Tensor, do_mask: bool = False, fixed_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        x, pos = self.patch_embed(image)
        if self.enc_pos_embed is not None:
            x = x + self.enc_pos_embed.unsqueeze(0).to(dtype=x.dtype)
        b, n, c = x.shape
        if do_mask:
            if fixed_mask is not None:
                masks = fixed_mask
                n_vis = int((~fixed_mask[0]).sum().item())
                ids_keep = masks.to(torch.int32).argsort(dim=1)[:, :n_vis]
            else:
                # 100% static-shape gather (zero boolean nonzero / zero torch.compile graph breaks!)
                n_mask = max(0, min(n - 1, int(round(self.mask_ratio * n))))
                n_vis = n - n_mask
                noise = torch.rand(b, n, device=x.device)
                ids_keep = torch.argsort(noise, dim=1)[:, :n_vis]
                masks = torch.ones((b, n), dtype=torch.bool, device=x.device).scatter(1, ids_keep, False)
            x = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, c))
            posvis = torch.gather(pos, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, 2))
        else:
            masks = torch.zeros((b, n), dtype=torch.bool, device=x.device)
            ids_keep = None
            posvis = pos

        for blk in self.enc_blocks:
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                x = grad_checkpoint(blk, x, posvis, use_reentrant=False)
            else:
                x = blk(x, posvis)
        x = self.enc_norm(x)
        return x, pos, masks, ids_keep

    def _quantize_ref_features(self, feat2: torch.Tensor) -> dict[str, torch.Tensor]:
        b = feat2.shape[0]
        kv = feat2
        if kv.shape[1] == self.bottleneck_kv_pos_embed.shape[0]:
            kv = kv + self.bottleneck_kv_pos_embed.unsqueeze(0).to(device=kv.device, dtype=kv.dtype)
        q = self.bottleneck_queries.expand(b, -1, -1).to(dtype=kv.dtype)
        for blk in self.bottleneck_blocks:
            q = blk(q, kv)
        lfq_out = self.lfq(q)
        mem2 = lfq_out["quantized_out"] + self.tok_pos_emb.to(dtype=lfq_out["quantized_out"].dtype)
        for blk in self.post_q_blocks:
            mem2 = blk(mem2)
        lfq_out["mem2"] = mem2
        return lfq_out

    def _decode_from_mem(
        self,
        feat1: torch.Tensor | None,
        pos1: torch.Tensor,
        masks1: torch.Tensor,
        mem2: torch.Tensor,
        ids_keep: torch.Tensor | None = None,
        full_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = mem2.shape[0]
        n_total = masks1.size(1)
        c = self.dec_embed_dim
        if feat1 is None:
            # Pure 100%-masked decode: zero visible patches, reconstruct strictly from the 32 LFQ tokens!
            f1 = self.mask_token.to(dtype=mem2.dtype).expand(b, n_total, c)
        else:
            visf1 = self.decoder_embed(feat1)
            n_vis = visf1.shape[1]
            if ids_keep is None:
                ids_keep = masks1.to(torch.int32).argsort(dim=1)[:, :n_vis]
            base_mask = self.mask_token.to(dtype=visf1.dtype)
            if full_mask is not None:
                # Zero-leakage per-sample 100% mask in ONE static compiled graph!
                keep_vis = (~full_mask).to(dtype=visf1.dtype).view(b, 1, 1)
                src_vis = visf1 * keep_vis + base_mask * (1.0 - keep_vis)
            else:
                src_vis = visf1
            f1 = base_mask.expand(b, n_total, c)
            f1 = torch.scatter(f1, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, c), src=src_vis)
        if self.dec_pos_embed is not None:
            f1 = f1 + self.dec_pos_embed.unsqueeze(0).to(dtype=f1.dtype)
        if n_total == self.dec_abs_sincos.shape[0]:
            f1 = f1 + self.dec_abs_pos_scale.to(dtype=f1.dtype) * self.dec_abs_sincos.unsqueeze(0).to(dtype=f1.dtype)

        out = f1
        mem = mem2.to(dtype=f1.dtype)
        for blk in self.dec_blocks:
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                out, mem = grad_checkpoint(blk, out, mem, pos1, None, use_reentrant=False)
            else:
                out, mem = blk(out, mem, pos1, None)
        out = self.dec_norm(out)
        return self.prediction_head(out)

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        p = self.patch_size
        b, c, h, w = imgs.shape
        assert h % p == 0 and w % p == 0
        gh, gw = h // p, w // p
        x = imgs.reshape(b, c, gh, p, gw, p)
        x = torch.einsum("nchpwq->nhwpqc", x)
        return x.reshape(b, gh * gw, p * p * c)

    def unpatchify(self, x: torch.Tensor, channels: int = 3) -> torch.Tensor:
        p = self.patch_size
        gh = gw = int(round(x.shape[1] ** 0.5))
        assert gh * gw == x.shape[1]
        x = x.reshape(x.shape[0], gh, gw, p, p, channels)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], channels, gh * p, gw * p)

    @torch.no_grad()
    def encode_indices(self, imgs: torch.Tensor, is_normalized: bool = False) -> torch.Tensor:
        """
        Stage 2 & Stage 3 inference helper:
        Encodes single images `[B, 3, H, W]` (uint8 0..255, float 0..1, or ImageNet-normalized)
        into exact `[B, 32]` integer LFQ token IDs in `[0..4095]`.
        """
        x = imgs if is_normalized else self.preprocess_u8(imgs)
        target_dtype = self.patch_embed.proj.weight.dtype
        feat2, _, _, _ = self._encode_image(x.to(dtype=target_dtype), do_mask=False)
        lfq_out = self._quantize_ref_features(feat2)
        return lfq_out["indices"]

    @torch.no_grad()
    def decode_with_indices(
        self,
        img1: torch.Tensor,
        indices: torch.Tensor,
        fixed_mask: torch.Tensor | None = None,
        is_normalized: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Reconstruct masked `img1` given arbitrary external `[B, 32]` LFQ token indices
        (e.g., predicted by Stage 2 Qwen3 from a text prompt!).
        """
        x1 = img1 if is_normalized else self.preprocess_u8(img1)
        target_dtype = self.patch_embed.proj.weight.dtype
        feat1, pos1, mask1, ids_keep1 = self._encode_image(x1.to(dtype=target_dtype), do_mask=True, fixed_mask=fixed_mask)
        mem2 = self.lfq.decode_indices(indices) + self.tok_pos_emb.to(dtype=target_dtype)
        for blk in self.post_q_blocks:
            mem2 = blk(mem2)
        pred = self._decode_from_mem(feat1, pos1, mask1, mem2, ids_keep=ids_keep1)
        target = self.patchify(x1)
        return pred, mask1, target

    @torch.no_grad()
    def reconstruct_from_tokens_only(self, img2: torch.Tensor, is_normalized: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure 100%-masked reconstruction (ZERO visible target patches): decodes strictly from the 32 LFQ tokens of `img2`."""
        x2 = img2 if is_normalized else self.preprocess_u8(img2)
        target_dtype = self.patch_embed.proj.weight.dtype
        feat2, pos2, _, _ = self._encode_image(x2.to(dtype=target_dtype), do_mask=False)
        lfq_out = self._quantize_ref_features(feat2)
        all_masked = torch.ones((x2.size(0), pos2.size(1)), dtype=torch.bool, device=x2.device)
        pred = self._decode_from_mem(None, pos2, all_masked, lfq_out["mem2"])
        return pred, self.patchify(x2)

    def forward(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        fixed_mask: torch.Tensor | None = None,
        full_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        CroCo Cross-View Completion forward pass through the 32 x 2^12 LFQ bottleneck.
        Args:
            img1: Target image `[B, 3, S, S]` (ImageNet-normalized; masked by `mask_ratio`, or 100% masked where `full_mask=True`).
            img2: Reference image `[B, 3, S, S]` (ImageNet-normalized; unmasked -> 32 LFQ tokens).
            full_mask: Optional `[B]` bool mask; where `True`, target `img1` has ZERO visible patches
                       so 100% of reconstruction MUST come through the 32 LFQ tokens!
        """
        feat1, pos1, mask1, ids_keep1 = self._encode_image(img1, do_mask=True, fixed_mask=fixed_mask)
        feat2, _, _, _ = self._encode_image(img2, do_mask=False)
        lfq_out = self._quantize_ref_features(feat2)
        pred = self._decode_from_mem(feat1, pos1, mask1, lfq_out["mem2"], ids_keep=ids_keep1, full_mask=full_mask)
        if full_mask is not None:
            mask1 = mask1 | full_mask.unsqueeze(1)
        target = self.patchify(img1)
        return {
            "pred": pred,
            "mask": mask1,
            "target": target,
            "indices": lfq_out["indices"],
            "q_bits": lfq_out["q_bits"],
            "aux_loss": lfq_out["aux_loss"],
            "entropy_loss": lfq_out["entropy_loss"],
            "commit_loss": lfq_out["commit_loss"],
            "per_sample_entropy": lfq_out["per_sample_entropy"],
            "codebook_entropy": lfq_out["codebook_entropy"],
            "perplexity": lfq_out["perplexity"],
            "bit_mean": lfq_out["bit_mean"],
            "bit_std": lfq_out["bit_std"],
        }


def download_croco_pretrained(preset: str, cache_dir: str | Path) -> Path:
    """Download official Naver CroCo v2 checkpoint if not cached locally."""
    info = CROCO_V2_PRESETS.get(preset)
    if info is None:
        raise ValueError(f"Unknown CroCo preset {preset!r}; choose from {list(CROCO_V2_PRESETS)}")
    if not info["url"]:
        raise ValueError(f"Preset {preset!r} has no pretrained URL (trains from scratch).")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / info["filename"]
    if dst.is_file() and dst.stat().st_size > 1_000_000:
        return dst
    tmp = dst.with_suffix(".pth.tmp")
    print(f"[croco] Downloading {info['filename']} from Naver Labs...", flush=True)
    urllib.request.urlretrieve(info["url"], str(tmp))
    tmp.replace(dst)
    print(f"[croco] Downloaded -> {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
    return dst


def load_croco_lfq(
    ckpt_path: str | Path,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    config_path: str | Path | None = None,
    eval_frozen: bool = True,
) -> CroCoLFQ:
    """Load a trained Stage-1 `CroCoLFQ` checkpoint (+ sidecar `croco_lfq_config.json`) cleanly."""
    from safetensors.torch import load_file

    ckpt_path = Path(ckpt_path)
    cfg_p = Path(config_path) if config_path else (ckpt_path.parent / "croco_lfq_config.json")
    cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
    model = CroCoLFQ(**cfg)

    raw_sd = load_file(str(ckpt_path), device="cpu")
    clean_sd = {k.replace("._orig_mod.", "."): v for k, v in raw_sd.items()}
    model.load_state_dict(clean_sd, strict=True)
    model = model.to(device=device)
    if dtype is not None:
        model = model.to(dtype=dtype)
    if eval_frozen:
        model.eval().requires_grad_(False)
    return model


# ---------------------------------------------------------------------------
# 5. Stage 3 Conditioner: 32 x 2^12 LFQ Tokens -> HDM XUDiT `ctx_dim`
# ---------------------------------------------------------------------------
class CroCoLFQConditioner(nn.Module):
    """
    Projects 32 discrete `2^12 = 4,096` CroCo-LFQ tokens into HDM `XUDiT`'s `ctx_dim`
    so they concatenate directly alongside Qwen3 text hidden states:
        `ctx = torch.cat([ctx_qwen, lfq_ctx], dim=1)`

    Design highlights:
      - Hybrid factorized 12-bit MLP (`{-1, +1}^12 -> hidden_dim`) + zero-init residual
        4,096-entry lookup table (`nn.Embedding(4096, hidden_dim)`): generalizes across
        Hamming-neighbor LFQ codes from step 1 while still allowing code-specific detail.
      - Learnable per-slot null token (`null_tok`) for CFG dropout (`lfq_drop_prob`),
        applied cleanly per sample in a batch via `keep_mask`.
      - Output anchored at `base_ctx_token` (initialized from Qwen3 `<pad>` hidden state)
        with `out_scale` initialized to `0.0` so pretrained `XUDiT` starts with ZERO
        step-0 disruption!
    """

    def __init__(
        self,
        ctx_dim: int,
        num_tokens: int = 32,
        num_bits: int = 12,
        hidden_dim: int = 512,
        depth: int = 2,
        num_heads: int = 8,
    ):
        super().__init__()
        self.ctx_dim = int(ctx_dim)
        self.num_tokens = int(num_tokens)
        self.num_bits = int(num_bits)
        self.codebook_size = 1 << self.num_bits
        self.hidden_dim = int(hidden_dim)

        self.bit_mlp = nn.Sequential(
            nn.Linear(self.num_bits, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.code_emb = nn.Embedding(self.codebook_size, hidden_dim)
        nn.init.zeros_(self.code_emb.weight)

        self.null_tok = nn.Parameter(torch.zeros(1, num_tokens, hidden_dim))
        self.slot_pos_emb = nn.Parameter(torch.randn(1, num_tokens, hidden_dim) * 0.02)
        self.blocks = nn.ModuleList([
            _BidirectionalTokenBlock(hidden_dim, num_heads=num_heads, mlp_ratio=4.0)
            for _ in range(depth)
        ])
        self.out_norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.out_proj = nn.Linear(hidden_dim, ctx_dim)

        # Anchored neutral baseline + zero-init scale for seamless pretrained XUDiT adaptation
        self.base_ctx_token = nn.Parameter(torch.zeros(1, 1, ctx_dim))
        self.out_scale = nn.Parameter(torch.zeros(ctx_dim))

    @torch.no_grad()
    def init_neutral_from_qwen(self, qwen_pad_vec: torch.Tensor):
        v = qwen_pad_vec.detach().float().view(1, 1, self.ctx_dim)
        self.base_ctx_token.copy_(v.to(self.base_ctx_token.dtype))

    def _indices_to_signed_bits(self, indices: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        shifts = torch.arange(self.num_bits, device=indices.device, dtype=torch.int64)
        bits01 = ((indices.to(torch.int64).unsqueeze(-1) >> shifts) & 1).to(dtype=dtype)
        return bits01 * 2.0 - 1.0

    def null_tokens(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return unconditional (dropped-LFQ) conditioning tokens `[B, 32, ctx_dim]`."""
        h = self.null_tok.to(device=device, dtype=dtype).expand(batch_size, -1, -1)
        h = h + self.slot_pos_emb.to(device=device, dtype=dtype)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_proj(self.out_norm(h))
        return self.base_ctx_token.to(device=device, dtype=dtype) + self.out_scale.to(device=device, dtype=dtype) * h

    def forward(
        self,
        indices: torch.Tensor,
        keep_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            indices: `[B, 32]` integer LFQ token indices in `[0..4095]`.
            keep_mask: Optional `[B]` boolean/float mask (`1` = use LFQ tokens, `0` = null_tok for CFG).
        Returns:
            `[B, 32, ctx_dim]` ready to concatenate with Qwen3 `ctx`.
        """
        dtype = self.out_proj.weight.dtype
        bits = self._indices_to_signed_bits(indices, dtype=dtype)
        h = self.bit_mlp(bits) + self.code_emb(indices.to(torch.long)).to(dtype=dtype)
        if keep_mask is not None:
            km = keep_mask.to(device=h.device, dtype=dtype).view(-1, 1, 1)
            null = self.null_tok.to(device=h.device, dtype=dtype).expand_as(h)
            h = km * h + (1.0 - km) * null
        h = h + self.slot_pos_emb.to(device=h.device, dtype=dtype)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_proj(self.out_norm(h))
        return self.base_ctx_token.to(device=h.device, dtype=dtype) + self.out_scale.to(device=h.device, dtype=dtype) * h
