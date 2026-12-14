"""
PRA-L: Parallel Rollout Approximation for Pixel-Space Autoregressive Image Generation
(arXiv:2606.27978v2) adapted for Tag-Prefix 1D Sequences (No VAE, No Text Encoder).

Key design:
  - Raw 256x256 RGB image -> 256 raster-scan 16x16x3 (768-dim) pixel patch tokens.
  - Conditioning tags -> 1 token per tag from a learned `nn.Embedding(vocab_size, dim)`
    concatenated at the beginning of the sequence: `[tag_1, ..., tag_K, patch_1, ..., patch_256]`,
    processed as a single 1D causal sequence with 1D RoPE.
  - Four end-to-end modules (PRA-L default: 511M params):
      1. `f_theta`: Causal AR Transformer (30L, 16H, d=1024, SwiGLU, pre-RMSNorm, 1D RoPE)
      2. `g_psi`: Intermediate-state target encoder (d_z=16, 4 SwiGLU AdaLN blocks, d_r=768)
      3. `D_phi`: Causal 1-step Pixel Decoder (8L, 12H, d_r=768, KV-cacheable)
      4. `v_omega`: Flow Matching head (8 SwiGLU blocks, 2 shared AdaLN groups, d=1024)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class PRAConfig:
    # Image / patch geometry
    image_size: int = 256
    patch_size: int = 16
    in_channels: int = 3
    dz: int = 16

    # Tag prefix vocabulary (0=PAD, 1=NULL/CFG, 2=BOS_IMG)
    vocab_size: int = 65536
    pad_token_id: int = 0
    null_token_id: int = 1
    bos_token_id: int = 2

    # AR Transformer f_theta (PRA-L: 30L, 16H, d=1024)
    ar_layers: int = 30
    ar_heads: int = 16
    ar_dim: int = 1024
    ar_mlp_dim: int = 2816

    # Pixel Decoder D_phi & Target Encoder g_psi (PRA-L: 8L, 12H, d_r=768)
    dec_layers: int = 8
    dec_heads: int = 12
    dec_dim: int = 768
    dec_mlp_dim: int = 2048
    enc_blocks: int = 4

    # Flow Head v_omega (PRA-L: 8 blocks, 2 shared AdaLN groups, d=1024)
    diff_blocks: int = 8
    diff_adaln_groups: int = 2
    diff_dim: int = 1024

    # Training hyperparameters (Appendix A-D)
    p_sample_mask: float = 0.9
    p_token_mask: float = 0.5
    t_min: float = 0.0
    gt_replace_prob: float = 0.04
    gt_noise_std: float = 0.1
    lambda_rec: float = 1.0
    lambda_lpips: float = 1.0
    lambda_repr: float = 1.0

    @property
    def patch_dim(self) -> int:
        return self.patch_size * self.patch_size * self.in_channels

    @property
    def num_patches(self) -> int:
        g = self.image_size // self.patch_size
        return g * g


def patchify_pixels(img: torch.Tensor, patch_size: int = 16) -> torch.Tensor:
    """[B, 3, H, W] -> [B, T, P*P*3] in raster-scan order."""
    b, c, h, w = img.shape
    gh, gw = h // patch_size, w // patch_size
    x = img.view(b, c, gh, patch_size, gw, patch_size)
    x = x.permute(0, 2, 4, 3, 5, 1).contiguous()
    return x.view(b, gh * gw, patch_size * patch_size * c)


def unpatchify_pixels(tokens: torch.Tensor, image_size: int = 256, patch_size: int = 16, channels: int = 3) -> torch.Tensor:
    """[B, T, P*P*3] -> [B, 3, H, W]."""
    b, _, _ = tokens.shape
    gh = gw = image_size // patch_size
    x = tokens.view(b, gh, gw, patch_size, patch_size, channels)
    x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
    return x.view(b, channels, image_size, image_size)


class Rotary1D(nn.Module):
    """1D Rotary Position Embedding for causal 1D sequences."""

    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # [L, D/2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [L, D]
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        return torch.cat([-x[..., d:], x[..., :d]], dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor, offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        # q, k: [B, H, L, D]
        seq_len = q.size(2)
        cos = self.cos_cached[offset : offset + seq_len].to(device=q.device, dtype=q.dtype)[None, None, :, :]
        sin = self.sin_cached[offset : offset + seq_len].to(device=q.device, dtype=q.dtype)[None, None, :, :]
        q_rot = q * cos + self._rotate_half(q) * sin
        k_rot = k * cos + self._rotate_half(k) * sin
        return q_rot, k_rot


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w1, w2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(w1) * w2)


class CausalTransformerBlock(nn.Module):
    """Pre-RMSNorm Causal Attention + SwiGLU FFN with 1D RoPE and optional KV cache."""

    def __init__(self, dim: int, heads: int, mlp_dim: int, max_seq_len: int = 2048):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        self.mlp = SwiGLU(dim, mlp_dim)
        self.rope = Rotary1D(self.head_dim, max_seq_len=max_seq_len)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        rope_offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        b, l, d = x.shape
        h_in = self.norm1(x)
        q, k, v = self.qkv(h_in).view(b, l, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = self.rope(q, k, offset=rope_offset)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
        new_cache = (k, v)

        if kv_cache is not None and l == 1 and attn_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        elif attn_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

        out = out.transpose(1, 2).reshape(b, l, d)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x, new_cache


class CausalTransformer(nn.Module):
    def __init__(self, layers: int, dim: int, heads: int, mlp_dim: int, max_seq_len: int = 2048):
        super().__init__()
        self.blocks = nn.ModuleList(
            [CausalTransformerBlock(dim, heads, mlp_dim, max_seq_len=max_seq_len) for _ in range(layers)]
        )
        self.final_norm = nn.RMSNorm(dim, eps=1e-6)
        self.grad_ckpt = False

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        rope_offset: int = 0,
        return_caches: bool = False,
    ):
        new_caches = [] if return_caches else None
        for idx, blk in enumerate(self.blocks):
            cache_i = kv_caches[idx] if kv_caches is not None else None
            if self.grad_ckpt and self.training and cache_i is None and not return_caches:
                x, _ = checkpoint(blk, x, attn_mask, None, rope_offset, use_reentrant=False)
                nc = None
            else:
                x, nc = blk(x, attn_mask=attn_mask, kv_cache=cache_i, rope_offset=rope_offset)
            if return_caches:
                new_caches.append(nc)
        x = self.final_norm(x)
        if return_caches:
            return x, new_caches
        return x


class _AdaLNSwiGLUBlock(nn.Module):
    """Shared-AdaLN SwiGLU residual block used by both g_psi and v_omega."""

    def __init__(self, dim: int, cond_dim: int, has_adaln: bool = True):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = SwiGLU(dim, int(dim * 2))
        self.ada_ln = nn.Linear(cond_dim, 3 * dim) if has_adaln else None
        if self.ada_ln is not None:
            nn.init.zeros_(self.ada_ln.weight)
            nn.init.zeros_(self.ada_ln.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor, cached_ada=None):
        if self.ada_ln is not None:
            shift, scale, gate = self.ada_ln(F.silu(c)).chunk(3, dim=-1)
        else:
            shift, scale, gate = cached_ada
        h = self.norm(x) * (1.0 + scale) + shift
        return x + gate * self.mlp(h), (shift, scale, gate)


class IntermediateTargetEncoder(nn.Module):
    """
    PRA g_psi (Appendix A.3): maps (x_i, h_{i-1}) -> low-dim z_i in R^{d_z}.
    Applies two-level token masking (p_sample=0.9, p_token=0.5) during training.
    """

    def __init__(self, cfg: PRAConfig):
        super().__init__()
        self.p_sample = cfg.p_sample_mask
        self.p_token = cfg.p_token_mask
        self.patch_proj = nn.Linear(cfg.patch_dim, cfg.dec_dim)
        self.mask_emb = nn.Parameter(torch.randn(1, 1, cfg.dec_dim) * 0.02)
        self.cond_norm = nn.RMSNorm(cfg.ar_dim, eps=1e-6)
        self.cond_pos = nn.Parameter(torch.randn(1, cfg.num_patches, cfg.ar_dim) * 0.02)
        self.cond_proj = nn.Linear(cfg.ar_dim, cfg.dec_dim)

        self.blocks = nn.ModuleList(
            [_AdaLNSwiGLUBlock(cfg.dec_dim, cfg.dec_dim, has_adaln=(i % 2 == 0)) for i in range(cfg.enc_blocks)]
        )
        self.out_norm = nn.LayerNorm(cfg.dec_dim, eps=1e-6)
        self.out_proj = nn.Linear(cfg.dec_dim, cfg.dz)

    def forward(self, x_patches: torch.Tensor, h_prev: torch.Tensor, apply_mask: bool = True) -> torch.Tensor:
        # x_patches: [B, T, D_patch], h_prev: [B, T, D_ar]
        b, t, _ = x_patches.shape
        h = self.patch_proj(x_patches)
        if apply_mask and self.training:
            sel = (torch.rand(b, 1, 1, device=h.device) < self.p_sample)
            tok_m = (torch.rand(b, t, 1, device=h.device) < self.p_token)
            mask = sel & tok_m
            h = torch.where(mask, self.mask_emb.to(h.dtype), h)

        c = self.cond_proj(self.cond_norm(h_prev) + self.cond_pos[:, :t].to(h_prev.dtype))
        cached_ada = None
        for blk in self.blocks:
            h, cached_ada = blk(h, c, cached_ada)
        z_raw = self.out_proj(self.out_norm(h))
        return F.layer_norm(z_raw, (z_raw.size(-1),), eps=1e-6)


class CausalPixelDecoder(nn.Module):
    """
    PRA D_phi (Appendix A.4): causal Transformer mapping noisy intermediate state z_tilde -> pixel patch x_bar.
    """

    def __init__(self, cfg: PRAConfig):
        super().__init__()
        self.in_proj = nn.Linear(cfg.dz, cfg.dec_dim)
        self.trns = CausalTransformer(
            layers=cfg.dec_layers,
            dim=cfg.dec_dim,
            heads=cfg.dec_heads,
            mlp_dim=cfg.dec_mlp_dim,
            max_seq_len=cfg.num_patches + 16,
        )
        self.head = nn.Sequential(
            nn.Linear(cfg.dec_dim, cfg.dec_dim),
            nn.SiLU(),
            nn.Linear(cfg.dec_dim, cfg.patch_dim),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(
        self,
        z: torch.Tensor,
        kv_caches=None,
        rope_offset: int = 0,
        return_caches: bool = False,
    ):
        h = self.in_proj(z)
        out = self.trns(h, attn_mask=None, kv_caches=kv_caches, rope_offset=rope_offset, return_caches=return_caches)
        if return_caches:
            feat, caches = out
            return self.head(feat), caches
        return self.head(out)


class _SinusoidalTime(nn.Module):
    def __init__(self, dim: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=s.device, dtype=torch.float32) / half)
        args = s.reshape(-1, 1).float() * 1000.0 * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class FlowHead(nn.Module):
    """
    PRA v_omega (Appendix A.5): SwiGLU MLP stack with shared AdaLN modulation.
    Predicts rectified-flow velocity v(z_s, s, h_{i-1}) for z_i in R^{d_z}.
    """

    def __init__(self, cfg: PRAConfig):
        super().__init__()
        d = cfg.diff_dim
        self.in_proj = nn.Linear(cfg.dz, d)
        self.cond_norm = nn.RMSNorm(cfg.ar_dim, eps=1e-6)
        self.cond_pos = nn.Parameter(torch.randn(1, cfg.num_patches, cfg.ar_dim) * 0.02)
        self.cond_proj = nn.Linear(cfg.ar_dim, d) if cfg.ar_dim != d else nn.Identity()
        self.time_emb = _SinusoidalTime(d)

        group_size = max(1, cfg.diff_blocks // cfg.diff_adaln_groups)
        self.blocks = nn.ModuleList(
            [_AdaLNSwiGLUBlock(d, d, has_adaln=(i % group_size == 0)) for i in range(cfg.diff_blocks)]
        )
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_adaln = nn.Linear(d, 2 * d)
        self.out_proj = nn.Linear(d, cfg.dz)
        nn.init.zeros_(self.final_adaln.weight)
        nn.init.zeros_(self.final_adaln.bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def make_cond(self, h_prev: torch.Tensor, pos_idx: slice | int | None = None) -> torch.Tensor:
        c = self.cond_norm(h_prev)
        if pos_idx is None:
            c = c + self.cond_pos[:, : h_prev.size(1)].to(c.dtype)
        elif isinstance(pos_idx, int):
            c = c + self.cond_pos[:, pos_idx : pos_idx + 1].to(c.dtype)
        else:
            c = c + self.cond_pos[:, pos_idx].to(c.dtype)
        return self.cond_proj(c)

    def forward(self, z_s: torch.Tensor, s: torch.Tensor, cond_c: torch.Tensor) -> torch.Tensor:
        # z_s: [N, dz], s: [N], cond_c: [N, d]
        h = self.in_proj(z_s)
        mod = F.silu(self.time_emb(s) + cond_c)
        cached_ada = None
        for blk in self.blocks:
            h, cached_ada = blk(h, mod, cached_ada)
        shift, scale = self.final_adaln(mod).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        return self.out_proj(h)

    @torch.no_grad()
    def sample(
        self,
        cond_pos: torch.Tensor,
        cond_neg: torch.Tensor | None = None,
        cfg_scale: float = 1.0,
        num_steps: int = 100,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Appendix C sampler: 100 Euler steps on s in [0, 0.96] + final step to s=1.0."""
        b = cond_pos.size(0)
        device = cond_pos.device
        dtype = cond_pos.dtype
        z = torch.randn((b, self.out_proj.out_features), device=device, dtype=torch.float32, generator=generator)

        use_cfg = cond_neg is not None and abs(float(cfg_scale) - 1.0) > 1e-4
        if use_cfg:
            c_both = torch.cat([cond_pos, cond_neg], dim=0)

        dt = 0.96 / float(num_steps)
        for step in range(num_steps):
            s_val = step * dt
            if use_cfg:
                s_vec = torch.full((2 * b,), s_val, device=device, dtype=dtype)
                v_pos, v_neg = self.forward(z.to(dtype).repeat(2, 1), s_vec, c_both).float().chunk(2, dim=0)
                v = v_neg + float(cfg_scale) * (v_pos - v_neg)
            else:
                v = self.forward(z.to(dtype), torch.full((b,), s_val, device=device, dtype=dtype), cond_pos).float()
            z = z + dt * v

        # Final deterministic Euler step 0.96 -> 1.0
        dt_last = 0.04
        if use_cfg:
            s_vec = torch.full((2 * b,), 0.96, device=device, dtype=dtype)
            v_pos, v_neg = self.forward(z.to(dtype).repeat(2, 1), s_vec, c_both).float().chunk(2, dim=0)
            v = v_neg + float(cfg_scale) * (v_pos - v_neg)
        else:
            v = self.forward(z.to(dtype), torch.full((b,), 0.96, device=device, dtype=dtype), cond_pos).float()
        z = z + dt_last * v
        return F.layer_norm(z, (z.size(-1),), eps=1e-6)


class PRAPixelAR(nn.Module):
    """
    Full Tag-Prefix 1D Pixel-Space Autoregressive PRA-L Model (No VAE, No TE).
    Sequence layout: `[tag_1, ..., tag_K, <bos_img>, patch_1, ..., patch_{T-1}]`
      -> causal hidden states at `[<bos_img>, patch_1, ..., patch_{T-1}]` predict `[1..T]`.
    """

    def __init__(self, cfg: PRAConfig):
        super().__init__()
        self.cfg = cfg
        self.tag_emb = nn.Embedding(cfg.vocab_size, cfg.ar_dim, padding_idx=cfg.pad_token_id)
        nn.init.normal_(self.tag_emb.weight, std=0.02)
        self.bos_img_emb = nn.Parameter(torch.randn(1, 1, cfg.ar_dim) * 0.02)
        self.patch_in_proj = nn.Linear(cfg.patch_dim, cfg.ar_dim)

        max_len = cfg.num_patches + 256
        self.ar_trns = CausalTransformer(
            layers=cfg.ar_layers,
            dim=cfg.ar_dim,
            heads=cfg.ar_heads,
            mlp_dim=cfg.ar_mlp_dim,
            max_seq_len=max_len,
        )
        self.target_enc = IntermediateTargetEncoder(cfg)
        self.pixel_dec = CausalPixelDecoder(cfg)
        self.flow_head = FlowHead(cfg)

        # Auxiliary representation head L_repr (Eq. 6): predicts per-patch normalized pixel values
        self.repr_head = nn.Linear(cfg.ar_dim, cfg.patch_dim)

    def set_grad_ckpt(self, enabled: bool):
        self.ar_trns.grad_ckpt = bool(enabled)
        self.pixel_dec.trns.grad_ckpt = bool(enabled)

    def _build_1d_causal_pad_mask(self, tag_ids: torch.Tensor, num_img_steps: int, dtype: torch.dtype) -> torch.Tensor:
        """
        Builds additive causal + tag-padding mask `[B, 1, L, L]` where `L = K_tag + num_img_steps`.
        Padding tag tokens (`tag_ids == 0`) are masked out as keys so image tokens never attend to PAD.
        """
        b, k_tag = tag_ids.shape
        l = k_tag + num_img_steps
        device = tag_ids.device
        causal = torch.triu(torch.full((l, l), float("-inf"), device=device, dtype=dtype), diagonal=1)
        mask = causal.unsqueeze(0).unsqueeze(0).expand(b, 1, l, l).clone()
        pad_k = (tag_ids == self.cfg.pad_token_id)  # [B, K_tag]
        if pad_k.any():
            mask[:, :, :, :k_tag] = mask[:, :, :, :k_tag].masked_fill(pad_k[:, None, None, :], float("-inf"))
        return mask

    def _forward_ar_1d(self, tag_ids: torch.Tensor, img_patches_shifted: torch.Tensor) -> torch.Tensor:
        """
        Runs `f_theta` on `[tag_tokens (K_tag), <bos_img>, patch_1..patch_{T-1}]`
        and returns causal prefix hidden states `h_{0..T-1}` of shape `[B, T, D_ar]`.
        """
        b, k_tag = tag_ids.shape
        t = img_patches_shifted.size(1) + 1  # <bos_img> + (T-1) patches = T prediction steps
        tag_tok = self.tag_emb(tag_ids)
        bos = self.bos_img_emb.to(tag_tok.dtype).expand(b, -1, -1)
        patch_tok = self.patch_in_proj(img_patches_shifted.to(tag_tok.dtype))
        seq = torch.cat([tag_tok, bos, patch_tok], dim=1)  # [B, K_tag + T, D_ar]
        mask = self._build_1d_causal_pad_mask(tag_ids, t, dtype=seq.dtype)
        out = self.ar_trns(seq, attn_mask=mask)
        return out[:, k_tag : k_tag + t, :]  # [B, T, D_ar]

    def forward(
        self,
        img: torch.Tensor,
        tag_ids: torch.Tensor,
        lpips_fn=None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        return self.forward_loss(img, tag_ids, lpips_fn=lpips_fn)

    def forward_loss(
        self,
        img: torch.Tensor,
        tag_ids: torch.Tensor,
        lpips_fn=None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Full Algorithm 1 training step:
          1. Pass 1 (teacher-forced on clean x): h = f_theta(tags, x_{<T}) -> z = g_psi(x, h)
          2. Perturb z_tilde = (1 - t)*z0 + t*z -> decode x_bar = D_phi(z_tilde)
          3. Pass 2 (parallel rollout-like input): h_bar = f_theta(tags, sg(x_bar_{<T}))
          4. Flow Matching loss L_AR + L_rec + L_lpips + L_repr
        """
        b = img.size(0)
        device = img.device
        x_patches = patchify_pixels(img, self.cfg.patch_size)  # [B, T, 768]
        t_len = x_patches.size(1)

        # Pass 1: clean teacher-forced AR + intermediate target z
        h_clean = self._forward_ar_1d(tag_ids, x_patches[:, :-1, :])  # [B, T, D_ar]
        z_target = self.target_enc(x_patches, h_clean, apply_mask=True)  # [B, T, dz]

        # Perturb z -> z_tilde, decode inference-like pixel sequence x_bar
        t_pert = torch.empty((b, t_len, 1), device=device, dtype=torch.float32).uniform_(self.cfg.t_min, 1.0)
        z0 = torch.randn_like(z_target, dtype=torch.float32)
        z_tilde = (1.0 - t_pert) * z0 + t_pert * z_target.float()
        x_bar = self.pixel_dec(z_tilde.to(h_clean.dtype))  # [B, T, 768]

        # Construct stop-grad rollout-like input with 4% GT replacement (Appendix B)
        x_in = x_bar.detach()
        if self.cfg.gt_replace_prob > 0.0:
            rep_mask = torch.rand((b, t_len, 1), device=device) < self.cfg.gt_replace_prob
            x_gt_noisy = x_patches + self.cfg.gt_noise_std * torch.randn_like(x_patches)
            x_in = torch.where(rep_mask, x_gt_noisy.to(x_in.dtype), x_in)

        # Pass 2: AR Transformer conditioned on decoded rollout-like prefixes
        h_bar = self._forward_ar_1d(tag_ids, x_in[:, :-1, :])  # [B, T, D_ar]

        # Flow Matching training on z_target conditioned on h_bar
        s = torch.sigmoid(torch.randn((b * t_len,), device=device, dtype=torch.float32))
        eps = torch.randn((b * t_len, self.cfg.dz), device=device, dtype=torch.float32)
        z_flat = z_target.detach().reshape(b * t_len, self.cfg.dz).float()
        z_s = (1.0 - s.unsqueeze(-1)) * eps + s.unsqueeze(-1) * z_flat
        v_target = z_flat - eps

        cond_c = self.flow_head.make_cond(h_bar).reshape(b * t_len, self.cfg.diff_dim)
        v_pred = self.flow_head(z_s.to(cond_c.dtype), s.to(cond_c.dtype), cond_c)
        loss_ar = F.mse_loss(v_pred.float(), v_target)

        # Reconstruction losses (pixel L1/MSE + LPIPS)
        img_rec = unpatchify_pixels(x_bar, self.cfg.image_size, self.cfg.patch_size, self.cfg.in_channels)
        loss_rec = F.l1_loss(img_rec.float(), img.float()) + F.mse_loss(img_rec.float(), img.float())

        if lpips_fn is not None and self.cfg.lambda_lpips > 0.0:
            loss_lpips = lpips_fn(img_rec.float().clamp(-1.0, 1.0), img.float()).mean()
        else:
            loss_lpips = torch.zeros((), device=device, dtype=torch.float32)

        # Auxiliary representation loss predicting normalized pixel patch from h_clean
        x_norm = F.layer_norm(x_patches.float(), (x_patches.size(-1),), eps=1e-6)
        repr_pred = self.repr_head(h_clean)
        loss_repr = F.mse_loss(repr_pred.float(), x_norm.detach())

        total = (
            loss_ar
            + self.cfg.lambda_rec * loss_rec
            + self.cfg.lambda_lpips * loss_lpips
            + self.cfg.lambda_repr * loss_repr
        )
        metrics = {
            "loss": float(total.detach().item()),
            "loss_ar": float(loss_ar.detach().item()),
            "loss_rec": float(loss_rec.detach().item()),
            "loss_lpips": float(loss_lpips.detach().item()),
            "loss_repr": float(loss_repr.detach().item()),
        }
        return total, metrics

    @torch.no_grad()
    def sample(
        self,
        tag_ids: torch.Tensor,
        cfg_scale: float = 4.0,
        flow_steps: int = 100,
        seed: int = 42,
    ) -> torch.Tensor:
        """
        Algorithm 2 sequential KV-cached rollout with linear CFG over AR positions.
        Returns generated image tensor `[B, 3, H, W]` in `[-1, 1]`.
        """
        b, k_tag = tag_ids.shape
        t_len = self.cfg.num_patches
        device = tag_ids.device
        dtype = self.tag_emb.weight.dtype
        gen = torch.Generator(device=device).manual_seed(int(seed))

        use_cfg = abs(float(cfg_scale) - 1.0) > 1e-4
        if use_cfg:
            null_tags = torch.full_like(tag_ids, self.cfg.pad_token_id)
            null_tags[:, 0] = self.cfg.null_token_id
            tags_both = torch.cat([tag_ids, null_tags], dim=0)
            b_eff = 2 * b
        else:
            tags_both = tag_ids
            b_eff = b

        # Prefill AR KV cache with [tag_tokens, <bos_img>]
        tag_tok = self.tag_emb(tags_both)
        bos = self.bos_img_emb.to(dtype).expand(b_eff, -1, -1)
        prefill = torch.cat([tag_tok, bos], dim=1)
        prefill_mask = self._build_1d_causal_pad_mask(tags_both, 1, dtype=dtype)
        h_out, ar_caches = self.ar_trns(prefill, attn_mask=prefill_mask, rope_offset=0, return_caches=True)
        h_cur = h_out[:, -1:, :]  # [b_eff, 1, D_ar]
        ar_offset = k_tag + 1

        # Build key padding mask for subsequent 1-token AR steps so PAD tags stay masked
        pad_k = (tags_both == self.cfg.pad_token_id)  # [b_eff, K_tag]
        dec_caches = None
        patches_out = []

        for step in range(t_len):
            # Linear CFG schedule over AR position (Appendix C)
            cur_cfg = 1.0 + (float(cfg_scale) - 1.0) * (float(step) / float(max(1, t_len - 1))) if use_cfg else 1.0
            c_all = self.flow_head.make_cond(h_cur, pos_idx=step).squeeze(1)
            if use_cfg:
                c_pos, c_neg = c_all.chunk(2, dim=0)
                z_i = self.flow_head.sample(c_pos, c_neg, cfg_scale=cur_cfg, num_steps=flow_steps, generator=gen)
            else:
                z_i = self.flow_head.sample(c_all, None, cfg_scale=1.0, num_steps=flow_steps, generator=gen)

            # Decode 1 pixel patch via KV-cached D_phi
            x_i, dec_caches = self.pixel_dec(
                z_i.unsqueeze(1).to(dtype), kv_caches=dec_caches, rope_offset=step, return_caches=True
            )
            patches_out.append(x_i)

            if step < t_len - 1:
                x_in = x_i.repeat(2, 1, 1) if use_cfg else x_i
                tok_next = self.patch_in_proj(x_in)
                cur_len = ar_offset + 1
                step_mask = torch.zeros((b_eff, 1, 1, cur_len), device=device, dtype=dtype)
                if pad_k.any():
                    step_mask[:, :, :, :k_tag] = step_mask[:, :, :, :k_tag].masked_fill(
                        pad_k[:, None, None, :], float("-inf")
                    )
                h_cur, ar_caches = self.ar_trns(
                    tok_next, attn_mask=step_mask, kv_caches=ar_caches, rope_offset=ar_offset, return_caches=True
                )
                ar_offset += 1

        all_patches = torch.cat(patches_out, dim=1)  # [B, T, 768]
        return unpatchify_pixels(all_patches, self.cfg.image_size, self.cfg.patch_size, self.cfg.in_channels)
