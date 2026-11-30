"""
Haruka-Tagger Binary Prompt-Residual Tokenizer (32 ordered tokens x 12 binary bits).

Architecture:
  1. Frozen `HarukaSpatialExtractor`: loads `backbone.*` (`eva02_base_patch14_448`) from
     `KaraKaraWitch/haruka-tagger` (`haruka-tagger.safetensors`), extracting `[B, 1025, 768]`
     (CLS + 32x32 spatial patch tokens).
  2. Trainable `PromptResidualTokenizer`:
     - 32 learnable ordered queries cross-attend to Haruka's 1025 spatial+CLS tokens with
       CAUSAL self-attention across the 32 queries (so query j only encodes incremental
       residual information not captured by queries 0..j-1).
     - Projects to `[B, 32, 12]` logits -> binary `{0, 1}` quantization via Straight-Through
       Estimator (STE) (`2^12 = 4,096` discrete codes per token, `384` bits total).
     - Structured left-to-right prefix masking (`k in 0..32`): keeps tokens `0..k-1` and
       replaces tokens `k..31` with a learnable `[MASK]` embedding BEFORE post-mask
       formatting (guaranteeing 0.0 right-to-left bit leakage).
     - Projects into Qwen3/XUDiT `ctx_dim` (`1024`) to concatenate directly alongside text:
       `ctx = cat([ctx_qwen, res_tokens], dim=1)` fed into a FROZEN `XUDiT` backbone.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class HarukaSpatialExtractor(nn.Module):
    """`eva02_base_patch14_448` spatial feature extractor from `KaraKaraWitch/haruka-tagger`."""

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        backbone_name: str = "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k",
        weights_path: str | None = None,
        trainable: bool = False,
        grad_ckpt: bool = False,
    ):
        super().__init__()
        import timm

        self.backbone_name = backbone_name
        self.trainable = bool(trainable)
        self.backbone = timm.create_model(
            backbone_name, pretrained=False, num_classes=0, global_pool=""
        )
        self.embed_dim = int(self.backbone.num_features)  # 768
        self.register_buffer(
            "mean", torch.tensor(self.IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(self.IMAGENET_STD).view(1, 3, 1, 1), persistent=False
        )

        if weights_path is not None:
            self.load_haruka_backbone(weights_path)

        if grad_ckpt and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

        if self.trainable:
            self.train()
            self.requires_grad_(True)
        else:
            self.eval()
            self.requires_grad_(False)

    def load_haruka_backbone(self, weights_path: str):
        """Load only `backbone.*` weights from `haruka-tagger.safetensors` (skips 98.8k tag head)."""
        from safetensors.torch import load_file

        raw_sd = load_file(weights_path, device="cpu")
        bb_sd = {}
        for k, v in raw_sd.items():
            if k.startswith("backbone."):
                bb_sd[k[len("backbone.") :]] = v
        assert bb_sd, f"No `backbone.*` keys found in {weights_path}!"
        missing, unexpected = self.backbone.load_state_dict(bb_sd, strict=True)
        assert not missing and not unexpected, f"Haruka backbone mismatch: missing={missing}, unexpected={unexpected}"

    def forward(self, img_rgb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img_rgb: `[B, 3, H, W]` uint8 (`0..255`) or float (`0..1`) RGB tensor.
                     Automatically letterbox-pads to `448x448` on a white canvas on GPU
                     if `(H, W) != (448, 448)` (100x faster than CPU PIL resize!).
        Returns:
            feats: `[B, 1025, 768]` (CLS + 32x32 spatial patch tokens).
        """
        with torch.no_grad():
            x = img_rgb.float()
            if img_rgb.dtype == torch.uint8:
                x = x / 255.0
            b, c, h, w = x.shape
            if h != 448 or w != 448:
                scale = min(448.0 / w, 448.0 / h)
                nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
                resized = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
                if nh == 448 and nw == 448:
                    x = resized
                else:
                    canvas = torch.ones((b, c, 448, 448), device=x.device, dtype=x.dtype)
                    top = (448 - nh) // 2
                    left = (448 - nw) // 2
                    canvas[:, :, top : top + nh, left : left + nw] = resized
                    x = canvas
            x = (x - self.mean.to(x.device, x.dtype)) / self.std.to(x.device, x.dtype)

        with torch.set_grad_enabled(self.trainable and torch.is_grad_enabled()):
            target_dtype = next(self.backbone.parameters()).dtype
            feats = self.backbone(x.to(dtype=target_dtype))
            if feats.ndim == 4:
                if feats.shape[1] == self.embed_dim:
                    feats = feats.flatten(2).transpose(1, 2)
                else:
                    feats = feats.flatten(1, 2)
        return feats


class _ResamplerBlock(nn.Module):
    """Cross-attention to Haruka spatial tokens + CAUSAL self-attention across ordered queries + FFN."""

    def __init__(self, dim: int, kv_dim: int, num_heads: int = 8, mlp_ratio: float = 4.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim

        # Cross-attention: queries (32) -> Haruka features (1025)
        self.x_norm_q = nn.LayerNorm(dim)
        self.x_norm_kv = nn.LayerNorm(kv_dim)
        self.x_q = nn.Linear(dim, dim, bias=False)
        self.x_kv = nn.Linear(kv_dim, dim * 2, bias=False)
        self.x_out = nn.Linear(dim, dim)

        # Causal self-attention across the 32 queries (enforces coarse-to-fine incremental encoding)
        self.s_norm = nn.LayerNorm(dim)
        self.s_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.s_out = nn.Linear(dim, dim)

        # SwiGLU-style / GELU FFN
        hid = int(dim * mlp_ratio)
        self.m_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hid),
            nn.GELU(),
            nn.Linear(hid, dim),
        )

    def forward(self, q_toks: torch.Tensor, kv_feats: torch.Tensor) -> torch.Tensor:
        b, nq, d = q_toks.shape
        nk = kv_feats.shape[1]
        h, hd = self.num_heads, self.head_dim

        # 1. Cross-attention to Haruka spatial tokens
        q = self.x_q(self.x_norm_q(q_toks)).view(b, nq, h, hd).transpose(1, 2)
        k, v = self.x_kv(self.x_norm_kv(kv_feats)).chunk(2, dim=-1)
        k = k.view(b, nk, h, hd).transpose(1, 2)
        v = v.view(b, nk, h, hd).transpose(1, 2)
        x_attn = F.scaled_dot_product_attention(q, k, v)
        q_toks = q_toks + self.x_out(x_attn.transpose(1, 2).reshape(b, nq, d))

        # 2. Causal self-attention among queries
        sq, sk, sv = self.s_qkv(self.s_norm(q_toks)).chunk(3, dim=-1)
        sq = sq.view(b, nq, h, hd).transpose(1, 2)
        sk = sk.view(b, nq, h, hd).transpose(1, 2)
        sv = sv.view(b, nq, h, hd).transpose(1, 2)
        s_attn = F.scaled_dot_product_attention(sq, sk, sv, is_causal=True)
        q_toks = q_toks + self.s_out(s_attn.transpose(1, 2).reshape(b, nq, d))

        # 3. FFN
        q_toks = q_toks + self.mlp(self.m_norm(q_toks))
        return q_toks


class _PostMaskBlock(nn.Module):
    """Lightweight Transformer block formatting the 32 (partially masked) tokens into Qwen3 ctx space."""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 2.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hid),
            nn.GELU(),
            nn.Linear(hid, dim),
        )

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


class PromptResidualTokenizer(nn.Module):
    """
    Encodes Haruka EVA02 spatial features `[B, 1025, 768]` into `num_tokens` (32) ordered
    `bits_per_token`-bit (12-bit) binary `{0, 1}` residual codes, applies structured
    left-to-right prefix masking (`k in [0..num_tokens]`), and projects into `ctx_dim` (1024)
    tokens to concatenate directly with Qwen3 text embeddings for a frozen `XUDiT` backbone.
    """

    def __init__(
        self,
        in_dim: int = 768,
        ctx_dim: int = 1024,
        num_tokens: int = 32,
        bits_per_token: int = 12,
        enc_dim: int = 512,
        enc_layers: int = 2,
        enc_heads: int = 8,
        dec_layers: int = 1,
        logit_clamp: float = 6.0,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.ctx_dim = ctx_dim
        self.num_tokens = num_tokens
        self.bits_per_token = bits_per_token
        self.logit_clamp = logit_clamp

        # 1. Encoder: 32 causal queries attending to Haruka's 32x32 spatial + CLS tokens
        self.queries = nn.Parameter(torch.randn(1, num_tokens, enc_dim) * 0.02)
        self.enc_blocks = nn.ModuleList(
            [_ResamplerBlock(enc_dim, in_dim, num_heads=enc_heads) for _ in range(enc_layers)]
        )
        self.bit_head = nn.Sequential(
            nn.LayerNorm(enc_dim),
            nn.Linear(enc_dim, bits_per_token, bias=False),
        )

        # 2. Per-token binary code decoder (zero cross-token mixing before masking!)
        self.code_to_tok = nn.Sequential(
            nn.Linear(bits_per_token, enc_dim),
            nn.GELU(),
            nn.Linear(enc_dim, ctx_dim),
        )
        # Learnable [MASK] token (replaces right-masked slots k..31) & per-slot positional emb
        self.mask_token = nn.Parameter(torch.zeros(1, 1, ctx_dim))
        self.tok_pos_emb = nn.Parameter(torch.randn(1, num_tokens, ctx_dim) * 0.02)

        # 3. Post-mask formatter into Qwen3 ctx manifold (runs ONLY after bits[k:] are erased!)
        self.dec_blocks = nn.ModuleList(
            [_PostMaskBlock(ctx_dim, num_heads=8, mlp_ratio=2.0) for _ in range(dec_layers)]
        )
        self.out_norm = nn.LayerNorm(ctx_dim)
        # Neutral baseline token (initialized from Qwen3 <pad> embedding) + residual scale
        self.base_ctx_token = nn.Parameter(torch.zeros(1, 1, ctx_dim))
        self.out_scale = nn.Parameter(torch.full((ctx_dim,), 0.3))

    @torch.no_grad()
    def init_neutral_token_from_qwen(self, qwen_pad_vec: torch.Tensor):
        """Initialize `base_ctx_token` and `mask_token` from Qwen3's <pad> hidden state."""
        v = qwen_pad_vec.detach().float().view(1, 1, self.ctx_dim)
        self.base_ctx_token.copy_(v.to(self.base_ctx_token.dtype))
        self.mask_token.copy_(v.to(self.mask_token.dtype))

    def encode_bits(
        self, haruka_feats: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            haruka_feats: `[B, N, 768]` from frozen `HarukaSpatialExtractor`.
        Returns:
            bits_ste : `[B, 32, 12]` exact `{0, 1}` in forward with STE gradient.
            probs    : `[B, 32, 12]` soft probabilities in `(0, 1)`.
            logits   : `[B, 32, 12]` bounded pre-sigmoid logits.
        """
        b = haruka_feats.size(0)
        q = self.queries.expand(b, -1, -1).to(haruka_feats.dtype)
        for blk in self.enc_blocks:
            q = blk(q, haruka_feats)
        logits = self.bit_head(q)
        if self.logit_clamp > 0:
            logits = self.logit_clamp * torch.tanh(logits / self.logit_clamp)
        probs = torch.sigmoid(logits)
        bits_hard = (logits > 0).to(logits.dtype)
        bits_ste = bits_hard + (probs - probs.detach())
        return bits_ste, probs, logits

    def decode_masked(
        self, bits_ste: torch.Tensor, keep_k: torch.Tensor
    ) -> torch.Tensor:
        """
        Structured left-to-right prefix masking:
          - Tokens `0 .. keep_k[i]-1` use their binary code `bits_ste[i, j]` (`12` bits).
          - Tokens `keep_k[i] .. 31` are strictly erased and replaced by `mask_token`.
        Args:
            bits_ste: `[B, 32, 12]` binary `{0, 1}` tensor (STE).
            keep_k  : `[B]` int64 in `[0, 32]`.
        Returns:
            res_ctx : `[B, 32, ctx_dim]` ready to concatenate with Qwen3 `ctx`.
        """
        b, n, _ = bits_ste.shape
        pos = torch.arange(n, device=bits_ste.device).unsqueeze(0)  # [1, 32]
        keep_mask = (pos < keep_k.unsqueeze(1)).unsqueeze(-1).to(bits_ste.dtype)  # [B, 32, 1]

        # Decode each token independently BEFORE masking => 0.0 leakage from masked bits!
        tok_code = self.code_to_tok(bits_ste)  # [B, 32, ctx_dim]
        toks = keep_mask * tok_code + (1.0 - keep_mask) * self.mask_token.to(tok_code.dtype)
        toks = toks + self.tok_pos_emb.to(toks.dtype)

        for blk in self.dec_blocks:
            toks = blk(toks)
        toks = self.out_norm(toks)
        return self.base_ctx_token.to(toks.dtype) + self.out_scale.to(toks.dtype) * toks

    def sample_prefix_lengths(
        self,
        batch_size: int,
        device: torch.device,
        p_zero: float = 0.15,
        p_full: float = 0.15,
    ) -> torch.Tensor:
        """Sample left-to-right prefix length k in [0..num_tokens] per sample."""
        u = torch.rand(batch_size, device=device)
        k_rand = torch.randint(1, self.num_tokens, (batch_size,), device=device)
        k = torch.where(u < p_zero, torch.zeros_like(k_rand), k_rand)
        k = torch.where(u >= (1.0 - p_full), torch.full_like(k_rand, self.num_tokens), k)
        return k

    @staticmethod
    def bit_balance_loss(probs: torch.Tensor) -> torch.Tensor:
        """
        Prevents constant/dead bits across the batch:
          1. Marginal 50/50 balance: `(mean_b(p) - 0.5)^2`
          2. Per-bit batch-variation hinge: `relu(0.25 - std_b(p))` (turns off to 0 once every
             bit varies meaningfully across images in the batch!).
        """
        p_f = probs.float()
        mean_per_bit = p_f.mean(dim=0)  # [32, 12]
        bal = ((mean_per_bit - 0.5) ** 2).mean()
        if p_f.size(0) > 1:
            std_per_bit = p_f.std(dim=0, unbiased=False)
            var_hinge = F.relu(0.25 - std_per_bit).mean()
            return bal + var_hinge
        return bal

    def forward(
        self,
        haruka_feats: torch.Tensor,
        keep_k: torch.Tensor | None = None,
        p_zero: float = 0.15,
        p_full: float = 0.15,
    ) -> dict[str, torch.Tensor]:
        bits_ste, probs, logits = self.encode_bits(haruka_feats)
        if keep_k is None:
            keep_k = self.sample_prefix_lengths(
                haruka_feats.size(0), haruka_feats.device, p_zero=p_zero, p_full=p_full
            )
        res_ctx = self.decode_masked(bits_ste, keep_k)
        bal_loss = self.bit_balance_loss(probs)
        return {
            "res_ctx": res_ctx,
            "bits": bits_ste,
            "probs": probs,
            "logits": logits,
            "keep_k": keep_k,
            "balance_loss": bal_loss,
        }
