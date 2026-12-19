"""
R3GAN2-L (arXiv:2612.25388) adapted for text-to-image on FLUX.2 32x32x32 latents:
  - Exact ImageNet-L Generator & Discriminator (~131M params each):
      WidthPerStage = [1536, 1536, 1536], 4 MP-FFN blocks/stage, FFNWidthRatio=2,
      ChannelsPerConvolutionGroup=32, KernelSize=3, ResamplingFilter=[1, 2, 1], NoiseDim=64
  - 4-block bidirectional Transformer TextCLSEncoder (3072 -> 1024 -> CLS):
      Separate encoders for G (projects CLS -> 64) and D (projects CLS -> 1536).
  - Pure-PyTorch BF16/FP32 + analytical explicit discriminator VJP for fast R1/R2 on AMD ROCm
    (no NVIDIA CUTLASS required).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. R3GAN2 Magnitude-Preserving Primitives (pure PyTorch)
# ---------------------------------------------------------------------------
def mp_normalize(x: torch.Tensor, dims=None, eps: float = 1e-4) -> torch.Tensor:
    if dims is None:
        dims = list(range(1, x.ndim))
    norm = torch.linalg.vector_norm(x, dim=dims, keepdim=True, dtype=torch.float32)
    norm = torch.add(eps, norm, alpha=math.sqrt(norm.numel() / x.numel()))
    return x / norm.to(x.dtype)


class MPLeakyReLU(nn.Module):
    def __init__(self, alpha: float = 0.2):
        super().__init__()
        self.alpha = float(alpha)
        self.gain = 1.0 / math.sqrt(((1.0 + alpha ** 2) - (1.0 - alpha) ** 2 / math.pi) / 2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gain * torch.where(torch.signbit(x), self.alpha * x, x)

    def grad_scale(self, x: torch.Tensor) -> torch.Tensor:
        return self.gain * torch.where(torch.signbit(x), self.alpha, 1.0).to(x.dtype)


class BoundedParameter(nn.Module):
    def __init__(self, dim: int, bound: float = 1.0):
        super().__init__()
        self.value = nn.Parameter(torch.zeros(dim))
        self.bound = float(bound)

    def forward(self) -> torch.Tensor:
        return self.bound * torch.tanh(self.value / self.bound)


class NormalizedWeight(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int, kernel_size: tuple[int, ...], centered: bool):
        super().__init__()
        self.centered = centered
        self.weight = nn.Parameter(torch.randn(out_ch, in_ch // groups, *kernel_size))

    def evaluate(self, w: torch.Tensor) -> torch.Tensor:
        w_f = w.float()
        if self.centered:
            w_f = w_f - w_f.mean(dim=list(range(1, w_f.ndim)), keepdim=True)
        return mp_normalize(w_f)

    def forward(self) -> torch.Tensor:
        return self.evaluate(self.weight)

    @torch.no_grad()
    def normalize_weight(self):
        self.weight.copy_(self.evaluate(self.weight.detach()).to(self.weight.dtype))


class WNConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int, padding: bool, kernel_size: tuple[int, ...], centered: bool):
        super().__init__()
        self.groups = groups
        self.padding = padding
        self.weight = NormalizedWeight(in_ch, out_ch, groups, kernel_size, centered)

    def effective_weight(self, gain=1.0, dtype=None) -> torch.Tensor:
        w = self.weight()
        scale = gain / math.sqrt(w[0].numel())
        if isinstance(scale, torch.Tensor):
            scale = scale.to(w.dtype)
        w = w * scale
        return w.to(dtype) if dtype is not None else w

    def forward(self, x: torch.Tensor, gain=1.0) -> torch.Tensor:
        w = self.effective_weight(gain=gain, dtype=x.dtype)
        if w.ndim == 2:
            return F.linear(x, w)
        pad = (w.shape[-1] // 2,) if self.padding else 0
        return F.conv2d(x, w, padding=pad, groups=self.groups)


def MPConv(in_ch: int, out_ch: int, k: int, groups: int = 1, centered: bool = False) -> WNConv:
    return WNConv(in_ch, out_ch, groups, True, (k, k), centered)


def MPLinear(in_dim: int, out_dim: int, centered: bool = False) -> WNConv:
    return WNConv(in_dim, out_dim, 1, False, (), centered)


class BiasedPWConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, centered: bool = False):
        super().__init__()
        self.weight = NormalizedWeight(in_ch + 1, out_ch, 1, (1, 1), centered)

    def effective_wb(self, gain=1.0, dtype=None):
        w = self.weight()
        w = w / math.sqrt(w[0].numel())
        b = w[:, -1, 0, 0]
        w = w[:, :-1, :, :] * (gain.to(w.dtype) if isinstance(gain, torch.Tensor) else gain)
        if dtype is not None:
            w = w.to(dtype)
            b = b.to(dtype)
        return w, b

    def forward(self, x: torch.Tensor, gain=1.0) -> torch.Tensor:
        w, b = self.effective_wb(gain=gain, dtype=x.dtype)
        return F.conv2d(x, w, b)


class BiasedPWConvNoise(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, centered: bool = False):
        super().__init__()
        self.weight = NormalizedWeight(in_ch + 2, out_ch, 1, (1, 1), centered)

    def forward(self, x: torch.Tensor, gain=1.0) -> torch.Tensor:
        w = self.weight()
        w = w / math.sqrt(w[0].numel())
        b = w[:, -1, 0, 0].to(x.dtype)
        s = w[:, -2, 0, 0].to(x.dtype)
        w = (w[:, :-2, :, :] * (gain.to(w.dtype) if isinstance(gain, torch.Tensor) else gain)).to(x.dtype)
        n = torch.randn((x.shape[0], 1, x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype)
        return F.conv2d(x, w, b) + n * s.view(1, -1, 1, 1)


class GenerativeBasis(nn.Module):
    def __init__(self, out_ch: int, ch_per_group: int):
        super().__init__()
        self.basis = NormalizedWeight(out_ch, out_ch, out_ch // ch_per_group, (4, 4), True)
        self.ch_per_group = ch_per_group

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.basis().to(x.dtype)
        x = x.view(x.shape[0], -1, self.ch_per_group)
        w = w.view(x.shape[1], -1, *w.shape[1:]) / math.sqrt(x.shape[-1])
        x = torch.einsum("ngc,gochw->ngohw", x, w).contiguous()
        return x.view(x.shape[0], -1, *x.shape[3:])


class DiscriminativeBasis(nn.Module):
    def __init__(self, in_ch: int, ch_per_group: int):
        super().__init__()
        self.basis = WNConv(in_ch, in_ch, in_ch // ch_per_group, False, (4, 4), True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.basis(x).flatten(1)


# ---------------------------------------------------------------------------
# 2. Resamplers (exact binomial Nyquist-null filter)
# ---------------------------------------------------------------------------
def _make_lowpass(weights: list[int], inplace: bool) -> torch.Tensor:
    k = torch.tensor(weights, dtype=torch.float32)
    if not inplace:
        k = F.pad(k, (1, 0)) + F.pad(k, (0, 1))
    k = k.view(-1, 1) * k.view(1, -1)
    return k / k.sum()


class InterpolativeUpsampler(nn.Module):
    def __init__(self, flt: list[int]):
        super().__init__()
        self.register_buffer("kernel", _make_lowpass(flt, inplace=False))
        self.radius = len(flt) // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        k = (4.0 * self.kernel.flip([0, 1])).view(1, 1, *self.kernel.shape).expand(c, 1, -1, -1).to(x.dtype)
        return F.conv_transpose2d(x, k, stride=2, padding=self.radius, groups=c)


class InterpolativeDownsampler(nn.Module):
    def __init__(self, flt: list[int]):
        super().__init__()
        self.register_buffer("kernel", _make_lowpass(flt, inplace=False))
        self.radius = len(flt) // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        k = self.kernel.view(1, 1, *self.kernel.shape).expand(c, 1, -1, -1).to(x.dtype)
        return F.conv2d(x, k, stride=2, padding=self.radius, groups=c)

    def vjp(self, v: torch.Tensor) -> torch.Tensor:
        c = v.shape[1]
        k = self.kernel.view(1, 1, *self.kernel.shape).expand(c, 1, -1, -1).to(v.dtype)
        # Transpose of strided conv2d(stride=2, padding=radius) for even H, W
        return F.conv_transpose2d(v, k, stride=2, padding=self.radius, output_padding=0, groups=c)


# ---------------------------------------------------------------------------
# 3. 4-Block Bidirectional Transformer Text -> CLS Encoder
# ---------------------------------------------------------------------------
class _TextBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 2.667):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        hidden = int(round(dim * mlp_ratio / 64.0)) * 64

        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.proj = nn.Linear(dim, dim, bias=False)

        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        b, s, d = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(b, s, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q = self.q_norm(q)
        k = self.k_norm(k)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        x = x + self.proj(attn.transpose(1, 2).reshape(b, s, d))

        g, u = self.gate_up(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.down(F.silu(g) * u)
        return x


class TextCLSEncoder(nn.Module):
    """Encodes [B, T_txt, text_in_dim] Qwen3 features -> MP-normalized CLS -> R3GAN2 cond [B, out_dim]."""

    def __init__(self, text_in_dim: int = 3072, dim: int = 1024, depth: int = 4, num_heads: int = 16, out_dim: int = 64):
        super().__init__()
        self.in_proj = nn.Linear(text_in_dim, dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.blocks = nn.ModuleList([_TextBlock(dim, num_heads) for _ in range(depth)])
        self.out_norm = nn.RMSNorm(dim, eps=1e-6)
        self.out_proj = MPLinear(dim, out_dim, centered=True)

    def forward(self, ctx: torch.Tensor, text_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, _ = ctx.shape
        x = self.in_proj(ctx)
        cls = self.cls_token.expand(b, 1, -1).to(x.dtype)
        x = torch.cat([cls, x], dim=1)  # [B, 1+T, D]

        attn_mask = None
        if text_mask is not None:
            cls_mask = torch.ones((b, 1), device=text_mask.device, dtype=torch.bool)
            keep = torch.cat([cls_mask, text_mask.bool()], dim=1)  # [B, 1+T]
            attn_mask = keep[:, None, None, :]  # broadcast [B, 1, 1, 1+T]

        for blk in self.blocks:
            x = blk(x, attn_mask)
        cls_out = self.out_norm(x[:, 0]).float()
        cls_out = mp_normalize(cls_out, dims=[1])
        return self.out_proj(cls_out.to(x.dtype))


# ---------------------------------------------------------------------------
# 4. R3GAN2-L Blocks, Generator & Discriminator (with Pure-PyTorch Explicit VJP)
# ---------------------------------------------------------------------------
@dataclass
class R3GAN2LConfig:
    widths: tuple[int, ...] = (1536, 1536, 1536)
    blocks_per_stage: tuple[int, ...] = (4, 4, 4)
    ffn_ratio: int = 2
    ch_per_group: int = 32
    kernel_size: int = 3
    noise_dim: int = 64
    latent_channels: int = 32
    text_in_dim: int = 3072
    text_dim: int = 1024
    text_depth: int = 4
    text_heads: int = 16


class R3GAN2FFN(nn.Module):
    def __init__(self, first_conv_cls, ch: int, hidden: int, ch_per_group: int, k: int):
        super().__init__()
        self.l1 = first_conv_cls(ch, hidden, centered=True)
        self.l2 = MPConv(hidden, hidden, k=k, groups=hidden // ch_per_group, centered=True)
        self.l3 = MPConv(hidden, ch, k=1, centered=True)
        self.act = MPLeakyReLU()
        self.k = k
        self.groups = hidden // ch_per_group

    def forward(self, x: torch.Tensor, in_gain: torch.Tensor, res_gain: torch.Tensor) -> torch.Tensor:
        y = self.l1(x, gain=in_gain.view(1, -1, 1, 1))
        y = self.l2(self.act(y))
        y = self.l3(self.act(y), gain=res_gain.view(-1, 1, 1, 1))
        return x + y

    def forward_with_cache(self, x: torch.Tensor, in_gain: torch.Tensor, res_gain: torch.Tensor):
        w1, b1 = self.l1.effective_wb(gain=in_gain.view(1, -1, 1, 1), dtype=x.dtype)
        y1 = F.conv2d(x, w1, b1)
        a1 = self.act(y1)
        w2 = self.l2.effective_weight(dtype=x.dtype)
        y2 = F.conv2d(a1, w2, padding=self.k // 2, groups=self.groups)
        a2 = self.act(y2)
        w3 = self.l3.effective_weight(gain=res_gain.view(-1, 1, 1, 1), dtype=x.dtype)
        y3 = F.conv2d(a2, w3)
        cache = (w1, w2, w3, y1, y2)
        return x + y3, cache

    def explicit_vjp(self, v: torch.Tensor, cache) -> torch.Tensor:
        w1, w2, w3, y1, y2 = cache
        dv = F.conv_transpose2d(v, w3)
        dv = dv * self.act.grad_scale(y2)
        dv = F.conv_transpose2d(dv, w2, padding=self.k // 2, groups=self.groups)
        dv = dv * self.act.grad_scale(y1)
        dv = F.conv_transpose2d(dv, w1)
        return v + dv


class ResidualGroup(nn.Module):
    def __init__(self, first_conv_cls, ch: int, n_blocks: int, ffn_ratio: int, ch_per_group: int, k: int):
        super().__init__()
        hidden = ch * ffn_ratio
        self.layers = nn.ModuleList([R3GAN2FFN(first_conv_cls, ch, hidden, ch_per_group, k) for _ in range(n_blocks)])
        self.alphas = nn.ModuleList([BoundedParameter(ch) for _ in range(n_blocks)])

    def forward(self, x: torch.Tensor):
        acc_var = torch.ones([], device=x.device, dtype=torch.float32)
        for alpha_m, layer in zip(self.alphas, self.layers):
            alpha = alpha_m()
            x = layer(x, torch.rsqrt(acc_var), alpha)
            acc_var = acc_var + alpha * alpha
        return x, acc_var

    def forward_with_cache(self, x: torch.Tensor):
        acc_var = torch.ones([], device=x.device, dtype=torch.float32)
        caches = []
        for alpha_m, layer in zip(self.alphas, self.layers):
            alpha = alpha_m()
            x, c = layer.forward_with_cache(x, torch.rsqrt(acc_var), alpha)
            caches.append((layer, c))
            acc_var = acc_var + alpha * alpha
        return x, acc_var, caches

    def explicit_vjp(self, v: torch.Tensor, caches) -> torch.Tensor:
        for layer, c in reversed(caches):
            v = layer.explicit_vjp(v, c)
        return v


class R3GAN2LGenerator(nn.Module):
    def __init__(self, cfg: R3GAN2LConfig):
        super().__init__()
        self.cfg = cfg
        flt = [1, 2, 1]
        self.text_enc = TextCLSEncoder(
            text_in_dim=cfg.text_in_dim,
            dim=cfg.text_dim,
            depth=cfg.text_depth,
            num_heads=cfg.text_heads,
            out_dim=cfg.noise_dim,
        )
        # GenerativeHead: [z, cls_g, 1] -> 4x4 basis -> 8x8 upsample
        in_d = cfg.noise_dim * 2 + 1
        w0 = cfg.widths[0]
        self.head_l1 = MPLinear(in_d, w0 * cfg.ffn_ratio, centered=True)
        self.head_l2 = GenerativeBasis(w0 * cfg.ffn_ratio, cfg.ch_per_group)
        self.head_l3 = MPConv(w0 * cfg.ffn_ratio, w0, k=1, centered=True)
        self.head_act = MPLeakyReLU()
        self.head_up = InterpolativeUpsampler(flt)

        self.groups = nn.ModuleList([
            ResidualGroup(BiasedPWConvNoise, w, nb, cfg.ffn_ratio, cfg.ch_per_group, cfg.kernel_size)
            for w, nb in zip(cfg.widths, cfg.blocks_per_stage)
        ])
        self.ups = nn.ModuleList([InterpolativeUpsampler(flt) for _ in range(len(cfg.widths) - 1)])
        self.out_conv = MPConv(cfg.widths[-1], cfg.latent_channels, k=1)
        self.out_gain = nn.Parameter(torch.ones([]))

    def forward(self, z: torch.Tensor, ctx: torch.Tensor, text_mask: torch.Tensor | None = None) -> torch.Tensor:
        y = self.text_enc(ctx, text_mask)
        inp = torch.cat([z.to(y.dtype), y, torch.ones_like(z[:, :1], dtype=y.dtype)], dim=1)
        x = self.head_l1(inp)
        x = self.head_l2(self.head_act(x))
        x = self.head_l3(self.head_act(x))
        x = self.head_up(x.contiguous())

        for grp, up in zip(self.groups[:-1], self.ups):
            x, acc_var = grp(x)
            x = up(x * torch.rsqrt(acc_var).to(x.dtype).view(1, -1, 1, 1))
        x, acc_var = self.groups[-1](x)
        return self.out_conv(x, gain=self.out_gain * torch.rsqrt(acc_var).view(1, -1, 1, 1))

    @torch.no_grad()
    def normalize_weights(self):
        for m in self.modules():
            if isinstance(m, NormalizedWeight):
                m.normalize_weight()


class R3GAN2LDiscriminator(nn.Module):
    def __init__(self, cfg: R3GAN2LConfig):
        super().__init__()
        self.cfg = cfg
        flt = [1, 2, 1]
        d_cond = cfg.widths[-1]
        self.text_enc = TextCLSEncoder(
            text_in_dim=cfg.text_in_dim,
            dim=cfg.text_dim,
            depth=cfg.text_depth,
            num_heads=cfg.text_heads,
            out_dim=d_cond,
        )
        self.in_conv = MPConv(cfg.latent_channels, cfg.widths[0], k=1)
        self.groups = nn.ModuleList([
            ResidualGroup(BiasedPWConv, w, nb, cfg.ffn_ratio, cfg.ch_per_group, cfg.kernel_size)
            for w, nb in zip(reversed(cfg.widths), reversed(cfg.blocks_per_stage))
        ])
        self.downs = nn.ModuleList([InterpolativeDownsampler(flt) for _ in range(len(cfg.widths) - 1)])

        wl = cfg.widths[-1]
        self.head_down = InterpolativeDownsampler(flt)
        self.head_l1 = BiasedPWConv(wl, wl * cfg.ffn_ratio, centered=True)
        self.head_l2 = DiscriminativeBasis(wl * cfg.ffn_ratio, cfg.ch_per_group)
        self.head_l3 = MPLinear(wl * cfg.ffn_ratio, d_cond, centered=True)
        self.head_act = MPLeakyReLU()
        self.d_cond_scale = 1.0 / math.sqrt(d_cond)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, text_mask: torch.Tensor | None = None) -> torch.Tensor:
        y = self.text_enc(ctx, text_mask)
        x = self.in_conv(x.contiguous())
        for grp, dn in zip(self.groups[:-1], self.downs):
            x, acc_var = grp(x)
            x = dn(x * torch.rsqrt(acc_var).to(x.dtype).view(1, -1, 1, 1))
        x, acc_var = self.groups[-1](x)

        h = self.head_l1(self.head_down(x).contiguous(), gain=torch.rsqrt(acc_var).view(1, -1, 1, 1))
        h = self.head_l2(self.head_act(h))
        h = self.head_l3(self.head_act(h))
        return (h * y).sum(dim=1) * self.d_cond_scale

    def forward_with_explicit_vjp(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        return_gp: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Computes logits and exact analytical R1/R2 gradient norm^2 = ||d(logit)/dx||_2^2
        WITHOUT torch.autograd.grad(..., create_graph=True)!
        Note: y is the precomputed text embedding [B, d_cond] (shared between real/fake forward).
        """
        x_cl = x.contiguous()
        w_in = self.in_conv.effective_weight(dtype=x_cl.dtype)
        h = F.conv2d(x_cl, w_in)

        group_caches = []
        gains = []
        for grp, dn in zip(self.groups[:-1], self.downs):
            h, acc_var, gc = grp.forward_with_cache(h)
            g = torch.rsqrt(acc_var).to(h.dtype).view(1, -1, 1, 1)
            gains.append((dn, g))
            group_caches.append(gc)
            h = dn(h * g)
        h, acc_var, last_gc = self.groups[-1].forward_with_cache(h)
        last_gain = torch.rsqrt(acc_var).to(h.dtype).view(1, -1, 1, 1)
        group_caches.append(last_gc)

        hd = self.head_down(h).contiguous()
        wh1, bh1 = self.head_l1.effective_wb(gain=last_gain, dtype=h.dtype)
        y1 = F.conv2d(hd, wh1, bh1)
        a1 = self.head_act(y1)

        wh2 = self.head_l2.basis.effective_weight(dtype=h.dtype)
        y2 = F.conv2d(a1, wh2, groups=self.head_l2.basis.groups).flatten(1)
        a2 = self.head_act(y2)

        wh3 = self.head_l3.effective_weight(dtype=h.dtype)
        h_out = F.linear(a2, wh3)
        logits = (h_out * y.to(h_out.dtype)).sum(dim=1) * self.d_cond_scale

        if not return_gp:
            return logits, None

        # Exact VJP from d(logits)/dh_out = y * scale
        v = (y.to(h_out.dtype) * self.d_cond_scale) @ wh3
        v = v * self.head_act.grad_scale(y2)
        v = v.view(a1.shape[0], a1.shape[1], 1, 1)
        v = F.conv_transpose2d(v, wh2, groups=self.head_l2.basis.groups)
        v = v * self.head_act.grad_scale(y1)
        v = F.conv_transpose2d(v, wh1)
        v = self.head_down.vjp(v) * last_gain

        # Walk backward through stages
        for idx in range(len(self.groups) - 1, -1, -1):
            v = self.groups[idx].explicit_vjp(v, group_caches[idx])
            if idx > 0:
                dn, g = gains[idx - 1]
                v = dn.vjp(v) * g

        grad_x = F.conv_transpose2d(v, w_in)
        gp = grad_x.float().square().sum(dim=(1, 2, 3))
        return logits, gp

    @torch.no_grad()
    def normalize_weights(self):
        for m in self.modules():
            if isinstance(m, NormalizedWeight):
                m.normalize_weight()


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
