"""
Cross-Space Distillation Bridge (arXiv:2606.32020): EQ-SDXL 4ch <-> Anima Wan 16ch.

Implements the lightweight `Bridge` interface from Cross-Space Distillation:
  - Spatial Prior: Frozen EQ-SDXL-VAE Decoder (`[B, 4, H/8, W/8]` -> RGB `[B, 3, H, W]`,
    optionally gradient-checkpointed during Stage 2 DMD2 backprop).
  - Compact Learnable Projector (~5.2M params):
      1. Multi-scale 8x Conv3x3+ResBlock stem downsampling decoded RGB `[B, 3, H, W]` -> `[B, 192, H/8, W/8]`.
      2. Direct 4ch latent skip branch `Conv3x3(4 -> 64)` -> `[B, 64, H/8, W/8]`.
      3. Fusion + 4 dilated Residual + Squeeze-Excitation blocks (`[B, 256, H/8, W/8]`)
         -> `Conv3x3(256 -> 16)` predicting normalized Anima Wan 16ch latents `[B, 16, H/8, W/8]`.

Works at ANY resolution & aspect ratio (pure 2D convs) and stores both VAEs' exact
normalization statistics as buffers so Stage 2 DMD2 loads it self-contained.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class _SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class _ResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1, groups: int = 16, use_se: bool = True):
        super().__init__()
        g = min(groups, channels)
        while channels % g != 0:
            g -= 1
        self.norm1 = nn.GroupNorm(g, channels, eps=1e-6)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(g, channels, eps=1e-6)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.se = _SEBlock(channels) if use_se else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + self.se(h)


class _DownStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.down = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1)
        self.res = _ResBlock(out_ch, dilation=1, use_se=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.down(x))


class EQSDXLToAnimaBridge(nn.Module):
    """
    Learnable projector mapping `(z_eqsdxl_norm [B,4,H/8,W/8], decoded_rgb [B,3,H,W])`
    into normalized Anima Wan 16ch latent space `[B, 16, H/8, W/8]`.

    In Stage 1 (Bridge training), `decoded_rgb` can be computed under `torch.no_grad()`
    from the frozen EQ-SDXL decoder (super fast, low VRAM).
    In Stage 2 (Cross-Space DMD2), pass `eq_vae` to `forward_with_vae(z_eq, eq_vae, grad_ckpt=True)`
    so gradients flow cleanly through both the projector AND the frozen EQ-SDXL decoder back into HDM-340M!
    """

    def __init__(
        self,
        in_latent_ch: int = 4,
        out_latent_ch: int = 16,
        rgb_ch: int = 192,
        lat_ch: int = 64,
        num_res_blocks: int = 4,
        dilations: tuple[int, ...] = (1, 2, 2, 1),
    ):
        super().__init__()
        self.in_latent_ch = in_latent_ch
        self.out_latent_ch = out_latent_ch

        # 8x downsample stem on decoded RGB `[-1, 1]` `[B, 3, H, W]` -> `[B, rgb_ch, H/8, W/8]`
        self.rgb_stem = nn.Sequential(
            _DownStage(3, 48),        # H/2
            _DownStage(48, 96),       # H/4
            _DownStage(96, rgb_ch),   # H/8
        )

        # Direct 4ch latent skip branch `[B, 4, H/8, W/8]` -> `[B, lat_ch, H/8, W/8]`
        self.lat_stem = nn.Sequential(
            nn.Conv2d(in_latent_ch, lat_ch, kernel_size=3, padding=1),
            _ResBlock(lat_ch, dilation=1, use_se=False),
        )

        mid_ch = rgb_ch + lat_ch
        blocks = []
        for i in range(num_res_blocks):
            d = dilations[i % len(dilations)]
            blocks.append(_ResBlock(mid_ch, dilation=d, use_se=True))
        self.body = nn.Sequential(*blocks)

        g = min(16, mid_ch)
        while mid_ch % g != 0:
            g -= 1
        self.out_norm = nn.GroupNorm(g, mid_ch, eps=1e-6)
        self.out_conv = nn.Conv2d(mid_ch, out_latent_ch, kernel_size=3, padding=1)
        nn.init.normal_(self.out_conv.weight, std=0.02)
        nn.init.zeros_(self.out_conv.bias)

        # Saved VAE normalization buffers for self-contained Stage 2 loading
        self.register_buffer("eq_mean", torch.zeros(1, in_latent_ch, 1, 1))
        self.register_buffer("eq_std", torch.ones(1, in_latent_ch, 1, 1))
        self.register_buffer("wan_mean", torch.zeros(1, out_latent_ch, 1, 1, 1))
        self.register_buffer("wan_std", torch.ones(1, out_latent_ch, 1, 1, 1))

    def set_stats(
        self,
        eq_mean: torch.Tensor,
        eq_std: torch.Tensor,
        wan_mean: torch.Tensor,
        wan_std: torch.Tensor,
    ):
        self.eq_mean.copy_(eq_mean.view(1, self.in_latent_ch, 1, 1).to(self.eq_mean.device, self.eq_mean.dtype))
        self.eq_std.copy_(eq_std.view(1, self.in_latent_ch, 1, 1).to(self.eq_std.device, self.eq_std.dtype))
        self.wan_mean.copy_(wan_mean.view(1, self.out_latent_ch, 1, 1, 1).to(self.wan_mean.device, self.wan_mean.dtype))
        self.wan_std.copy_(wan_std.view(1, self.out_latent_ch, 1, 1, 1).to(self.wan_std.device, self.wan_std.dtype))

    def forward(self, z_eq_norm: torch.Tensor, decoded_rgb_m11: torch.Tensor) -> torch.Tensor:
        """
        Map normalized EQ-SDXL latent `[B, 4, H/8, W/8]` + decoded RGB `[-1, 1]` `[B, 3, H, W]`
        -> normalized Anima Wan 16ch latent `[B, 16, H/8, W/8]`.
        """
        h_rgb = self.rgb_stem(decoded_rgb_m11)
        h_lat = self.lat_stem(z_eq_norm)
        h = torch.cat([h_rgb, h_lat], dim=1)
        h = self.body(h)
        return self.out_conv(F.silu(self.out_norm(h)))

    def forward_with_vae(
        self,
        z_eq_norm: torch.Tensor,
        eq_vae: nn.Module,
        grad_ckpt: bool = True,
    ) -> torch.Tensor:
        """
        End-to-end differentiable bridge for Stage 2 Cross-Space DMD2:
          `z_eq_norm` -> frozen `eq_vae.decode` (with optional grad checkpointing) -> `self.forward`.
        """
        def _decode_fn(z_in: torch.Tensor) -> torch.Tensor:
            z_raw = (z_in.float() * self.eq_std.float() + self.eq_mean.float()).to(eq_vae.dtype)
            return eq_vae.decode(z_raw).sample.clamp(-1.0, 1.0).to(z_in.dtype)

        if grad_ckpt and z_eq_norm.requires_grad:
            rgb_m11 = checkpoint(_decode_fn, z_eq_norm, use_reentrant=False)
        else:
            rgb_m11 = _decode_fn(z_eq_norm)
        return self.forward(z_eq_norm, rgb_m11)
