"""
Tiny Residual CNN Bridge between SDXL / EQ-SDXL latent space (`[B, 4, H/8, W/8]`)
and FLUX.2 latent space (`[B, 32, H/8, W/8]` <-> patchified BN-normalized `[B, 128, H/16, W/16]`).

Default size (`hidden_dim=112, num_blocks=4, dilations=(1, 2, 2, 1)`):
  - `encoder` (`SDXL 4ch -> FLUX.2 32ch`): ~0.97M parameters
  - `decoder` (`FLUX.2 32ch -> SDXL 4ch`): ~0.97M parameters
  - Total: ~1.95M parameters (~3.9 MB in BF16, ~7.8 MB in FP32), works at any resolution/AR!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def patchify_flux2_latents(latents: torch.Tensor) -> torch.Tensor:
    """`[B, 32, H/8, W/8]` -> `[B, 128, H/16, W/16]` (exact Diffusers Flux2Pipeline convention)."""
    b, c, h, w = latents.shape
    latents = latents.view(b, c, h // 2, 2, w // 2, 2)
    latents = latents.permute(0, 1, 3, 5, 2, 4)
    return latents.reshape(b, c * 4, h // 2, w // 2)


def unpatchify_flux2_latents(latents: torch.Tensor) -> torch.Tensor:
    """`[B, 128, H/16, W/16]` -> `[B, 32, H/8, W/8]`."""
    b, c4, h, w = latents.shape
    c = c4 // 4
    latents = latents.view(b, c, 2, 2, h, w)
    latents = latents.permute(0, 1, 4, 2, 5, 3)
    return latents.reshape(b, c, h * 2, w * 2)


class _SEBlock(nn.Module):
    """Lightweight Squeeze-and-Excitation channel gating for cross-channel latent calibration."""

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


class _LatentResBlock(nn.Module):
    """Stride-1 GroupNorm + SiLU + 3x3 (optional dilated) Residual Block with SE gating."""

    def __init__(self, channels: int, dilation: int = 1, groups: int = 8):
        super().__init__()
        g = groups if channels % groups == 0 else 1
        self.norm1 = nn.GroupNorm(g, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(g, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.se = _SEBlock(channels, reduction=4)
        # Small residual scale init keeps deep stacks stable from Step 0
        self.res_scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        h = self.se(h)
        return x + h * self.res_scale


class TinyLatentCNN(nn.Module):
    """
    ~1M-parameter resolution-agnostic CNN translator (`[B, C_in, H/8, W/8] -> [B, C_out, H/8, W/8]`).
    Includes a direct `1x1` linear shortcut so coarse channel/color alignment converges immediately.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_dim: int = 112,
        num_blocks: int = 4,
        dilations: tuple[int, ...] = (1, 2, 2, 1),
        groups: int = 8,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks

        self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.in_conv = nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            [
                _LatentResBlock(hidden_dim, dilation=dilations[i % len(dilations)], groups=groups)
                for i in range(num_blocks)
            ]
        )
        g = groups if hidden_dim % groups == 0 else 1
        self.out_norm = nn.GroupNorm(g, hidden_dim)
        self.out_conv = nn.Conv2d(hidden_dim, out_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_conv(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_conv(F.silu(self.out_norm(h)))
        return self.skip(x) + h


class SDXLToFlux2Bridge(nn.Module):
    """
    Bidirectional tiny CNN bridge (`~1M` encoder + `~1M` decoder):
      - `encoder`: normalized SDXL/EQ-SDXL `[B, 4, H/8, W/8]` -> normalized FLUX.2 `[B, 32, H/8, W/8]`
      - `decoder`: normalized FLUX.2 `[B, 32, H/8, W/8]` -> normalized SDXL/EQ-SDXL `[B, 4, H/8, W/8]`

    Stores both VAEs' exact normalization stats as buffers (`sdxl_mean/std`, `flux2_bn_mean/std`)
    so checkpoints are 100% self-contained for inference in either raw or normalized space!
    """

    def __init__(
        self,
        sdxl_channels: int = 4,
        flux2_channels: int = 32,
        hidden_dim: int = 112,
        num_blocks: int = 4,
        dilations: tuple[int, ...] = (1, 2, 2, 1),
    ):
        super().__init__()
        self.sdxl_channels = sdxl_channels
        self.flux2_channels = flux2_channels
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.dilations = tuple(dilations)

        self.encoder = TinyLatentCNN(
            sdxl_channels, flux2_channels, hidden_dim=hidden_dim, num_blocks=num_blocks, dilations=dilations
        )
        self.decoder = TinyLatentCNN(
            flux2_channels, sdxl_channels, hidden_dim=hidden_dim, num_blocks=num_blocks, dilations=dilations
        )

        # Saved inside safetensors so inference needs no manual stats wiring
        self.register_buffer("sdxl_mean", torch.zeros(1, sdxl_channels, 1, 1))
        self.register_buffer("sdxl_std", torch.ones(1, sdxl_channels, 1, 1))
        self.register_buffer("flux2_bn_mean", torch.zeros(1, flux2_channels * 4, 1, 1))
        self.register_buffer("flux2_bn_std", torch.ones(1, flux2_channels * 4, 1, 1))

    @torch.no_grad()
    def set_stats(
        self,
        sdxl_mean: torch.Tensor,
        sdxl_std: torch.Tensor,
        flux2_bn_mean: torch.Tensor,
        flux2_bn_std: torch.Tensor,
    ):
        self.sdxl_mean.copy_(sdxl_mean.view(1, self.sdxl_channels, 1, 1).to(self.sdxl_mean))
        self.sdxl_std.copy_(sdxl_std.view(1, self.sdxl_channels, 1, 1).to(self.sdxl_std))
        self.flux2_bn_mean.copy_(flux2_bn_mean.view(1, self.flux2_channels * 4, 1, 1).to(self.flux2_bn_mean))
        self.flux2_bn_std.copy_(flux2_bn_std.view(1, self.flux2_channels * 4, 1, 1).to(self.flux2_bn_std))

    # --- Raw <-> Normalized helpers ---
    def normalize_sdxl(self, z_raw: torch.Tensor) -> torch.Tensor:
        return (z_raw - self.sdxl_mean.to(z_raw)) / self.sdxl_std.to(z_raw)

    def denormalize_sdxl(self, z_norm: torch.Tensor) -> torch.Tensor:
        return z_norm * self.sdxl_std.to(z_norm) + self.sdxl_mean.to(z_norm)

    def normalize_flux2(self, z_raw_32: torch.Tensor) -> torch.Tensor:
        """Raw FLUX.2 `[B, 32, H/8, W/8]` -> BN-normalized `[B, 32, H/8, W/8]`."""
        p128 = patchify_flux2_latents(z_raw_32)
        p128_norm = (p128 - self.flux2_bn_mean.to(p128)) / self.flux2_bn_std.to(p128)
        return unpatchify_flux2_latents(p128_norm)

    def denormalize_flux2(self, z_norm_32: torch.Tensor) -> torch.Tensor:
        """BN-normalized `[B, 32, H/8, W/8]` -> raw FLUX.2 `[B, 32, H/8, W/8]` for `vae.decode`."""
        p128_norm = patchify_flux2_latents(z_norm_32)
        p128 = p128_norm * self.flux2_bn_std.to(p128_norm) + self.flux2_bn_mean.to(p128_norm)
        return unpatchify_flux2_latents(p128)

    # --- Forward / Conversion APIs ---
    def encode(self, z_sdxl_norm: torch.Tensor) -> torch.Tensor:
        """Normalized SDXL `[B, 4, H/8, W/8]` -> BN-normalized FLUX.2 `[B, 32, H/8, W/8]`."""
        return self.encoder(z_sdxl_norm)

    def decode(self, z_flux2_norm: torch.Tensor) -> torch.Tensor:
        """BN-normalized FLUX.2 `[B, 32, H/8, W/8]` -> normalized SDXL `[B, 4, H/8, W/8]`."""
        return self.decoder(z_flux2_norm)

    def sdxl_raw_to_flux2_raw(self, z_sdxl_raw: torch.Tensor) -> torch.Tensor:
        """End-to-end raw SDXL `[B, 4, H/8, W/8]` -> raw FLUX.2 `[B, 32, H/8, W/8]` ready for `flux2_vae.decode`."""
        return self.denormalize_flux2(self.encode(self.normalize_sdxl(z_sdxl_raw)))

    def flux2_raw_to_sdxl_raw(self, z_flux2_raw: torch.Tensor) -> torch.Tensor:
        """End-to-end raw FLUX.2 `[B, 32, H/8, W/8]` -> raw SDXL `[B, 4, H/8, W/8]` ready for `sdxl_vae.decode`."""
        return self.denormalize_sdxl(self.decode(self.normalize_flux2(z_flux2_raw)))

    def sdxl_norm_to_flux2_patch128(self, z_sdxl_norm: torch.Tensor) -> torch.Tensor:
        """Normalized SDXL `[B, 4, H/8, W/8]` -> BN-normalized FLUX.2 patchified `[B, 128, H/16, W/16]`."""
        return patchify_flux2_latents(self.encode(z_sdxl_norm))

    def flux2_patch128_to_sdxl_norm(self, z_flux2_p128: torch.Tensor) -> torch.Tensor:
        """BN-normalized FLUX.2 patchified `[B, 128, H/16, W/16]` -> normalized SDXL `[B, 4, H/8, W/8]`."""
        return self.decode(unpatchify_flux2_latents(z_flux2_p128))
