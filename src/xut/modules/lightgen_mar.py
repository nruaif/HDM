"""
LightGen / MAR (Masked Autoregressive + Tiny Per-Token Diffusion MLP) wrapper for HDM XUDiT.

Adapts pretrained `XUDiT` (MMDiT + 3-scale Qwen3 TE + 2D Axial RoPE / Shifted Square Crop)
into the LightGen (arXiv:2503.08619) / MAR architecture operating on FLUX.2 128ch p=1 tokens:
  1. Masked Encoder (`prev_tread_trns` + `backbone.enc_blocks`):
     Processes `[buffer_tokens, visible_img_tokens, txt_tokens]` with MMDiT joint attention
     and exact 2D Axial RoPE `pos_map` (only 0%–30% visible image tokens -> 3x–4x faster!).
  2. Masked Decoder (`backbone.dec_blocks` + `post_tread_trns`):
     Reconstructs full `[buffer_tokens, full_img_canvas_with_MASK, txt_tokens]`, cross-attending
     to `enc_out` via XUDiT's native `xattn` (`ctx_from_self=True`) with separate `dec_pos_map`
     and `enc_pos_map`, producing per-token semantic condition vectors `S [B, N, D]`.
  3. Tiny Diffusion / Flow-Matching MLP (`DiffMLP` / `D-MLP`):
     Per-token AdaLN ResMLP predicting rectified-flow velocity `v(x_t | t, s_i)` on masked
     tokens with `diff_batch_mul=4` for low-variance training and fast iterative MAR sampling.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .axial_rope import make_axial_pos


class _SinusoidalTimeEmbed(nn.Module):
    """Sinusoidal timestep embedding for scalar t in [0, 1] -> [M, hidden_dim]."""

    def __init__(self, hidden_dim: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [M] or [M, 1] in [0, 1]
        t_flat = t.reshape(-1).float() * 1000.0
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t_flat[:, None] * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class _AdaLNResBlock(nn.Module):
    """Per-token AdaLN-Zero ResMLP block used inside LightGen / MAR `D-MLP`."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.ada_ln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )
        nn.init.zeros_(self.ada_ln[-1].weight)
        nn.init.zeros_(self.ada_ln[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada_ln(c).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        return x + gate * self.mlp(h)


class DiffMLP(nn.Module):
    """
    Tiny per-token Diffusion / Flow-Matching MLP (`D-MLP` in LightGen Fig. 2 / MAR `Diffloss`).

    Models the continuous per-token distribution p(z_0^(i) | s_i) via rectified flow:
      z_t = (1 - t) * z_0 + t * eps,  target v* = eps - z_0.
    """

    def __init__(
        self,
        token_channels: int = 128,
        cond_dim: int = 1024,
        hidden_dim: int = 1024,
        depth: int = 4,
    ):
        super().__init__()
        self.token_channels = int(token_channels)
        self.cond_dim = int(cond_dim)
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)

        self.time_embed = _SinusoidalTimeEmbed(hidden_dim)
        self.cond_embed = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.in_proj = nn.Linear(token_channels, hidden_dim)
        self.blocks = nn.ModuleList([_AdaLNResBlock(hidden_dim) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.final_adaln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim),
        )
        self.out_proj = nn.Linear(hidden_dim, token_channels)
        nn.init.zeros_(self.final_adaln[-1].weight)
        nn.init.zeros_(self.final_adaln[-1].bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x_t: [M, C], t: [M] or [M, 1], cond: [M, cond_dim]
        h = self.in_proj(x_t)
        c = self.time_embed(t) + self.cond_embed(cond)
        for blk in self.blocks:
            h = blk(h, c)
        shift, scale = self.final_adaln(c).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        return self.out_proj(h)

    def compute_loss(
        self,
        target_x0: torch.Tensor,
        cond: torch.Tensor,
        diff_batch_mul: int = 4,
        logit_normal_std: float = 1.0,
    ) -> torch.Tensor:
        """
        Compute rectified-flow velocity MSE loss over `M` masked tokens,
        replicated `diff_batch_mul` times with independent `(t, eps)` draws.
        """
        if diff_batch_mul > 1:
            target_x0 = target_x0.repeat(diff_batch_mul, 1)
            cond = cond.repeat(diff_batch_mul, 1)

        m = target_x0.size(0)
        device = target_x0.device
        dtype = cond.dtype

        if logit_normal_std > 0.0:
            t = torch.sigmoid(torch.randn(m, 1, device=device, dtype=torch.float32) * logit_normal_std)
        else:
            t = torch.rand(m, 1, device=device, dtype=torch.float32)
        t = t.clamp(1e-4, 1.0 - 1e-4)

        x0_f = target_x0.float()
        eps = torch.randn_like(x0_f)
        x_t = (1.0 - t) * x0_f + t * eps
        v_target = eps - x0_f

        v_pred = self.forward(x_t.to(dtype), t.squeeze(-1).to(dtype), cond)
        return F.mse_loss(v_pred.float(), v_target)

    @torch.no_grad()
    def sample_euler(
        self,
        cond_pos: torch.Tensor,
        cond_neg: torch.Tensor | None = None,
        num_steps: int = 20,
        cfg_scale: float = 1.0,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Fast per-token Rectified-Flow Euler sampler from t=1 -> t=0 with optional CFG."""
        m = cond_pos.size(0)
        device = cond_pos.device
        dtype = cond_pos.dtype

        x = torch.randn(
            (m, self.token_channels),
            device=device,
            dtype=torch.float32,
            generator=generator,
        ) * float(temperature)

        use_cfg = cond_neg is not None and abs(float(cfg_scale) - 1.0) > 1e-4
        if use_cfg:
            cond_both = torch.cat([cond_pos, cond_neg], dim=0)

        dt = 1.0 / float(num_steps)
        for step in range(num_steps):
            t_val = 1.0 - step * dt
            if use_cfg:
                t_vec = torch.full((2 * m,), t_val, device=device, dtype=dtype)
                x_in = x.to(dtype).repeat(2, 1)
                v_both = self.forward(x_in, t_vec, cond_both).float()
                v_pos, v_neg = v_both.chunk(2, dim=0)
                v = v_neg + float(cfg_scale) * (v_pos - v_neg)
            else:
                t_vec = torch.full((m,), t_val, device=device, dtype=dtype)
                v = self.forward(x.to(dtype), t_vec, cond_pos).float()
            x = x - dt * v
        return x


class LightGenXUDiT(nn.Module):
    """
    LightGen / MAR Masked Autoregressive Transformer built directly on HDM's `XUDiT` backbone.

    Reuses 100% of `XUDiT`'s pretrained transformer layers (including MMDiT double-stream blocks,
    3-scale Qwen3 `ctx_proj`, 2D Axial RoPE / Shifted Square Crop `pos_map`, and `addon_info_embs_proj`
    for `log_ar`), pairing them with:
      - Learnable `buffer_tokens` (guarantees non-empty image stream even at 100% mask ratio)
      - Learnable `mask_token` for masked decoder positions
      - Per-token `DiffMLP` (`D-MLP`) head modeling 128ch FLUX.2 VAE tokens.
    """

    def __init__(
        self,
        xudit: nn.Module,
        token_channels: int = 128,
        num_buffer_tokens: int = 16,
        diff_hidden_dim: int = 1024,
        diff_depth: int = 4,
    ):
        super().__init__()
        self.xudit = xudit
        self.dim = int(xudit.out_patch.proj.in_features)
        self.token_channels = int(token_channels)
        self.num_buffer_tokens = int(num_buffer_tokens)

        # Freeze unused `out_patch` from base XUDiT (DiffMLP replaces it)
        for p in self.xudit.out_patch.parameters():
            p.requires_grad_(False)

        self.buffer_tokens = nn.Parameter(torch.randn(1, self.num_buffer_tokens, self.dim) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, self.dim) * 0.02)
        self.dec_out_norm = nn.RMSNorm(self.dim, eps=1e-6)
        self.diff_mlp = DiffMLP(
            token_channels=self.token_channels,
            cond_dim=self.dim,
            hidden_dim=diff_hidden_dim,
            depth=diff_depth,
        )

    def set_grad_ckpt(self, grad_ckpt):
        self.xudit.set_grad_ckpt(grad_ckpt)

    def compile_blocks(
        self,
        mode: str = "default",
        dynamic: bool = True,
        activation_memory_budget: float | None = None,
    ):
        self.xudit.compile_blocks(
            mode=mode,
            dynamic=dynamic,
            activation_memory_budget=activation_memory_budget,
        )
        self.diff_mlp = torch.compile(self.diff_mlp, mode=mode, dynamic=dynamic)
        return self

    def _run_enc_blocks(
        self,
        x: torch.Tensor,
        pos_map: torch.Tensor,
        t_emb: torch.Tensor,
        shared_adaln_state,
        txt_len: int,
    ) -> torch.Tensor:
        bb = self.xudit.backbone
        b_counter = 0
        for s_idx, blocks in enumerate(bb.enc_blocks):
            for b_idx, block in enumerate(blocks):
                do_ckpt = (bb.grad_ckpt is True) or (bb.grad_ckpt == "half" and b_counter % 2 == 0)
                is_mm = bb._enc_is_mmdit[s_idx][b_idx]
                b_counter += 1
                if do_ckpt:
                    if is_mm:
                        x = checkpoint(
                            block, x, None, pos_map, None, t_emb, None, None, shared_adaln_state, txt_len,
                            use_reentrant=False,
                        )
                    else:
                        x = checkpoint(
                            block, x, None, pos_map, None, t_emb, None, None, shared_adaln_state,
                            use_reentrant=False,
                        )
                else:
                    if is_mm:
                        x = block(x, None, pos_map, None, t_emb, None, None, shared_adaln_state, txt_len)
                    else:
                        x = block(x, None, pos_map, None, t_emb, None, None, shared_adaln_state)
        return x

    def _run_dec_blocks(
        self,
        x: torch.Tensor,
        enc_out: torch.Tensor,
        dec_pos_map: torch.Tensor,
        enc_pos_map: torch.Tensor,
        t_emb: torch.Tensor,
        shared_adaln_state,
        txt_len: int,
    ) -> torch.Tensor:
        bb = self.xudit.backbone
        b_counter = bb.enc_total_blocks
        for s_idx, blocks in enumerate(bb.dec_blocks):
            first_block = blocks[0]
            do_ckpt = (bb.grad_ckpt is True) or (bb.grad_ckpt == "half" and b_counter % 2 == 0)
            is_mm0 = bb._dec_is_mmdit[s_idx][0]
            b_counter += 1
            if do_ckpt:
                if is_mm0:
                    x = checkpoint(
                        first_block, x, enc_out, dec_pos_map, enc_pos_map, t_emb, None, None, shared_adaln_state, txt_len,
                        use_reentrant=False,
                    )
                else:
                    x = checkpoint(
                        first_block, x, enc_out, dec_pos_map, enc_pos_map, t_emb, None, None, shared_adaln_state,
                        use_reentrant=False,
                    )
            else:
                if is_mm0:
                    x = first_block(x, enc_out, dec_pos_map, enc_pos_map, t_emb, None, None, shared_adaln_state, txt_len)
                else:
                    x = first_block(x, enc_out, dec_pos_map, enc_pos_map, t_emb, None, None, shared_adaln_state)

            for b_idx, block in enumerate(blocks[1:], start=1):
                do_ckpt = (bb.grad_ckpt is True) or (bb.grad_ckpt == "half" and b_counter % 2 == 0)
                is_mm = bb._dec_is_mmdit[s_idx][b_idx]
                b_counter += 1
                if do_ckpt:
                    if is_mm:
                        x = checkpoint(
                            block, x, None, dec_pos_map, None, t_emb, None, None, shared_adaln_state, txt_len,
                            use_reentrant=False,
                        )
                    else:
                        x = checkpoint(
                            block, x, None, dec_pos_map, None, t_emb, None, None, shared_adaln_state,
                            use_reentrant=False,
                        )
                else:
                    if is_mm:
                        x = block(x, None, dec_pos_map, None, t_emb, None, None, shared_adaln_state, txt_len)
                    else:
                        x = block(x, None, dec_pos_map, None, t_emb, None, None, shared_adaln_state)
        return x

    def encode_decode_semantic(
        self,
        z: torch.Tensor,
        vis_idx: torch.Tensor,
        ctx: torch.Tensor,
        pos_map: torch.Tensor | None = None,
        addon_info: torch.Tensor | None = None,
        mask_ratio: float = 1.0,
    ) -> torch.Tensor:
        """
        MAR Masked Encoder-Decoder forward pass returning per-token semantic condition `S [B, N, D]`.

        Args:
            z: `[B, C, H, W]` continuous FLUX.2 latent (`[B, 128, 16, 16]` at 256px, `p=1`).
            vis_idx: `[B, k_vis]` long indices of visible (unmasked) tokens (`k_vis` may be 0).
            ctx: `[B, L_txt, ctx_dim]` 3-scale Qwen3 text embeddings.
            pos_map: `[B, N, 2]` 2D Axial RoPE coordinates (supports Shifted Square Crop).
            addon_info: `[B]` or `[B, 1]` `log_ar` aspect-ratio conditioning.
            mask_ratio: scalar fraction of masked tokens in `[0, 1]`, fed into `time_emb`.
        """
        b, _, h, w = z.shape
        device = z.device
        xu = self.xudit

        # 1. Patchify image tokens & build default pos_map if omitted
        img_tok, pos_map = xu.in_patch(z, pos_map)
        img_tok = img_tok.contiguous()
        dtype = img_tok.dtype
        n_tok = img_tok.size(1)
        if pos_map is None:
            pos_map = (
                make_axial_pos(h // xu.patch_size, w // xu.patch_size, dtype=dtype, device=device)
                .unsqueeze(0)
                .expand(b, -1, -1)
            )
        else:
            pos_map = pos_map.to(device=device, dtype=dtype)

        # 2. Global conditioning: mask_ratio -> time_emb + log_ar -> addon_info_embs_proj
        mr_t = torch.full((b, 1), float(mask_ratio), device=device, dtype=dtype)
        t_emb = xu.time_emb(mr_t)
        if addon_info is not None and hasattr(xu, "addon_info_embs_proj"):
            if addon_info.ndim == 1:
                addon_info = addon_info[:, None]
            t_emb = t_emb + xu.addon_info_embs_proj(addon_info.to(device=device, dtype=dtype))[:, None]

        if xu.shared_adaln:
            shared_adaln_state = [
                xu.shared_adaln_attn(t_emb).chunk(3, dim=-1),
                xu.shared_adaln_xattn(t_emb).chunk(3, dim=-1),
                xu.shared_adaln_ffw(t_emb).chunk(3, dim=-1),
            ]
        else:
            shared_adaln_state = None

        # 3. Project 3-scale text embeddings
        txt_tok = xu.ctx_proj(ctx.to(device=device, dtype=dtype))
        txt_len = txt_tok.size(1)

        # 4. Assemble Masked Encoder sequence: [buffer_tokens, visible_img_tokens, txt_tokens]
        b_buf = self.num_buffer_tokens
        buf = self.buffer_tokens.to(dtype=dtype).expand(b, -1, -1)
        buf_pos = torch.zeros(b, b_buf, pos_map.size(2), device=device, dtype=dtype)
        txt_pos = torch.zeros(b, txt_len, pos_map.size(2), device=device, dtype=dtype)

        k_vis = vis_idx.size(1)
        if k_vis > 0:
            vis_tok = torch.gather(img_tok, 1, vis_idx.unsqueeze(-1).expand(-1, -1, self.dim))
            vis_pos = torch.gather(pos_map, 1, vis_idx.unsqueeze(-1).expand(-1, -1, pos_map.size(2)))
            enc_in = torch.cat([buf, vis_tok, txt_tok], dim=1)
            enc_pos = torch.cat([buf_pos, vis_pos, txt_pos], dim=1)
        else:
            enc_in = torch.cat([buf, txt_tok], dim=1)
            enc_pos = torch.cat([buf_pos, txt_pos], dim=1)

        # 5. Run Masked Encoder (`prev_tread_trns` + `backbone.enc_blocks`, includes MMDiT4!)
        if xu.use_tread:
            enc_in = xu.prev_tread_trns(
                enc_in, ctx=None, x_mask=None, pos_map=enc_pos, y=t_emb,
                shared_adaln=shared_adaln_state, txt_len=txt_len,
            )
        enc_out = self._run_enc_blocks(enc_in, enc_pos, t_emb, shared_adaln_state, txt_len)

        # 6. Scatter encoded visible tokens + learnable [MASK] tokens into full Decoder canvas
        enc_buf = enc_out[:, :b_buf, :]
        enc_txt = enc_out[:, b_buf + k_vis :, :]
        dec_img = self.mask_token.to(dtype=enc_out.dtype).expand(b, n_tok, self.dim).clone()
        if k_vis > 0:
            enc_vis = enc_out[:, b_buf : b_buf + k_vis, :]
            dec_img.scatter_(1, vis_idx.unsqueeze(-1).expand(-1, -1, self.dim), enc_vis)

        dec_in = torch.cat([enc_buf, dec_img, enc_txt], dim=1)
        dec_pos = torch.cat([buf_pos, pos_map, txt_pos], dim=1)

        # 7. Run Masked Decoder (`backbone.dec_blocks` cross-attending to `enc_out` + `post_tread_trns`)
        dec_out = self._run_dec_blocks(
            dec_in, enc_out, dec_pos, enc_pos, t_emb, shared_adaln_state, txt_len
        )
        if xu.use_tread:
            dec_out = xu.post_tread_trns(
                dec_out, ctx=None, x_mask=None, pos_map=dec_pos, y=t_emb,
                shared_adaln=shared_adaln_state, txt_len=txt_len,
            )

        # 8. Extract normalized per-token semantic condition vectors S [B, N, D]
        sem_tokens = self.dec_out_norm(dec_out[:, b_buf : b_buf + n_tok, :])
        return sem_tokens

    def forward_loss(
        self,
        z0: torch.Tensor,
        ctx: torch.Tensor,
        pos_map: torch.Tensor | None = None,
        addon_info: torch.Tensor | None = None,
        mask_ratio_min: float = 0.7,
        mask_ratio_max: float = 1.0,
        mask_ratio_std: float = 0.25,
        diff_batch_mul: int = 4,
        logit_normal_std: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        LightGen / MAR training step:
          1. Sample random high mask ratio in `[mask_ratio_min, mask_ratio_max]` (truncated normal centered at 1.0).
          2. Random per-sample token order -> split into `vis_idx` (Encoder) and `mask_idx` (Loss).
          3. Run Masked Encoder-Decoder -> semantic condition `S [B, N, D]`.
          4. Compute `DiffMLP` flow-matching loss ONLY on masked tokens (`mask_idx`).
        """
        b, c, h, w = z0.shape
        n_tok = h * w

        # Truncated normal around 1.0 in [mask_ratio_min, mask_ratio_max] (exact MAR/LightGen schedule)
        mr = 1.0 - abs(torch.randn(1).item()) * float(mask_ratio_std)
        mr = max(float(mask_ratio_min), min(float(mask_ratio_max), mr))
        k_mask = max(1, min(n_tok, int(round(n_tok * mr))))
        k_vis = n_tok - k_mask

        orders = torch.rand(b, n_tok, device=z0.device).argsort(dim=1)
        vis_idx = orders[:, :k_vis]
        mask_idx = orders[:, k_vis:]

        sem = self.encode_decode_semantic(
            z0, vis_idx=vis_idx, ctx=ctx, pos_map=pos_map, addon_info=addon_info, mask_ratio=mr
        )

        # Gather masked targets [B*k_mask, C] and semantic conditions [B*k_mask, D]
        z0_flat = z0.flatten(2).transpose(1, 2).contiguous()  # [B, N, C]
        target_masked = torch.gather(
            z0_flat, 1, mask_idx.unsqueeze(-1).expand(-1, -1, c)
        ).reshape(b * k_mask, c)
        cond_masked = torch.gather(
            sem, 1, mask_idx.unsqueeze(-1).expand(-1, -1, self.dim)
        ).reshape(b * k_mask, self.dim)

        loss = self.diff_mlp.compute_loss(
            target_masked,
            cond_masked,
            diff_batch_mul=diff_batch_mul,
            logit_normal_std=logit_normal_std,
        )
        return loss, {"mask_ratio": float(k_mask) / float(n_tok), "k_vis": float(k_vis)}

    @torch.no_grad()
    def sample_mar(
        self,
        batch_size: int,
        lat_h: int,
        lat_w: int,
        pos_emb: torch.Tensor,
        neg_emb: torch.Tensor | None = None,
        pos_map: torch.Tensor | None = None,
        addon_info: torch.Tensor | None = None,
        mar_steps: int = 64,
        diff_steps: int = 20,
        cfg_scale: float = 4.0,
        cfg_schedule: str = "linear",
        temperature: float = 1.0,
        seed: int = 42,
    ) -> torch.Tensor:
        """
        Iterative LightGen / MAR sampling (default 64 steps, cosine unmasking schedule, CFG).
        Returns generated continuous FLUX.2 latent `[B, 128, lat_h, lat_w]`.
        """
        device = pos_emb.device
        dtype = pos_emb.dtype
        n_tok = lat_h * lat_w
        c = self.token_channels
        gen = torch.Generator(device=device).manual_seed(int(seed))

        # Random unmasking order per sample
        orders = torch.rand((batch_size, n_tok), device=device, generator=gen).argsort(dim=1)
        tokens = torch.zeros((batch_size, n_tok, c), device=device, dtype=torch.float32)

        use_cfg = neg_emb is not None and abs(float(cfg_scale) - 1.0) > 1e-4
        if use_cfg:
            # Pad shorter text sequence so pos & neg batch cleanly
            l_p, l_n = pos_emb.size(1), neg_emb.size(1)
            if l_p < l_n:
                pos_b = F.pad(pos_emb, (0, 0, 0, l_n - l_p))
                neg_b = neg_emb
            elif l_n < l_p:
                pos_b = pos_emb
                neg_b = F.pad(neg_emb, (0, 0, 0, l_p - l_n))
            else:
                pos_b, neg_b = pos_emb, neg_emb
            ctx_cat = torch.cat([pos_b, neg_b], dim=0)
            pm_cat = pos_map.repeat(2, 1, 1) if pos_map is not None else None
            ar_cat = addon_info.repeat(2, *([1] * (addon_info.ndim - 1))) if addon_info is not None else None

        num_revealed = 0
        for step in range(mar_steps):
            # Cosine schedule for remaining masked tokens (MAR / LightGen standard)
            if step == mar_steps - 1:
                next_masked = 0
            else:
                ratio = math.cos(0.5 * math.pi * float(step + 1) / float(mar_steps))
                next_masked = max(0, min(n_tok - num_revealed - 1, int(math.floor(n_tok * ratio))))
            next_revealed = n_tok - next_masked
            k_new = next_revealed - num_revealed
            if k_new <= 0:
                continue

            vis_idx = orders[:, :num_revealed]
            new_idx = orders[:, num_revealed:next_revealed]
            cur_mr = float(n_tok - num_revealed) / float(n_tok)

            z_cur = tokens.transpose(1, 2).reshape(batch_size, c, lat_h, lat_w).to(dtype)

            # Linear CFG schedule ramps 1.0 -> cfg_scale as more tokens are revealed (MAR standard)
            if cfg_schedule == "linear":
                cur_cfg = 1.0 + (float(cfg_scale) - 1.0) * (float(num_revealed) / float(max(1, n_tok - 1)))
            else:
                cur_cfg = float(cfg_scale)

            if use_cfg:
                z_in = z_cur.repeat(2, 1, 1, 1)
                vis_cat = vis_idx.repeat(2, 1)
                sem_both = self.encode_decode_semantic(
                    z_in, vis_idx=vis_cat, ctx=ctx_cat, pos_map=pm_cat, addon_info=ar_cat, mask_ratio=cur_mr
                )
                sem_pos, sem_neg = sem_both.chunk(2, dim=0)
                c_pos = torch.gather(
                    sem_pos, 1, new_idx.unsqueeze(-1).expand(-1, -1, self.dim)
                ).reshape(batch_size * k_new, self.dim)
                c_neg = torch.gather(
                    sem_neg, 1, new_idx.unsqueeze(-1).expand(-1, -1, self.dim)
                ).reshape(batch_size * k_new, self.dim)
                sampled = self.diff_mlp.sample_euler(
                    c_pos, c_neg, num_steps=diff_steps, cfg_scale=cur_cfg,
                    temperature=temperature, generator=gen,
                )
            else:
                sem_pos = self.encode_decode_semantic(
                    z_cur, vis_idx=vis_idx, ctx=pos_emb, pos_map=pos_map, addon_info=addon_info, mask_ratio=cur_mr
                )
                c_pos = torch.gather(
                    sem_pos, 1, new_idx.unsqueeze(-1).expand(-1, -1, self.dim)
                ).reshape(batch_size * k_new, self.dim)
                sampled = self.diff_mlp.sample_euler(
                    c_pos, None, num_steps=diff_steps, cfg_scale=1.0,
                    temperature=temperature, generator=gen,
                )

            sampled = sampled.reshape(batch_size, k_new, c)
            tokens.scatter_(1, new_idx.unsqueeze(-1).expand(-1, -1, c), sampled)
            num_revealed = next_revealed
            if num_revealed >= n_tok:
                break

        return tokens.transpose(1, 2).reshape(batch_size, c, lat_h, lat_w)
