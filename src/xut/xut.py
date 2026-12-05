import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .modules.norm import RMSNorm
from .modules.transformer import TransformerBlock, MMDiTBlock
from .modules.patch import PatchEmbed, UnPatch, Conv3x3PatchEmbed, Conv3x3PixelShuffleUnPatch
from .modules.axial_rope import make_axial_pos
from .modules.time_emb import TimestepEmbedding
from .modules.norm import RMSNorm, DyT
from .modules.tag_ple import TagPLEEmbedder
from .utils import isiterable


def _inject_ple(x: torch.Tensor, ple_state, local_idx: int) -> torch.Tensor:
    """Out-of-place Gemma-4-E2B PLE injection into the trailing `k_tags` slots of `x`."""
    injectors, ple_all, tag_valid, layer_offset, k_tags = ple_state
    layer_idx = layer_offset + local_idx
    x_tags = injectors[layer_idx](x[:, -k_tags:], ple_all[:, :, layer_idx, :], tag_valid)
    return torch.cat([x[:, :-k_tags], x_tags], dim=1)


class TBackBone(nn.Module):
    """
    Basic backbone of transformer
    """

    def __init__(
        self,
        dim=1024,
        ctx_dim=1024,
        heads=16,
        dim_head=64,
        mlp_dim=3072,
        pos_dim=2,
        depth=8,
        use_adaln=False,
        use_shared_adaln=False,
        use_dyt=False,
        mmdit_layers=0,
        mmdit_separate_attn=True,
        last_block_context_pre_only=False,
    ):
        super().__init__()
        self._block_is_mmdit = [i < mmdit_layers for i in range(depth)]
        self.blocks = nn.ModuleList(
            [
                MMDiTBlock(
                    dim,
                    ctx_dim,
                    heads,
                    dim_head,
                    mlp_dim,
                    pos_dim,
                    use_adaln,
                    use_shared_adaln,
                    norm_layer=DyT if use_dyt else RMSNorm,
                    context_pre_only=(last_block_context_pre_only and i == depth - 1),
                    separate_attn=mmdit_separate_attn,
                )
                if i < mmdit_layers
                else TransformerBlock(
                    dim,
                    ctx_dim,
                    heads,
                    dim_head,
                    mlp_dim,
                    pos_dim,
                    use_adaln,
                    use_shared_adaln,
                    norm_layer=DyT if use_dyt else RMSNorm,
                )
                for i in range(depth)
            ]
        )
        self.grad_ckpt = False

    def init_weight(self):
        for param in self.parameters():
            if param.ndim == 1:
                nn.init.normal_(param, mean=0.0, std=(1 / param.size(0)) ** 0.5)
            elif param.ndim == 2:
                fan_in = param.size(1)
                nn.init.normal_(param, mean=0.0, std=(1 / fan_in) ** 0.5)
            elif param.ndim >= 3:
                fan_out, *fan_ins = param.shape
                # cumprod
                fan_in = 1
                for f in fan_ins:
                    fan_in *= f
                nn.init.normal_(param, mean=0.0, std=(1 / fan_in) ** 0.5)

    def forward(
        self,
        x,
        ctx=None,
        x_mask=None,
        ctx_mask=None,
        pos_map=None,
        y=None,
        shared_adaln=None,
        ple_state=None,
        txt_len: int = 0,
    ):
        if pos_map is not None:
            assert pos_map.size(1) == x.size(1)

        for idx, block in enumerate(self.blocks):
            if ple_state is not None:
                x = _inject_ple(x, ple_state, idx)
            do_ckpt = (self.grad_ckpt is True) or (self.grad_ckpt == "half" and idx % 2 == 0)
            is_mm = self._block_is_mmdit[idx]
            if do_ckpt:
                if is_mm:
                    x = checkpoint(
                        block,
                        x,
                        ctx,
                        pos_map,
                        None,
                        y,
                        x_mask,
                        ctx_mask,
                        shared_adaln,
                        txt_len,
                        use_reentrant=False,
                    )
                else:
                    x = checkpoint(
                        block,
                        x,
                        ctx,
                        pos_map,
                        None,
                        y,
                        x_mask,
                        ctx_mask,
                        shared_adaln,
                        use_reentrant=False,
                    )
            else:
                if is_mm:
                    x = block(x, ctx, pos_map, None, y, x_mask, ctx_mask, shared_adaln, txt_len)
                else:
                    x = block(x, ctx, pos_map, None, y, x_mask, ctx_mask, shared_adaln)

        return x


class XUTBackBone(nn.Module):
    """
    Basic backbone of cross-U-transformer.
    """

    def __init__(
        self,
        dim=1024,
        ctx_dim=None,
        heads=16,
        dim_head=64,
        mlp_dim=3072,
        pos_dim=2,
        depth=8,
        enc_blocks=1,
        dec_blocks=2,
        dec_ctx=False,
        use_adaln=False,
        use_shared_adaln=False,
        use_dyt=False,
        mmdit_layers=0,
        mmdit_separate_attn=True,
        last_block_context_pre_only=False,
    ):
        super().__init__()
        if isiterable(enc_blocks):
            enc_blocks = list(enc_blocks)
            assert len(enc_blocks) == depth
        else:
            enc_blocks = [int(enc_blocks)] * depth
        if isiterable(dec_blocks):
            dec_blocks = list(dec_blocks)
            assert len(dec_blocks) == depth
        else:
            dec_blocks = [int(dec_blocks)] * depth

        total_bb_blocks = sum(enc_blocks) + sum(dec_blocks)
        flat_idx = 0

        self.enc_blocks = nn.ModuleList()
        self._enc_is_mmdit: list[list[bool]] = []
        for i in range(depth):
            blocks = []
            flags = []
            for _ in range(enc_blocks[i]):
                is_mm = flat_idx < mmdit_layers
                blk_cls = MMDiTBlock if is_mm else TransformerBlock
                kwargs = dict(norm_layer=DyT if use_dyt else RMSNorm)
                if is_mm:
                    kwargs["context_pre_only"] = last_block_context_pre_only and (flat_idx == total_bb_blocks - 1)
                    kwargs["separate_attn"] = mmdit_separate_attn
                blocks.append(
                    blk_cls(
                        dim,
                        ctx_dim,
                        heads,
                        dim_head,
                        mlp_dim,
                        pos_dim,
                        use_adaln,
                        use_shared_adaln,
                        **kwargs,
                    )
                )
                flags.append(is_mm)
                flat_idx += 1
            self.enc_blocks.append(nn.ModuleList(blocks))
            self._enc_is_mmdit.append(flags)

        self.dec_ctx = dec_ctx
        self.dec_blocks = nn.ModuleList()
        self._dec_is_mmdit: list[list[bool]] = []
        for i in range(depth):
            blocks = []
            flags = []
            for bid in range(dec_blocks[i]):
                is_mm = flat_idx < mmdit_layers
                blk_cls = MMDiTBlock if is_mm else TransformerBlock
                kwargs = dict(ctx_from_self=bid == 0, norm_layer=DyT if use_dyt else RMSNorm)
                if is_mm:
                    kwargs["context_pre_only"] = last_block_context_pre_only and (flat_idx == total_bb_blocks - 1)
                    kwargs["separate_attn"] = mmdit_separate_attn
                blocks.append(
                    blk_cls(
                        dim,
                        dim if bid == 0 else ctx_dim if dec_ctx else None,
                        heads,
                        dim_head,
                        mlp_dim,
                        pos_dim,
                        use_adaln,
                        use_shared_adaln,
                        **kwargs,
                    )
                )
                flags.append(is_mm)
                flat_idx += 1
            self.dec_blocks.append(nn.ModuleList(blocks))
            self._dec_is_mmdit.append(flags)

        self.grad_ckpt = False
        self.loop_dec_start = 0
        self.loop_dec_end = 0
        self.num_loops = 1
        self.enc_total_blocks = sum(len(b) for b in self.enc_blocks)

    def configure_middle_dec_looping(self, num_loops: int = 1, use_xsa: bool = True) -> dict:
        """
        Auto-adapt any XUTBackBone depth to Looped-DiT Option 1 (`middle_dec` [Pre A, Looped B, Post C]):
          - Pre A:  all `enc_blocks` (plus `prev_tread_trns` in XUDiT) -> immutable `enc_out` anchor
          - Loop B: `dec_blocks[0 : max(1, depth // 2)]`, repeated `num_loops` times with XSA enabled
          - Post C: `dec_blocks[max(1, depth // 2) : depth]` (plus `post_tread_trns` in XUDiT), standard attn
        """
        depth = len(self.dec_blocks)
        num_loops = max(1, int(num_loops))
        self.num_loops = num_loops
        if num_loops <= 1:
            self.loop_dec_start = 0
            self.loop_dec_end = 0
            for stage in self.dec_blocks:
                for blk in stage:
                    if hasattr(blk, "attn") and hasattr(blk.attn, "use_xsa"):
                        blk.attn.use_xsa = False
            return {
                "depth": depth,
                "num_loops": 1,
                "loop_stages": (0, 0),
                "loop_blocks": 0,
                "post_dec_blocks": sum(len(b) for b in self.dec_blocks),
                "xsa": False,
            }

        loop_start = 0
        loop_end = max(1, depth // 2)
        self.loop_dec_start = loop_start
        self.loop_dec_end = loop_end

        loop_blocks = 0
        post_dec_blocks = 0
        for s_idx, stage in enumerate(self.dec_blocks):
            in_loop = loop_start <= s_idx < loop_end
            if in_loop:
                loop_blocks += len(stage)
            else:
                post_dec_blocks += len(stage)
            for blk in stage:
                if hasattr(blk, "attn") and hasattr(blk.attn, "use_xsa"):
                    blk.attn.use_xsa = bool(use_xsa and in_loop)

        return {
            "depth": depth,
            "num_loops": num_loops,
            "loop_stages": (loop_start, loop_end),
            "loop_blocks": loop_blocks,
            "post_dec_blocks": post_dec_blocks,
            "xsa": bool(use_xsa),
        }

    def set_xsa_alpha(self, alpha: float):
        val = float(alpha)
        for stage in self.dec_blocks:
            for blk in stage:
                raw_blk = getattr(blk, "_orig_mod", blk)
                attn = getattr(raw_blk, "attn", None)
                if attn is not None and hasattr(attn, "xsa_alpha"):
                    attn.xsa_alpha.fill_(val)

    def _run_dec_stage_range(
        self,
        x,
        self_ctx,
        ctx,
        pos_map,
        y,
        x_mask,
        ctx_mask,
        shared_adaln,
        ple_state,
        txt_len: int,
        start_stage: int,
        end_stage: int,
        b_counter_start: int,
    ):
        b_counter = b_counter_start
        for s_idx in range(start_stage, end_stage):
            blocks = self.dec_blocks[s_idx]
            first_block = blocks[0]
            if ple_state is not None:
                x = _inject_ple(x, ple_state, b_counter)
            do_ckpt = (self.grad_ckpt is True) or (self.grad_ckpt == "half" and b_counter % 2 == 0)
            is_mm0 = self._dec_is_mmdit[s_idx][0]
            b_counter += 1
            if do_ckpt:
                if is_mm0:
                    x = checkpoint(
                        first_block,
                        x,
                        self_ctx[-1],
                        pos_map,
                        pos_map,
                        y,
                        x_mask,
                        ctx_mask,
                        shared_adaln,
                        txt_len,
                        use_reentrant=False,
                    )
                else:
                    x = checkpoint(
                        first_block,
                        x,
                        self_ctx[-1],
                        pos_map,
                        pos_map,
                        y,
                        x_mask,
                        ctx_mask,
                        shared_adaln,
                        use_reentrant=False,
                    )
            else:
                if is_mm0:
                    x = first_block(
                        x, self_ctx[-1], pos_map, pos_map, y, x_mask, ctx_mask, shared_adaln, txt_len
                    )
                else:
                    x = first_block(
                        x, self_ctx[-1], pos_map, pos_map, y, x_mask, ctx_mask, shared_adaln
                    )

            for b_idx, block in enumerate(blocks[1:], start=1):
                if ple_state is not None:
                    x = _inject_ple(x, ple_state, b_counter)
                do_ckpt = (self.grad_ckpt is True) or (self.grad_ckpt == "half" and b_counter % 2 == 0)
                is_mm = self._dec_is_mmdit[s_idx][b_idx]
                b_counter += 1
                if do_ckpt:
                    if is_mm:
                        x = checkpoint(
                            block,
                            x,
                            ctx if self.dec_ctx else None,
                            pos_map,
                            None,
                            y,
                            x_mask,
                            ctx_mask,
                            shared_adaln,
                            txt_len,
                            use_reentrant=False,
                        )
                    else:
                        x = checkpoint(
                            block,
                            x,
                            ctx if self.dec_ctx else None,
                            pos_map,
                            None,
                            y,
                            x_mask,
                            ctx_mask,
                            shared_adaln,
                            use_reentrant=False,
                        )
                else:
                    if is_mm:
                        x = block(
                            x,
                            ctx if self.dec_ctx else None,
                            pos_map,
                            None,
                            y,
                            x_mask,
                            ctx_mask,
                            shared_adaln,
                            txt_len,
                        )
                    else:
                        x = block(
                            x,
                            ctx if self.dec_ctx else None,
                            pos_map,
                            None,
                            y,
                            x_mask,
                            ctx_mask,
                            shared_adaln,
                        )
        return x, b_counter

    def init_weight(self):
        for param in self.parameters():
            if param.ndim == 1:
                nn.init.normal_(param, mean=0.0, std=(1 / param.size(0)) ** 0.5)
            elif param.ndim == 2:
                fan_in = param.size(1)
                nn.init.normal_(param, mean=0.0, std=(1 / fan_in) ** 0.5)
            elif param.ndim >= 3:
                fan_out, *fan_ins = param.shape
                # cumprod
                fan_in = 1
                for f in fan_ins:
                    fan_in *= f
                nn.init.normal_(param, mean=0.0, std=(1 / fan_in) ** 0.5)

    def forward(
        self,
        x,
        ctx=None,
        x_mask=None,
        ctx_mask=None,
        pos_map=None,
        y=None,
        shared_adaln=None,
        return_enc_out=False,
        ple_state=None,
        txt_len: int = 0,
        num_loops: int | None = None,
        return_loop_states: bool = False,
    ):
        if pos_map is not None:
            assert pos_map.size(1) == x.size(1)

        self_ctx = []
        b_counter = 0
        for s_idx, blocks in enumerate(self.enc_blocks):
            for b_idx, block in enumerate(blocks):
                if ple_state is not None:
                    x = _inject_ple(x, ple_state, b_counter)
                do_ckpt = (self.grad_ckpt is True) or (self.grad_ckpt == "half" and b_counter % 2 == 0)
                is_mm = self._enc_is_mmdit[s_idx][b_idx]
                b_counter += 1
                if do_ckpt:
                    if is_mm:
                        x = checkpoint(
                            block,
                            x,
                            ctx,
                            pos_map,
                            None,
                            y,
                            x_mask,
                            ctx_mask,
                            shared_adaln,
                            txt_len,
                            use_reentrant=False,
                        )
                    else:
                        x = checkpoint(
                            block,
                            x,
                            ctx,
                            pos_map,
                            None,
                            y,
                            x_mask,
                            ctx_mask,
                            shared_adaln,
                            use_reentrant=False,
                        )
                else:
                    if is_mm:
                        x = block(x, ctx, pos_map, None, y, x_mask, ctx_mask, shared_adaln, txt_len)
                    else:
                        x = block(x, ctx, pos_map, None, y, x_mask, ctx_mask, shared_adaln)
            self_ctx.append(x)
        enc_out = x

        depth = len(self.dec_blocks)
        n_loops = self.num_loops if num_loops is None else max(1, int(num_loops))
        if self.loop_dec_end > self.loop_dec_start and (n_loops > 1 or return_loop_states):
            if self.loop_dec_start > 0:
                x, b_counter = self._run_dec_stage_range(
                    x, self_ctx, ctx, pos_map, y, x_mask, ctx_mask, shared_adaln,
                    ple_state, txt_len, 0, self.loop_dec_start, b_counter,
                )
            b_loop_start = b_counter
            loop_h: list[torch.Tensor] = []
            for _ in range(n_loops):
                x, b_after_loop = self._run_dec_stage_range(
                    x, self_ctx, ctx, pos_map, y, x_mask, ctx_mask, shared_adaln,
                    ple_state, txt_len, self.loop_dec_start, self.loop_dec_end, b_loop_start,
                )
                if return_loop_states:
                    loop_h.append(x)

            if return_loop_states:
                outs = []
                for h_r in loop_h:
                    if self.loop_dec_end < depth:
                        o_r, _ = self._run_dec_stage_range(
                            h_r, self_ctx, ctx, pos_map, y, x_mask, ctx_mask, shared_adaln,
                            ple_state, txt_len, self.loop_dec_end, depth, b_after_loop,
                        )
                    else:
                        o_r = h_r
                    outs.append(o_r)
                if return_enc_out:
                    return outs, enc_out
                return outs

            if self.loop_dec_end < depth:
                x, _ = self._run_dec_stage_range(
                    x, self_ctx, ctx, pos_map, y, x_mask, ctx_mask, shared_adaln,
                    ple_state, txt_len, self.loop_dec_end, depth, b_after_loop,
                )
        else:
            x, _ = self._run_dec_stage_range(
                x, self_ctx, ctx, pos_map, y, x_mask, ctx_mask, shared_adaln,
                ple_state, txt_len, 0, depth, b_counter,
            )

        if return_enc_out:
            return x, enc_out
        return x


class XUDiT(nn.Module):
    """
    Xross-U-Transformer for Image Gen (XUDiT).
    """

    def __init__(
        self,
        patch_size=2,
        input_dim=4,
        dim=1024,
        ctx_dim=1024,
        ctx_size=256,
        heads=16,
        dim_head=64,
        mlp_dim=3072,
        depth=8,
        enc_blocks=1,
        dec_blocks=2,
        dec_ctx=False,
        class_cond=0,
        shared_adaln=True,
        concat_ctx=True,
        use_dyt=False,
        double_t=False,
        addon_info_embs_dim=None,
        tread_config=None,
        tag_ple_config=None,
        mmdit_layers=0,
        mmdit_separate_attn=True,
        reg_cls_dim=0,
        conv3x3_patch=False,
    ):
        super().__init__()
        self.mmdit_layers = int(mmdit_layers or 0)
        self.mmdit_separate_attn = bool(mmdit_separate_attn)
        prev_d = int(tread_config["prev_trns_depth"]) if tread_config is not None else 0
        post_d = int(tread_config["post_trns_depth"]) if tread_config is not None else 0
        prev_mmdit = min(self.mmdit_layers, prev_d) if tread_config is not None else 0
        bb_mmdit = max(0, self.mmdit_layers - prev_d)

        self.backbone = XUTBackBone(
            dim,
            None if concat_ctx else ctx_dim,
            heads,
            dim_head,
            mlp_dim,
            2,
            depth,
            enc_blocks,
            dec_blocks,
            use_adaln=True,
            use_shared_adaln=shared_adaln,
            dec_ctx=dec_ctx,
            use_dyt=use_dyt,
            mmdit_layers=bb_mmdit,
            mmdit_separate_attn=self.mmdit_separate_attn,
            last_block_context_pre_only=(tread_config is None),
        )
        bb_total = sum(len(b) for b in self.backbone.enc_blocks) + sum(
            len(b) for b in self.backbone.dec_blocks
        )
        post_mmdit = max(0, bb_mmdit - bb_total)

        self.use_tread = False
        self.tread_grid_size = 0
        if tread_config is not None:
            self.use_tread = True
            self.dropout_ratio = tread_config["dropout_ratio"]
            self.tread_grid_size = int(tread_config.get("grid_size", 0))
            self.prev_tread_trns = TBackBone(
                dim,
                None if concat_ctx else ctx_dim,
                heads,
                dim_head,
                mlp_dim,
                2,
                prev_d,
                use_adaln=True,
                use_shared_adaln=shared_adaln,
                use_dyt=use_dyt,
                mmdit_layers=prev_mmdit,
                mmdit_separate_attn=self.mmdit_separate_attn,
            )
            self.post_tread_trns = TBackBone(
                dim,
                None if concat_ctx else ctx_dim,
                heads,
                dim_head,
                mlp_dim,
                2,
                post_d,
                use_adaln=True,
                use_shared_adaln=shared_adaln,
                use_dyt=use_dyt,
                mmdit_layers=post_mmdit,
                mmdit_separate_attn=self.mmdit_separate_attn,
                last_block_context_pre_only=True,
            )

        self.patch_size = patch_size
        self.conv3x3_patch = bool(conv3x3_patch)
        if self.conv3x3_patch:
            self.in_patch = Conv3x3PatchEmbed(patch_size, input_dim, dim)
            self.out_patch = Conv3x3PixelShuffleUnPatch(patch_size, dim, input_dim)
        else:
            self.in_patch = PatchEmbed(patch_size, input_dim, dim)
            self.out_patch = UnPatch(patch_size, dim, input_dim)
        self.time_emb = TimestepEmbedding(dim)
        if double_t:
            self.r_emb = TimestepEmbedding(dim)
        if shared_adaln:
            self.shared_adaln_attn = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim * 4),
                nn.Mish(),
                nn.Linear(dim * 4, dim * 3),
            )
            nn.init.constant_(self.shared_adaln_attn[-1].bias, 0)
            nn.init.constant_(self.shared_adaln_attn[-1].weight, 0)
            self.shared_adaln_xattn = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim * 4),
                nn.Mish(),
                nn.Linear(dim * 4, dim * 3),
            )
            nn.init.constant_(self.shared_adaln_xattn[-1].bias, 0)
            nn.init.constant_(self.shared_adaln_xattn[-1].weight, 0)
            self.shared_adaln_ffw = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim * 4),
                nn.Mish(),
                nn.Linear(dim * 4, dim * 3),
            )
            nn.init.constant_(self.shared_adaln_ffw[-1].bias, 0)
            nn.init.constant_(self.shared_adaln_ffw[-1].weight, 0)
        if class_cond > 0:
            self.class_token = nn.Embedding(class_cond, dim)
        else:
            self.class_token = None
        if concat_ctx and ctx_dim is not None:
            self.ctx_proj = nn.Linear(ctx_dim, dim)
        else:
            self.ctx_proj = None
        if addon_info_embs_dim is not None:
            self.addon_info_embs_proj = nn.Sequential(
                nn.Linear(addon_info_embs_dim, dim), nn.Mish(), nn.Linear(dim, dim)
            )
            nn.init.constant_(self.addon_info_embs_proj[-1].bias, 0)
            nn.init.constant_(self.addon_info_embs_proj[-1].weight, 0)

        self.concat_ctx = concat_ctx
        self.shared_adaln = shared_adaln
        self.need_ctx = ctx_dim is not None
        self.ctx_dim = ctx_dim
        self.ctx_size = ctx_size
        self.grad_ckpt = False
        self.num_loops = 1

        self.num_prev_tread_layers = len(self.prev_tread_trns.blocks) if self.use_tread else 0
        self.num_backbone_layers = sum(len(b) for b in self.backbone.enc_blocks) + sum(
            len(b) for b in self.backbone.dec_blocks
        )
        self.num_post_tread_layers = len(self.post_tread_trns.blocks) if self.use_tread else 0
        self.total_transformer_layers = (
            self.num_prev_tread_layers + self.num_backbone_layers + self.num_post_tread_layers
        )
        if tag_ple_config is not None:
            self.tag_ple_mask = bool(tag_ple_config.get("use_mask", False))
            self.tag_ple = TagPLEEmbedder(
                vocab_size=int(tag_ple_config.get("vocab_size", 65536)),
                num_layers=self.total_transformer_layers,
                dim=dim,
                d_ple=int(tag_ple_config.get("d_ple", 256)),
                d_base=int(tag_ple_config.get("d_base", 256)),
                sparse=bool(tag_ple_config.get("sparse", False)),
            )
        else:
            self.tag_ple_mask = False
            self.tag_ple = None

        self.reg_cls_dim = int(reg_cls_dim or 0)
        if self.reg_cls_dim > 0:
            # REG (arXiv:2507.01467) CLS entanglement projection + AdaLN zero-init x-prediction head
            self.reg_cls_in = nn.Sequential(
                nn.Linear(self.reg_cls_dim, dim, bias=True),
                nn.LayerNorm(dim, eps=1e-6),
            )
            nn.init.xavier_uniform_(self.reg_cls_in[0].weight)
            nn.init.zeros_(self.reg_cls_in[0].bias)
            self.reg_cls_pos = nn.Parameter(torch.zeros(1, 1, dim))
            self.reg_cls_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.reg_cls_adaln = nn.Sequential(
                nn.SiLU(),
                nn.Linear(dim, 2 * dim, bias=True),
            )
            nn.init.zeros_(self.reg_cls_adaln[-1].weight)
            nn.init.zeros_(self.reg_cls_adaln[-1].bias)
            self.reg_cls_out = nn.Linear(dim, self.reg_cls_dim, bias=True)
            nn.init.zeros_(self.reg_cls_out.weight)
            nn.init.zeros_(self.reg_cls_out.bias)
        else:
            self.reg_cls_in = None
            self.reg_cls_pos = None
            self.reg_cls_norm = None
            self.reg_cls_adaln = None
            self.reg_cls_out = None

        self.init_weight()
        if self.mmdit_layers > 0:
            self.clone_mmdit_txt_from_img()

    def _decode_reg_cls(self, cls_hidden: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        c_emb = t_emb[:, 0] if t_emb.ndim == 3 else t_emb
        shift, scale = self.reg_cls_adaln(c_emb).chunk(2, dim=-1)
        h_cls = self.reg_cls_norm(cls_hidden) * (1.0 + scale) + shift
        return self.reg_cls_out(h_cls)

    def clone_mmdit_txt_from_img(self) -> int:
        """Clone image-stream weights into text-stream weights on all MMDiT blocks (0.0 Step-0 loss)."""
        count = 0
        for mod in self.modules():
            if isinstance(mod, MMDiTBlock):
                mod.clone_img_to_txt()
                count += 1
        return count

    def init_weight(self):
        if isinstance(self.out_patch.proj, nn.Linear):
            nn.init.normal_(
                self.out_patch.proj.weight,
                mean=0.0,
                std=1 / self.out_patch.proj.in_features**2,
            )

    def set_grad_ckpt(self, grad_ckpt):
        """grad_ckpt: False | True | 'half' (selective every-2nd-block checkpointing)."""
        self.backbone.grad_ckpt = grad_ckpt
        self.grad_ckpt = grad_ckpt
        if self.use_tread:
            self.prev_tread_trns.grad_ckpt = grad_ckpt
            self.post_tread_trns.grad_ckpt = grad_ckpt

    def enable_looping(self, num_loops: int = 1, use_xsa: bool = True) -> dict:
        """
        Auto-adapt XUDiT backbone to Looped-DiT Option 1 (`middle_dec` [Pre A, Looped B, Post C])
        with parameter-free Exclusive Self-Attention (XSA) inside Looped B. Call before `compile_blocks`.
        """
        info = self.backbone.configure_middle_dec_looping(num_loops=num_loops, use_xsa=use_xsa)
        self.num_loops = info["num_loops"]
        pre_blocks = self.num_prev_tread_layers + self.backbone.enc_total_blocks
        post_blocks = info["post_dec_blocks"] + self.num_post_tread_layers
        eff_depth = pre_blocks + info["loop_blocks"] * self.num_loops + post_blocks if self.num_loops > 1 else self.total_transformer_layers
        info["pre_blocks"] = pre_blocks
        info["post_blocks"] = post_blocks
        info["effective_depth"] = eff_depth
        return info

    def set_xsa_alpha(self, alpha: float):
        """Smoothly scale XSA modulation strength (0.0 = off, 1.0 = full XSA; zero compile recompiles)."""
        self.backbone.set_xsa_alpha(alpha)

    def compile_blocks(
        self,
        mode: str = "default",
        dynamic: bool = True,
        activation_memory_budget: float | None = None,
    ):
        """
        Compile individual TransformerBlocks with symbolic sequence lengths (`dynamic=True`),
        raised Dynamo cache limit, and optional PyTorch Auto-SAC (`activation_memory_budget` in
        `[0.0, 1.0]`, set via `torch._functorch.config` per pytorch/pytorch#161650).
        """
        from torch import _dynamo
        if activation_memory_budget is not None:
            from torch._functorch import config as functorch_config
            functorch_config.activation_memory_budget = float(activation_memory_budget)
        _dynamo.config.cache_size_limit = max(getattr(_dynamo.config, "cache_size_limit", 8), 64)
        if hasattr(_dynamo.config, "accumulated_cache_size_limit"):
            _dynamo.config.accumulated_cache_size_limit = max(
                _dynamo.config.accumulated_cache_size_limit, 256
            )
        for blocks in self.backbone.enc_blocks:
            for i, blk in enumerate(blocks):
                blocks[i] = torch.compile(blk, mode=mode, dynamic=dynamic)
        for blocks in self.backbone.dec_blocks:
            for i, blk in enumerate(blocks):
                blocks[i] = torch.compile(blk, mode=mode, dynamic=dynamic)
        if self.use_tread:
            for i, blk in enumerate(self.prev_tread_trns.blocks):
                self.prev_tread_trns.blocks[i] = torch.compile(blk, mode=mode, dynamic=dynamic)
            for i, blk in enumerate(self.post_tread_trns.blocks):
                self.post_tread_trns.blocks[i] = torch.compile(blk, mode=mode, dynamic=dynamic)
        return self

    @staticmethod
    def _stratified_grid_tread_indices(
        n: int,
        grid_h: int,
        grid_w: int,
        rate: float,
        grid_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Stratified `grid_size x grid_size` grid token drop:
        Partitions the 2D token grid into `g x g` cells (plus exact edge strips when
        `grid_h` or `grid_w` is not divisible by `g`, e.g. 32x42) and keeps a uniform
        random fraction `1 - rate` inside EVERY cell so no large blind holes form.
        Zero CPU-GPU syncs and exact disjoint partition of `[0, grid_h * grid_w)`.
        """
        g = grid_size
        idx2d = torch.arange(grid_h * grid_w, device=device, dtype=torch.long).view(grid_h, grid_w)
        bh, rh = divmod(grid_h, g)
        bw, rw = divmod(grid_w, g)

        def _sample_region(region: torch.Tensor, ch: int, cw: int) -> tuple[torch.Tensor, torch.Tensor]:
            nr = region.size(0) // ch
            nc = region.size(1) // cw
            cell_size = ch * cw
            cells = region.view(nr, ch, nc, cw).permute(0, 2, 1, 3).reshape(nr * nc, cell_size)
            k_keep = max(1, cell_size - int(round(cell_size * rate)))
            perm = torch.rand(n, nr * nc, cell_size, device=device).argsort(dim=-1)
            shuf = torch.gather(cells.unsqueeze(0).expand(n, -1, -1), 2, perm)
            return shuf[:, :, :k_keep].reshape(n, -1), shuf[:, :, k_keep:].reshape(n, -1)

        if rh == 0 and rw == 0:
            return _sample_region(idx2d, g, g)

        keeps: list[torch.Tensor] = []
        drops: list[torch.Tensor] = []
        if bh > 0 and bw > 0:
            k, d = _sample_region(idx2d[: bh * g, : bw * g], g, g)
            keeps.append(k)
            drops.append(d)
        if bh > 0 and rw > 0:
            k, d = _sample_region(idx2d[: bh * g, bw * g :], g, rw)
            keeps.append(k)
            drops.append(d)
        if rh > 0 and bw > 0:
            k, d = _sample_region(idx2d[bh * g :, : bw * g], rh, g)
            keeps.append(k)
            drops.append(d)
        if rh > 0 and rw > 0:
            k, d = _sample_region(idx2d[bh * g :, bw * g :], rh, rw)
            keeps.append(k)
            drops.append(d)
        return torch.cat(keeps, dim=1), torch.cat(drops, dim=1)

    def forward(
        self,
        x,
        t,
        ctx=None,
        pos_map=None,
        r=None,
        addon_info=None,
        tread_rate=None,
        return_enc_out=False,
        tag_ids=None,
        num_loops=None,
        return_loop_preds=False,
        reg_cls=None,
    ):
        n, c, h, w = x.size()
        t = t.reshape(n, -1)
        x, pos_map = self.in_patch(x, pos_map)
        x = x.contiguous()
        if pos_map is None:
            pos_map = (
                make_axial_pos(
                    h // self.patch_size,
                    w // self.patch_size,
                    dtype=x.dtype,
                    device=x.device,
                )
                .unsqueeze(0)
                .expand(n, -1, -1)
            )
        t_emb = self.time_emb(t)
        if r is not None:
            t_emb = t_emb + self.r_emb((t - r.reshape(n, -1)))
        if self.class_token is not None and ctx is not None:
            if ctx.ndim == 1:
                ctx = ctx[:, None]
            t_emb = t_emb + self.class_token(ctx)
            ctx = None
        if addon_info is not None:
            if addon_info.ndim == 1:
                # [B] -> [B, 1] for single value info
                addon_info = addon_info[:, None]
            # [B, D] -> [B, 1, D] for t_emb shape
            addon_embs = self.addon_info_embs_proj(addon_info)[:, None]
            t_emb = t_emb + addon_embs
        if ctx == None and self.need_ctx:
            ctx = torch.zeros(n, self.ctx_size, self.ctx_dim, device=x.device)

        if self.shared_adaln:
            shared_adaln_state = [
                self.shared_adaln_attn(t_emb).chunk(3, dim=-1),
                self.shared_adaln_xattn(t_emb).chunk(3, dim=-1),
                self.shared_adaln_ffw(t_emb).chunk(3, dim=-1),
            ]
        else:
            shared_adaln_state = None

        length = x.size(1)
        has_reg_cls = reg_cls is not None
        if has_reg_cls:
            if self.reg_cls_dim <= 0:
                raise ValueError("reg_cls was passed to XUDiT.forward(), but reg_cls_dim == 0.")
            if reg_cls.ndim == 1:
                reg_cls = reg_cls.unsqueeze(0).expand(n, -1)
            cls_tok = self.reg_cls_in(reg_cls.to(dtype=x.dtype)).unsqueeze(1) + self.reg_cls_pos.to(
                dtype=x.dtype
            )
            # Place REG CLS at index `length` (between spatial patches and text ctx) so:
            #   1) MMDiT keeps CLS inside the image stream (`txt_len` counts only ctx + tags)
            #   2) TREAD `keep_img/drop_img` only sample [0..length-1], so CLS is NEVER dropped
            x = torch.cat([x, cls_tok], dim=1)
            if pos_map is not None:
                pos_map = torch.cat(
                    [
                        pos_map,
                        torch.zeros(n, 1, pos_map.size(2), device=x.device, dtype=pos_map.dtype),
                    ],
                    dim=1,
                )

        if self.ctx_proj is not None:
            ctx = self.ctx_proj(ctx)
            x = torch.cat([x, ctx], dim=1)
            if pos_map is not None:
                pos_map = torch.cat(
                    [
                        pos_map,
                        torch.zeros(n, ctx.size(1), pos_map.size(2), device=x.device, dtype=pos_map.dtype),
                    ],
                    dim=1,
                )
            ctx = None

        ple_state_prev = None
        ple_state_bb = None
        ple_state_post = None
        full_x_mask = None
        tag_key_bias = None
        k_tags = 0
        if self.tag_ple is not None and tag_ids is not None:
            x_tags, ple_all, tag_valid = self.tag_ple.embed(tag_ids, x.dtype)
            k_tags = tag_ids.size(1)
            x = torch.cat([x, x_tags], dim=1)
            if pos_map is not None:
                pos_map = torch.cat(
                    [
                        pos_map,
                        torch.zeros(n, k_tags, pos_map.size(2), device=x.device, dtype=pos_map.dtype),
                    ],
                    dim=1,
                )
            if self.tag_ple_mask:
                # Optional strict additive key-padding mask [B, 1, N] (disables FlashAttention-2).
                # Default (use_mask=False) keeps mask=None so all 24 attention layers stay on
                # FlashAttention-2 while <pad> tag slots stay zero-initialized & un-injected,
                # matching how XUDiT already handles Qwen3 padding tokens.
                tag_key_bias = torch.zeros(n, 1, k_tags, device=x.device, dtype=x.dtype).masked_fill(
                    tag_ids.unsqueeze(1) == 0, float("-inf")
                )
                non_tag_len = x.size(1) - k_tags
                full_x_mask = torch.cat(
                    [torch.zeros(n, 1, non_tag_len, device=x.device, dtype=x.dtype), tag_key_bias],
                    dim=2,
                )
            ple_state_prev = (self.tag_ple.injectors, ple_all, tag_valid, 0, k_tags)
            ple_state_bb = (
                self.tag_ple.injectors,
                ple_all,
                tag_valid,
                self.num_prev_tread_layers,
                k_tags,
            )
            ple_state_post = (
                self.tag_ple.injectors,
                ple_all,
                tag_valid,
                self.num_prev_tread_layers + self.num_backbone_layers,
                k_tags,
            )

        full_length = x.size(1)
        txt_len = full_length - length - (1 if has_reg_cls else 0)
        xt_selection_length = length
        bb_x_mask = full_x_mask
        if self.use_tread:
            x = self.prev_tread_trns(
                x,
                ctx=ctx,
                x_mask=full_x_mask,
                pos_map=pos_map,
                y=t_emb,
                shared_adaln=shared_adaln_state,
                ple_state=ple_state_prev,
                txt_len=txt_len,
            )
            rate = tread_rate if tread_rate is not None else (self.dropout_ratio if self.training else 0.0)
            if rate and rate > 0.0:
                d = x.size(2)
                grid_h = h // self.patch_size
                grid_w = w // self.patch_size
                if self.tread_grid_size > 1 and grid_h * grid_w == length and grid_h >= self.tread_grid_size and grid_w >= self.tread_grid_size:
                    keep_img, drop_img = self._stratified_grid_tread_indices(
                        n, grid_h, grid_w, float(rate), self.tread_grid_size, x.device
                    )
                    xt_selection_length = keep_img.size(1)
                else:
                    xt_selection_length = length - int(length * rate)
                    # Static-shape batched permutation on GPU (zero CPU-GPU sync & torch.compile safe)
                    perm = torch.rand(n, length, device=x.device).argsort(dim=1)
                    keep_img = perm[:, :xt_selection_length]
                    drop_img = perm[:, xt_selection_length:]

                if full_length > length:
                    ctx_idx = torch.arange(length, full_length, device=x.device).unsqueeze(0).expand(n, -1)
                    keep_idx = torch.cat([keep_img, ctx_idx], dim=1)
                else:
                    keep_idx = keep_img

                dropped_part = torch.gather(x, 1, drop_img.unsqueeze(-1).expand(-1, -1, d))
                x = torch.gather(x, 1, keep_idx.unsqueeze(-1).expand(-1, -1, d))
                raw_pos_map = pos_map
                if pos_map is not None:
                    pos_map = torch.gather(
                        pos_map, 1, keep_idx.unsqueeze(-1).expand(-1, -1, pos_map.size(2))
                    )
                if tag_key_bias is not None:
                    bb_non_tag_len = x.size(1) - k_tags
                    bb_x_mask = torch.cat(
                        [torch.zeros(n, 1, bb_non_tag_len, device=x.device, dtype=x.dtype), tag_key_bias],
                        dim=2,
                    )
                did_tread = True
            else:
                did_tread = False
        want_loop_preds = bool(return_loop_preds and self.backbone.loop_dec_end > self.backbone.loop_dec_start)
        backbone_out = self.backbone(
            x,
            ctx=ctx,
            x_mask=bb_x_mask,
            pos_map=pos_map,
            y=t_emb,
            shared_adaln=shared_adaln_state,
            return_enc_out=return_enc_out,
            ple_state=ple_state_bb,
            txt_len=txt_len,
            num_loops=num_loops,
            return_loop_states=want_loop_preds,
        )
        if return_enc_out:
            backbone_out, enc_out = backbone_out

        post_pos_map = raw_pos_map if (self.use_tread and did_tread) else pos_map

        def _decode_post(bb_tensor):
            if self.use_tread:
                if did_tread:
                    d_feat = bb_tensor.size(2)
                    out_t = torch.empty(
                        n, full_length, d_feat, device=bb_tensor.device, dtype=bb_tensor.dtype
                    )
                    out_t.scatter_(1, drop_img.unsqueeze(-1).expand(-1, -1, d_feat), dropped_part.to(out_t.dtype))
                    out_t.scatter_(1, keep_idx.unsqueeze(-1).expand(-1, -1, d_feat), bb_tensor)
                else:
                    out_t = bb_tensor
                out_t = self.post_tread_trns(
                    out_t,
                    ctx=ctx,
                    x_mask=full_x_mask,
                    pos_map=post_pos_map,
                    y=t_emb,
                    shared_adaln=shared_adaln_state,
                    ple_state=ple_state_post,
                    txt_len=txt_len,
                )
            else:
                out_t = bb_tensor
            out_img = self.out_patch(out_t[:, :length], h, w)
            if has_reg_cls:
                out_cls = self._decode_reg_cls(out_t[:, length], t_emb)
                return out_img, out_cls
            return out_img

        if want_loop_preds:
            decoded = [_decode_post(bo) for bo in backbone_out]
            if has_reg_cls:
                out = ([d[0] for d in decoded], [d[1] for d in decoded])
            else:
                out = decoded
        else:
            out = _decode_post(backbone_out)

        if return_enc_out:
            ret_len = xt_selection_length if (self.use_tread and did_tread) else length
            return out, enc_out[:, :ret_len]
        return out
