import math
import torch
import torch.nn as nn

from .layers import SwiGLU
from .attention import SelfAttention, CrossAttention, apply_xsa
from .norm import RMSNorm
from .adaln import AdaLN


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim,
        ctx_dim,
        heads,
        dim_head,
        mlp_dim,
        pos_dim,
        use_adaln=False,
        use_shared_adaln=False,
        ctx_from_self=False,
        norm_layer=RMSNorm,
    ):
        super().__init__()
        self.use_adaln = use_adaln
        self.attn = SelfAttention(dim, heads, dim_head, pos_dim)
        if ctx_dim is None:
            self.xattn_pre_norm = None
            self.xattn = None
        else:
            self.ctx_from_self = ctx_from_self
            self.xattn = CrossAttention(dim, ctx_dim, heads, dim_head, pos_dim)
        self.mlp = SwiGLU(dim, mlp_dim, dim)

        if self.use_adaln:
            self.attn_pre_norm = AdaLN(
                dim, dim, norm_layer=norm_layer, shared=use_shared_adaln
            )
            self.mlp_pre_norm = AdaLN(
                dim, dim, norm_layer=norm_layer, shared=use_shared_adaln
            )
            if self.xattn is not None:
                self.xattn_pre_norm = AdaLN(
                    dim, dim, norm_layer=norm_layer, shared=use_shared_adaln
                )
        else:
            self.attn_pre_norm = norm_layer(dim)
            self.mlp_pre_norm = norm_layer(dim)
            if self.xattn is not None:
                self.xattn_pre_norm = norm_layer(dim)

    def forward(
        self,
        x,
        ctx,
        pos_map=None,
        ctx_pos_map=None,
        y=None,
        x_mask=None,
        ctx_mask=None,
        shared_adaln=None,
    ):
        y = [y] if y is not None else []
        y = y if shared_adaln is None else [y[0], shared_adaln[0]]
        x, gate = self.attn_pre_norm(x, *y)
        x = x + self.attn(x, pos_map, mask=x_mask) * gate

        if self.xattn is not None:
            if shared_adaln is not None:
                y[1] = shared_adaln[1]
            x, gate = self.xattn_pre_norm(x, *y)
            if self.ctx_from_self:
                ctx_mask = x_mask
            x = x + self.xattn(x, ctx, pos_map, ctx_pos_map, mask=ctx_mask) * gate

        if shared_adaln is not None:
            y[1] = shared_adaln[-1]
        x, gate = self.mlp_pre_norm(x, *y)
        x = x + self.mlp(x) * gate
        return x


class MMDiTBlock(nn.Module):
    """
    Double-Stream Multimodal DiT (MMDiT) Block for `XUDiT`.

    Splits `[x_img, x_txt]` (trailing `txt_len` tokens) into separate image and text
    weights (`AdaLN`, `qkv`, `out`, `SwiGLU`, and optional skip `xattn`) connected via
    one joint FlashAttention-2 / SDPA call.

    Image-stream parameter names match `TransformerBlock` 1-for-1, so calling
    `clone_img_to_txt()` after loading pretrained single-stream `XUDiT` weights yields
    exact 0.0 Step-0 quality loss (bit-for-bit functional identity).
    """

    is_mmdit = True

    def __init__(
        self,
        dim,
        ctx_dim,
        heads,
        dim_head,
        mlp_dim,
        pos_dim,
        use_adaln=False,
        use_shared_adaln=False,
        ctx_from_self=False,
        norm_layer=RMSNorm,
        context_pre_only=False,
        separate_attn=True,
    ):
        super().__init__()
        self.use_adaln = use_adaln
        self.context_pre_only = context_pre_only
        self.ctx_from_self = ctx_from_self
        self.separate_attn = separate_attn

        # Image stream (exact same names as TransformerBlock for 1:1 pretrained weight loading)
        self.attn = SelfAttention(dim, heads, dim_head, pos_dim)
        if ctx_dim is None:
            self.xattn_pre_norm = None
            self.xattn = None
        else:
            self.xattn = CrossAttention(dim, ctx_dim, heads, dim_head, pos_dim)
        self.mlp = SwiGLU(dim, mlp_dim, dim)

        if self.use_adaln:
            self.attn_pre_norm = AdaLN(
                dim, dim, norm_layer=norm_layer, shared=use_shared_adaln
            )
            self.mlp_pre_norm = AdaLN(
                dim, dim, norm_layer=norm_layer, shared=use_shared_adaln
            )
            if self.xattn is not None:
                self.xattn_pre_norm = AdaLN(
                    dim, dim, norm_layer=norm_layer, shared=use_shared_adaln
                )
        else:
            self.attn_pre_norm = norm_layer(dim)
            self.mlp_pre_norm = norm_layer(dim)
            if self.xattn is not None:
                self.xattn_pre_norm = norm_layer(dim)

        # Text stream (cloned from image stream at Step 0 for exact identity)
        self.attn_txt_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.attn_pre_norm_txt = (
            AdaLN(dim, dim, norm_layer=norm_layer, shared=use_shared_adaln)
            if self.use_adaln
            else norm_layer(dim)
        )
        if not context_pre_only:
            self.attn_txt_out = nn.Linear(dim, dim)
            self.mlp_txt = SwiGLU(dim, mlp_dim, dim)
            self.mlp_pre_norm_txt = (
                AdaLN(dim, dim, norm_layer=norm_layer, shared=use_shared_adaln)
                if self.use_adaln
                else norm_layer(dim)
            )
            if self.xattn is not None and ctx_from_self:
                self.xattn_pre_norm_txt = (
                    AdaLN(dim, dim, norm_layer=norm_layer, shared=use_shared_adaln)
                    if self.use_adaln
                    else norm_layer(dim)
                )
                self.xattn_txt_q = nn.Linear(dim, dim, bias=False)
                self.xattn_txt_kv = nn.Linear(ctx_dim, dim * 2, bias=False)
                self.xattn_txt_out = nn.Linear(dim, dim)
            else:
                self.xattn_pre_norm_txt = None
                self.xattn_txt_q = None
                self.xattn_txt_kv = None
                self.xattn_txt_out = None
        else:
            self.attn_txt_out = None
            self.mlp_txt = None
            self.mlp_pre_norm_txt = None
            self.xattn_pre_norm_txt = None
            self.xattn_txt_q = None
            self.xattn_txt_kv = None
            self.xattn_txt_out = None

    @torch.no_grad()
    def clone_img_to_txt(self):
        """Clone image-stream weights into text-stream weights for exact Step-0 identity."""
        self.attn_pre_norm_txt.load_state_dict(self.attn_pre_norm.state_dict())
        self.attn_txt_qkv.load_state_dict(self.attn.qkv.state_dict())
        if not self.context_pre_only:
            self.attn_txt_out.load_state_dict(self.attn.out.state_dict())
            self.mlp_pre_norm_txt.load_state_dict(self.mlp_pre_norm.state_dict())
            self.mlp_txt.load_state_dict(self.mlp.state_dict())
            if self.xattn is not None and self.xattn_pre_norm_txt is not None:
                self.xattn_pre_norm_txt.load_state_dict(self.xattn_pre_norm.state_dict())
                self.xattn_txt_q.load_state_dict(self.xattn.q.state_dict())
                self.xattn_txt_kv.load_state_dict(self.xattn.kv.state_dict())
                self.xattn_txt_out.load_state_dict(self.xattn.out.state_dict())

    @staticmethod
    def _prep_mask(mask, q, b: int, h: int, n_q: int, n_kv: int):
        if mask is None:
            return None
        if mask.ndim == 2:
            mask = mask[None, None]
        elif mask.ndim == 3:
            mask = mask[:, None]
        if n_kv % 8:
            align_n = math.ceil(n_kv / 8) * 8
            mask_align = torch.empty(
                *mask.shape[:3], align_n, device=mask.device, dtype=mask.dtype
            )
            mask_align[..., :n_kv] = mask
            return mask_align.to(q).expand(b, h, n_q, align_n)[..., :n_kv]
        return mask.to(q).expand(b, h, n_q, n_kv)

    def _txt_self_attn(self, x_txt, pos_map=None, mask=None):
        b, n_txt, _ = x_txt.shape
        h = self.attn.n_heads
        q, k, v = self.attn_txt_qkv(x_txt).chunk(3, dim=-1)
        if pos_map is not None:
            q = self.attn.rope(q.reshape(b, n_txt, h, -1).transpose(1, 2), pos_map)
            k = self.attn.rope(k.reshape(b, n_txt, h, -1).transpose(1, 2), pos_map)
            v = v.reshape(b, n_txt, h, -1)
            if self.attn.xformers:
                q = q.transpose(1, 2)
                k = k.transpose(1, 2)
            else:
                v = v.transpose(1, 2)
        else:
            q, k, v = map(lambda t: t.reshape(b, n_txt, h, -1), (q, k, v))
            if not self.attn.xformers:
                q = q.transpose(1, 2)
                k = k.transpose(1, 2)
                v = v.transpose(1, 2)
        attn_mask = self._prep_mask(mask, q, b, h, n_txt, n_txt)
        attn = self.attn.attn(q, k, v, attn_mask)
        if self.attn.use_xsa:
            attn = apply_xsa(attn, v, self.attn.xsa_alpha)
        if not self.attn.xformers:
            attn = attn.transpose(1, 2)
        return self.attn_txt_out(attn.reshape(b, n_txt, h * self.attn.head_dim))

    def _joint_self_attn(self, x_img, x_txt, pos_map=None, mask=None):
        b, n_img, _ = x_img.shape
        n_txt = x_txt.shape[1]
        n = n_img + n_txt
        h = self.attn.n_heads

        q_i, k_i, v_i = self.attn.qkv(x_img).chunk(3, dim=-1)
        q_t, k_t, v_t = self.attn_txt_qkv(x_txt).chunk(3, dim=-1)
        q = torch.cat([q_i, q_t], dim=1)
        k = torch.cat([k_i, k_t], dim=1)
        v = torch.cat([v_i, v_t], dim=1)

        if pos_map is not None:
            q = self.attn.rope(q.reshape(b, n, h, -1).transpose(1, 2), pos_map)
            k = self.attn.rope(k.reshape(b, n, h, -1).transpose(1, 2), pos_map)
            v = v.reshape(b, n, h, -1)
            if self.attn.xformers:
                q = q.transpose(1, 2)
                k = k.transpose(1, 2)
            else:
                v = v.transpose(1, 2)
        else:
            q, k, v = map(lambda t: t.reshape(b, n, h, -1), (q, k, v))
            if not self.attn.xformers:
                q = q.transpose(1, 2)
                k = k.transpose(1, 2)
                v = v.transpose(1, 2)

        attn_mask = self._prep_mask(mask, q, b, h, n, n)
        attn = self.attn.attn(q, k, v, attn_mask)
        if self.attn.use_xsa:
            attn = apply_xsa(attn, v, self.attn.xsa_alpha)
        if not self.attn.xformers:
            attn = attn.transpose(1, 2)
        attn = attn.reshape(b, n, h * self.attn.head_dim)
        return attn[:, :n_img], attn[:, n_img:]

    def _joint_skip_xattn(self, x_img, x_txt, ctx_img, ctx_txt, pos_map=None, ctx_pos_map=None, mask=None):
        b, n_img, _ = x_img.shape
        n_txt = x_txt.shape[1]
        n = n_img + n_txt
        ctx_n = ctx_img.shape[1] + ctx_txt.shape[1]
        h = self.xattn.n_heads

        q = torch.cat([self.xattn.q(x_img), self.xattn_txt_q(x_txt)], dim=1)
        k_i, v_i = self.xattn.kv(ctx_img).chunk(2, dim=-1)
        k_t, v_t = self.xattn_txt_kv(ctx_txt).chunk(2, dim=-1)
        k = torch.cat([k_i, k_t], dim=1)
        v = torch.cat([v_i, v_t], dim=1)

        if pos_map is not None:
            q = self.xattn.rope(q.reshape(b, n, h, -1).transpose(1, 2), pos_map)
            q = q if not self.xattn.xformers else q.transpose(1, 2)
        else:
            q = q.reshape(b, n, h, -1)
            q = q if self.xattn.xformers else q.transpose(1, 2)
        if ctx_pos_map is not None:
            k = self.xattn.rope(k.reshape(b, ctx_n, h, -1).transpose(1, 2), ctx_pos_map)
            k = k if not self.xattn.xformers else k.transpose(1, 2)
        else:
            k = k.reshape(b, ctx_n, h, -1)
            k = k if self.xattn.xformers else k.transpose(1, 2)
        v = v.reshape(b, ctx_n, h, -1)
        v = v if self.xattn.xformers else v.transpose(1, 2)

        attn_mask = self._prep_mask(mask, q, b, h, n, ctx_n)
        attn = self.xattn.attn(q, k, v, attn_mask)
        if not self.xattn.xformers:
            attn = attn.transpose(1, 2)
        attn = attn.reshape(b, n, h * self.xattn.head_dim)
        return attn[:, :n_img], attn[:, n_img:]

    def forward(
        self,
        x,
        ctx,
        pos_map=None,
        ctx_pos_map=None,
        y=None,
        x_mask=None,
        ctx_mask=None,
        shared_adaln=None,
        txt_len: int = 0,
    ):
        y_a = [y] if y is not None else []
        y_a = y_a if shared_adaln is None else [y_a[0], shared_adaln[0]]

        if txt_len <= 0:
            x, gate = self.attn_pre_norm(x, *y_a)
            x = x + self.attn(x, pos_map, mask=x_mask) * gate
            if self.xattn is not None:
                y_x = y_a if shared_adaln is None else [y_a[0], shared_adaln[1]]
                x, gate = self.xattn_pre_norm(x, *y_x)
                if self.ctx_from_self:
                    ctx_mask = x_mask
                x = x + self.xattn(x, ctx, pos_map, ctx_pos_map, mask=ctx_mask) * gate
            y_m = y_a if shared_adaln is None else [y_a[0], shared_adaln[-1]]
            x, gate = self.mlp_pre_norm(x, *y_m)
            x = x + self.mlp(x) * gate
            return x

        n_img = x.size(1) - txt_len
        x_img = x[:, :n_img]
        x_txt = x[:, n_img:]

        # 1. Dual-stream pre-norm + self-attention (matches upstream XUDiT residual semantics)
        x_img, gate_img = self.attn_pre_norm(x_img, *y_a)
        if self.separate_attn:
            pos_img = pos_map[:, :n_img] if pos_map is not None else None
            pos_txt = pos_map[:, n_img:] if pos_map is not None else None
            mask_txt = x_mask[..., n_img:] if x_mask is not None else None
            x_img = x_img + self.attn(x_img, pos_img, mask=None) * gate_img
            if not self.context_pre_only:
                x_txt_norm, gate_txt = self.attn_pre_norm_txt(x_txt, *y_a)
                x_txt = x_txt_norm + self._txt_self_attn(x_txt_norm, pos_map=pos_txt, mask=mask_txt) * gate_txt
        else:
            x_txt_norm, gate_txt = self.attn_pre_norm_txt(x_txt, *y_a)
            attn_img, attn_txt = self._joint_self_attn(x_img, x_txt_norm, pos_map=pos_map, mask=x_mask)
            x_img = x_img + self.attn.out(attn_img) * gate_img
            if not self.context_pre_only:
                x_txt = x_txt_norm + self.attn_txt_out(attn_txt) * gate_txt

        # 2. Optional cross-attention (decoder skip blocks if mmdit_layers > 5)
        if self.xattn is not None:
            y_x = y_a if shared_adaln is None else [y_a[0], shared_adaln[1]]
            if self.ctx_from_self:
                ctx_mask = x_mask
            if self.xattn_pre_norm_txt is not None and not self.context_pre_only:
                ctx_n_img = ctx.size(1) - txt_len
                x_img, gate_img = self.xattn_pre_norm(x_img, *y_x)
                x_txt, gate_txt = self.xattn_pre_norm_txt(x_txt, *y_x)
                xa_img, xa_txt = self._joint_skip_xattn(
                    x_img, x_txt, ctx[:, :ctx_n_img], ctx[:, ctx_n_img:],
                    pos_map=pos_map, ctx_pos_map=ctx_pos_map, mask=ctx_mask,
                )
                x_img = x_img + self.xattn.out(xa_img) * gate_img
                x_txt = x_txt + self.xattn_txt_out(xa_txt) * gate_txt
            else:
                x_joint = torch.cat([x_img, x_txt], dim=1)
                x_joint, gate = self.xattn_pre_norm(x_joint, *y_x)
                x_joint = x_joint + self.xattn(x_joint, ctx, pos_map, ctx_pos_map, mask=ctx_mask) * gate
                x_img, x_txt = x_joint[:, :n_img], x_joint[:, n_img:]

        # 3. Dual-stream SwiGLU MLP
        y_m = y_a if shared_adaln is None else [y_a[0], shared_adaln[-1]]
        x_img, gate_img = self.mlp_pre_norm(x_img, *y_m)
        x_img = x_img + self.mlp(x_img) * gate_img
        if not self.context_pre_only:
            x_txt, gate_txt = self.mlp_pre_norm_txt(x_txt, *y_m)
            x_txt = x_txt + self.mlp_txt(x_txt) * gate_txt

        return torch.cat([x_img, x_txt], dim=1)
