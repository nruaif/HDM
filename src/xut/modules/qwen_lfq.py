"""
Stage 2: Qwen3 -> 32 x 2^12 (4,096-vocab) CroCo-LFQ Autoregressive Visual Token Generator.

Architecture (`Qwen3LFQGenerator`):
  - Wraps `Qwen3Model` (loaded directly from `KBlueLeaf/HDM-xut-340M-anime/text_encoder`
    or `Qwen/Qwen3-0.6B`) with optional zero-dependency LoRA or full SFT.
  - Dedicated 4,096-code visual interface (38x lighter & faster than resizing the 152k
    text LM head, with zero probability mass wasted on text tokens):
      * `vis_bos`: learnable `[1, 1, H]` delimiter token appended after the text prompt.
      * `vis_bit_mlp` + `vis_code_emb` + `vis_slot_pos`: hybrid 12-bit LFQ binary MLP
        plus 4,096-entry codebook embedding + 32 slot embeddings so Qwen3 immediately
        exploits Hamming-neighbor LFQ bit geometry.
      * `vis_head`: `Linear(H, 4096)` exact 4,096-way visual token classifier.
      * `vis_bit_head`: `Linear(H, 12)` auxiliary per-bit BCE head for dense early
        supervision across all 12 orthogonal LFQ axes.
  - Uses LEFT-PADDED text prompts so the 32 visual positions ALWAYS occupy `[-32:]`
    for every item in the batch, enabling 100% vectorized teacher forcing AND fast
    batched KV-cache autoregressive generation with Classifier-Free Guidance (CFG).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3Model


class _LoRALinear(nn.Module):
    """Lightweight, zero-dependency LoRA wrapper around `nn.Linear`."""

    def __init__(self, base: nn.Linear, rank: int = 32, alpha: float = 64.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        a = self.lora_a.to(device=x.device, dtype=x.dtype)
        b = self.lora_b.to(device=x.device, dtype=x.dtype)
        delta = F.linear(F.linear(self.dropout(x), a), b) * self.scaling
        return out + delta


def _apply_lora_to_qwen(
    qwen: nn.Module,
    rank: int,
    alpha: float = 64.0,
    dropout: float = 0.05,
    targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
) -> int:
    qwen.requires_grad_(False)
    replaced = 0
    for mod in qwen.modules():
        for name, child in list(mod.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(mod, name, _LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
                replaced += 1
    return replaced


def _sample_top_k_top_p(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample `[B]` token indices from `[B, V]` logits."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    scaled = logits.float() / float(temperature)
    if top_k > 0 and top_k < scaled.size(-1):
        v, _ = torch.topk(scaled, top_k, dim=-1)
        scaled = scaled.masked_fill(scaled < v[:, -1:], float("-inf"))
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf"))
        scaled.scatter_(1, sorted_idx, sorted_logits)
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


class Qwen3LFQGenerator(nn.Module):
    """
    Autoregressive Text -> 32 x 2^12 CroCo-LFQ Token Generator built on Qwen3.
    """

    def __init__(
        self,
        qwen: Qwen3Model,
        num_tokens: int = 32,
        num_bits: int = 12,
        bit_aux_weight: float = 0.25,
        lora_rank: int = 0,
        lora_alpha: float = 64.0,
        lora_dropout: float = 0.05,
    ):
        super().__init__()
        self.qwen = qwen
        self.hidden_size = int(qwen.config.hidden_size)
        self.num_tokens = int(num_tokens)
        self.num_bits = int(num_bits)
        self.codebook_size = 1 << self.num_bits
        self.bit_aux_weight = float(bit_aux_weight)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.lora_dropout = float(lora_dropout)

        if self.lora_rank > 0:
            _apply_lora_to_qwen(
                self.qwen, rank=self.lora_rank, alpha=self.lora_alpha, dropout=self.lora_dropout
            )

        # Visual delimiter & hybrid factorized LFQ-bit + 4,096-codebook input embeddings
        self.vis_bos = nn.Parameter(torch.randn(1, 1, self.hidden_size) * 0.02)
        self.vis_slot_pos = nn.Parameter(torch.randn(1, self.num_tokens, self.hidden_size) * 0.02)
        self.vis_code_emb = nn.Embedding(self.codebook_size, self.hidden_size)
        nn.init.normal_(self.vis_code_emb.weight, std=0.02)
        self.vis_bit_mlp = nn.Sequential(
            nn.Linear(self.num_bits, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )

        # Dedicated 4,096-way visual output head + auxiliary 12-bit binary head
        self.vis_norm = nn.LayerNorm(self.hidden_size, eps=1e-6)
        self.vis_head = nn.Linear(self.hidden_size, self.codebook_size, bias=True)
        self.vis_bit_head = nn.Linear(self.hidden_size, self.num_bits, bias=True)

        self.register_buffer("_bit_shifts", torch.arange(self.num_bits, dtype=torch.int64), persistent=False)

    def get_config(self) -> dict:
        return {
            "num_tokens": self.num_tokens,
            "num_bits": self.num_bits,
            "bit_aux_weight": self.bit_aux_weight,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
        }

    def indices_to_bits01(self, indices: torch.Tensor) -> torch.Tensor:
        shifts = self._bit_shifts.to(device=indices.device)
        return ((indices.to(torch.int64).unsqueeze(-1) >> shifts) & 1).float()

    def embed_visual_codes(self, codes: torch.Tensor, slot_offset: int = 0) -> torch.Tensor:
        """
        Embed `[B, T]` visual token indices (for slots `slot_offset .. slot_offset + T - 1`)
        into Qwen3 hidden space `[B, T, H]`.
        """
        dtype = self.vis_head.weight.dtype
        bits_signed = (self.indices_to_bits01(codes) * 2.0 - 1.0).to(dtype=dtype)
        t = codes.size(1)
        pos = self.vis_slot_pos[:, slot_offset : slot_offset + t, :].to(device=codes.device, dtype=dtype)
        return self.vis_code_emb(codes.to(torch.long)).to(dtype=dtype) + self.vis_bit_mlp(bits_signed) + pos

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        target_codes: torch.Tensor,
        label_smoothing: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """
        Teacher-forced autoregressive forward pass (expects LEFT-PADDED `input_ids` & `attention_mask`).
        Args:
            input_ids: `[B, L_txt]` left-padded text token IDs.
            attention_mask: `[B, L_txt]` (`0` on left pad, `1` on text tokens).
            target_codes: `[B, 32]` ground-truth CroCo-LFQ codes in `[0..4095]`.
        """
        b, n_vis = target_codes.shape
        assert n_vis == self.num_tokens, f"Expected {self.num_tokens} visual tokens, got {n_vis}"

        txt_embeds = self.qwen.embed_tokens(input_ids)
        emb_dtype = txt_embeds.dtype
        bos = self.vis_bos.to(device=input_ids.device, dtype=emb_dtype).expand(b, 1, -1)
        if n_vis > 1:
            prev_vis = self.embed_visual_codes(target_codes[:, :-1], slot_offset=0).to(dtype=emb_dtype)
            vis_in = torch.cat([bos, prev_vis], dim=1)  # [B, 32, H]
        else:
            vis_in = bos

        full_embeds = torch.cat([txt_embeds, vis_in], dim=1)  # [B, L_txt + 32, H]
        vis_mask = torch.ones((b, n_vis), device=attention_mask.device, dtype=attention_mask.dtype)
        full_mask = torch.cat([attention_mask, vis_mask], dim=1)
        pos_ids = (full_mask.long().cumsum(dim=-1) - 1).clamp_min(0)

        out = self.qwen(
            inputs_embeds=full_embeds,
            attention_mask=full_mask,
            position_ids=pos_ids,
            use_cache=False,
        )
        h_vis = self.vis_norm(out.last_hidden_state[:, -n_vis:, :])  # [B, 32, H]

        logits = self.vis_head(h_vis)  # [B, 32, 4096]
        ce_loss = F.cross_entropy(
            logits.float().reshape(-1, self.codebook_size),
            target_codes.to(torch.long).reshape(-1),
            label_smoothing=float(label_smoothing),
        )

        tgt_bits01 = self.indices_to_bits01(target_codes)  # [B, 32, 12]
        bit_logits = self.vis_bit_head(h_vis)  # [B, 32, 12]
        bit_loss = F.binary_cross_entropy_with_logits(bit_logits.float(), tgt_bits01)
        total_loss = ce_loss + self.bit_aux_weight * bit_loss

        with torch.no_grad():
            pred_top1 = logits.argmax(dim=-1)
            top1_acc = (pred_top1 == target_codes).float().mean()
            top5 = logits.topk(min(5, self.codebook_size), dim=-1).indices
            top5_acc = (top5 == target_codes.unsqueeze(-1)).any(dim=-1).float().mean()
            pred_bits_from_code = self.indices_to_bits01(pred_top1)
            code_bit_acc = (pred_bits_from_code == tgt_bits01).float().mean()
            head_bit_acc = ((bit_logits > 0.0).float() == tgt_bits01).float().mean()

        return {
            "loss": total_loss,
            "ce_loss": ce_loss.detach(),
            "bit_loss": bit_loss.detach(),
            "logits": logits,
            "top1_acc": top1_acc,
            "top5_acc": top5_acc,
            "code_bit_acc": code_bit_acc,
            "head_bit_acc": head_bit_acc,
        }

    @torch.no_grad()
    def generate_codes(
        self,
        prompts: list[str],
        tokenizer,
        max_txt_len: int = 128,
        temperature: float = 0.9,
        top_k: int = 0,
        top_p: float = 0.95,
        cfg_scale: float = 1.5,
        seed: int | None = None,
    ) -> torch.Tensor:
        """
        Autoregressively generate `[B, 32]` discrete CroCo-LFQ token indices in `[0..4095]`
        from text prompts using KV-caching + optional Classifier-Free Guidance (CFG).
        """
        device = self.vis_bos.device
        emb_dtype = self.qwen.embed_tokens.weight.dtype
        b = len(prompts)
        use_cfg = abs(float(cfg_scale) - 1.0) > 1e-4

        prev_side = getattr(tokenizer, "padding_side", "right")
        tokenizer.padding_side = "left"
        try:
            all_prompts = list(prompts) + ([""] * b if use_cfg else [])
            toks = tokenizer(
                all_prompts,
                padding="longest",
                truncation=True,
                max_length=max_txt_len,
                return_tensors="pt",
            )
        finally:
            tokenizer.padding_side = prev_side

        inp_ids = toks.input_ids.to(device)
        attn_mask = toks.attention_mask.to(device)
        b_eff = inp_ids.size(0)

        gen = None
        if seed is not None:
            gen = torch.Generator(device=device).manual_seed(int(seed))

        # Prefill: [left-padded text tokens, <vis_bos>]
        txt_embeds = self.qwen.embed_tokens(inp_ids)
        bos = self.vis_bos.to(device=device, dtype=emb_dtype).expand(b_eff, 1, -1)
        cur_embeds = torch.cat([txt_embeds, bos], dim=1)
        cur_mask = torch.cat(
            [attn_mask, torch.ones((b_eff, 1), device=device, dtype=attn_mask.dtype)], dim=1
        )
        cur_pos = (cur_mask.long().cumsum(dim=-1) - 1).clamp_min(0)

        out = self.qwen(
            inputs_embeds=cur_embeds,
            attention_mask=cur_mask,
            position_ids=cur_pos,
            use_cache=True,
        )
        past_kv = out.past_key_values
        last_pos = cur_pos[:, -1:]  # [B_eff, 1]
        h_last = self.vis_norm(out.last_hidden_state[:, -1, :])  # [B_eff, H]

        generated: list[torch.Tensor] = []
        for step_idx in range(self.num_tokens):
            logits = self.vis_head(h_last)  # [B_eff, 4096]
            if use_cfg:
                c_logits, u_logits = logits[:b], logits[b:]
                logits = u_logits + float(cfg_scale) * (c_logits - u_logits)
            next_tok = _sample_top_k_top_p(
                logits, temperature=temperature, top_k=top_k, top_p=top_p, generator=gen
            )  # [B]
            generated.append(next_tok)

            if step_idx + 1 < self.num_tokens:
                tok_feed = torch.cat([next_tok, next_tok], dim=0) if use_cfg else next_tok
                step_emb = self.embed_visual_codes(tok_feed.unsqueeze(1), slot_offset=step_idx).to(dtype=emb_dtype)
                cur_mask = torch.cat(
                    [cur_mask, torch.ones((b_eff, 1), device=device, dtype=cur_mask.dtype)], dim=1
                )
                last_pos = last_pos + 1
                out = self.qwen(
                    inputs_embeds=step_emb,
                    attention_mask=cur_mask,
                    position_ids=last_pos,
                    past_key_values=past_kv,
                    use_cache=True,
                )
                past_kv = out.past_key_values
                h_last = self.vis_norm(out.last_hidden_state[:, -1, :])

        return torch.stack(generated, dim=1)  # [B, 32]


def save_qwen_lfq(
    model: Qwen3LFQGenerator,
    ckpt_path: str | Path,
    meta_extra: dict | None = None,
    save_dtype: torch.dtype | None = None,
):
    """Save trainable + full weights (when LoRA, saves LoRA + visual heads; full SFT saves full state_dict)."""
    from safetensors.torch import save_file

    ckpt_path = Path(ckpt_path)
    if model.lora_rank > 0:
        raw_sd = {
            k: v for k, v in model.state_dict().items()
            if (not k.startswith("qwen.")) or ("lora_" in k)
        }
    else:
        raw_sd = model.state_dict()
    clean_sd = {}
    for k, v in raw_sd.items():
        nk = k.replace("._orig_mod.", ".")
        t = v.detach().cpu()
        if save_dtype is not None and t.is_floating_point():
            t = t.to(dtype=save_dtype)
        clean_sd[nk] = t.contiguous()

    tmp = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    save_file(clean_sd, str(tmp))
    tmp.replace(ckpt_path)

    cfg = model.get_config()
    if meta_extra:
        cfg.update(meta_extra)
    cfg_path = ckpt_path.parent / "qwen_lfq_config.json"
    cfg_tmp = ckpt_path.parent / "qwen_lfq_config.json.tmp"
    cfg_tmp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    cfg_tmp.replace(cfg_path)


def load_qwen_lfq(
    ckpt_path: str | Path,
    qwen_repo: str = "KBlueLeaf/HDM-xut-340M-anime",
    qwen_subfolder: str = "text_encoder",
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    config_path: str | Path | None = None,
    eval_frozen: bool = True,
) -> Qwen3LFQGenerator:
    """Load a Stage-2 `Qwen3LFQGenerator` checkpoint (supports both full SFT and LoRA)."""
    from safetensors.torch import load_file

    ckpt_path = Path(ckpt_path)
    cfg_p = Path(config_path) if config_path else (ckpt_path.parent / "qwen_lfq_config.json")
    cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
    q_repo = cfg.get("qwen_repo", qwen_repo)
    q_sub = cfg.get("qwen_subfolder", qwen_subfolder)

    load_kwargs = {"torch_dtype": dtype}
    if q_sub:
        load_kwargs["subfolder"] = q_sub
    qwen = Qwen3Model.from_pretrained(q_repo, **load_kwargs)

    model = Qwen3LFQGenerator(
        qwen=qwen,
        num_tokens=int(cfg.get("num_tokens", 32)),
        num_bits=int(cfg.get("num_bits", 12)),
        bit_aux_weight=float(cfg.get("bit_aux_weight", 0.25)),
        lora_rank=int(cfg.get("lora_rank", 0)),
        lora_alpha=float(cfg.get("lora_alpha", 64.0)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
    )

    raw_sd = load_file(str(ckpt_path), device="cpu")
    clean_sd = {k.replace("._orig_mod.", "."): v for k, v in raw_sd.items()}
    strict = model.lora_rank == 0
    missing, unexpected = model.load_state_dict(clean_sd, strict=strict)
    if not strict:
        bad_missing = [k for k in missing if (not k.startswith("qwen.")) or ("lora_" in k)]
        assert not bad_missing and not unexpected, f"QwenLFQ LoRA load mismatch: missing={bad_missing}, unexpected={unexpected}"

    model = model.to(device=device, dtype=dtype)
    if eval_frozen:
        model.eval().requires_grad_(False)
    return model
