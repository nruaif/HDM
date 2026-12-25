"""
Patch Forcing (arXiv:2604.19141v1 — "Denoising, Fast and Slow: Difficulty-Aware Adaptive Sampling
for Image Generation") adapted for HDM's flow-matching convention:

  HDM convention:
    z_t = (1 - t) * z_0 + t * noise     (t = 0 is clean data, t = 1 is pure noise)
    v_target = noise - z_0              (ODE integrates from t = 1 -> 0: z_{k+1} = z_k + (t_{k+1} - t_k) * v)

  Paper convention relation: t_pf = 1 - t_hdm  (t_pf = 0 is noise, t_pf = 1 is clean data).

Includes:
  1. sample_ltg_timesteps:   Algorithm S2 Logit-Normal Truncated Gaussian per-patch sampler
  2. patch_forcing_nll_loss: Heteroscedastic NLL loss for the learned patch-difficulty head (logvar)
  3. sample_look_ahead:      Algorithm S1 Look-Ahead difficulty-aware sampler (with optional CFG)
  4. sample_dual_loop:       Dual-Loop difficulty-aware sampler (outer confident + inner uncertain steps)
"""
from __future__ import annotations

import torch


def sample_ltg_timesteps(
    batch_size: int,
    gh: int,
    gw: int,
    device: torch.device,
    loc: float = 0.0,
    scale: float = 1.0,
    std: float = 0.2,
    t_pf_max_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Algorithm S2: Logit-Normal Truncated Gaussian (LTG) per-patch timestep sampler.
    Returns HDM-convention timesteps `t_hdm` of shape [B, 1, gh, gw] in [0, 1]
    (where t_hdm = 1 is pure noise and t_hdm = 0 is clean data).
    """
    if t_pf_max_override is not None:
        t_pf_max = t_pf_max_override.reshape(batch_size).float().clamp(0.0, 1.0)
    else:
        z = torch.randn(batch_size, device=device, dtype=torch.float32) * float(scale) + float(loc)
        t_pf_max = torch.sigmoid(z)  # [B] in (0, 1): maximum clean information in sample

    if std <= 0.0:
        t_hdm = (1.0 - t_pf_max).view(batch_size, 1, 1, 1).expand(batch_size, 1, gh, gw).contiguous()
        return t_hdm

    std_eff = torch.minimum(t_pf_max * 0.5, torch.full_like(t_pf_max, float(std)))  # [B]
    t_pf_max_4d = t_pf_max.view(batch_size, 1, 1, 1)
    std_eff_4d = std_eff.view(batch_size, 1, 1, 1)

    eps = torch.randn((batch_size, 1, gh, gw), device=device, dtype=torch.float32)
    t_pf = t_pf_max_4d - eps.abs() * std_eff_4d
    neg_mask = t_pf < 0.0
    if neg_mask.any():
        rand_fill = torch.rand_like(t_pf) * t_pf_max_4d
        t_pf = torch.where(neg_mask, rand_fill, t_pf)

    return (1.0 - t_pf).clamp(0.0, 1.0)


def patch_forcing_nll_loss(
    v_pred: torch.Tensor,
    v_target: torch.Tensor,
    logvar: torch.Tensor,
    clamp_min: float = -10.0,
    clamp_max: float = 10.0,
) -> torch.Tensor:
    """
    Heteroscedastic NLL loss for the learned patch-difficulty head (Eq. in Sec. 3.2):
      -log N(v_GT | sg(v_pred), exp(logvar) * I) = 0.5 * (logvar + mse_per_patch * exp(-logvar)) + const
    Stop-gradient on v_pred ensures zero interference with the flow-matching velocity objective.
    """
    lv = logvar.float().clamp(clamp_min, clamp_max)  # [B, 1, H, W]
    mse_patch = (v_target.float() - v_pred.detach().float()).square().mean(dim=1, keepdim=True)  # [B, 1, H, W]
    nll = 0.5 * (lv + mse_patch * torch.exp(-lv))
    return nll.mean()


def _make_hdm_schedule(steps: int, shift: float, device: torch.device) -> torch.Tensor:
    """Descending HDM schedule t_hdm: 1.0 (noise) -> 0.0 (clean), with optional SD3/FLUX shift."""
    t = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
    if shift != 1.0:
        t = (shift * t) / (1.0 + (shift - 1.0) * t)
    return t


def _predict_v_and_uc(
    model,
    z: torch.Tensor,
    t_map: torch.Tensor,
    ctx_cond: torch.Tensor,
    ctx_uncond: torch.Tensor | None,
    pos_map: torch.Tensor,
    addon_info: torch.Tensor,
    cfg: float,
    amp_dtype: torch.dtype,
    need_uc: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Runs model forward with per-patch t_map [B, 1, H, W] (or [B, H, W]) and optional CFG.
    Uses conditional logvar (uc) as the patch difficulty score.
    """
    t_in = t_map.squeeze(1) if t_map.ndim == 4 else t_map  # [B, H, W]
    has_lv = getattr(getattr(model, "_orig_mod", model), "logvar_head", None) is not None
    ret_lv = bool(need_uc and has_lv)
    device_type = z.device.type

    with torch.amp.autocast(device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
        if cfg > 1.0 and ctx_uncond is not None:
            z_in = torch.cat([z, z], dim=0).to(amp_dtype)
            t_cat = torch.cat([t_in, t_in], dim=0)
            ctx_cat = torch.cat([ctx_cond, ctx_uncond], dim=0)
            pm_cat = torch.cat([pos_map, pos_map], dim=0)
            ar_cat = torch.cat([addon_info, addon_info], dim=0)
            out = model(z_in, t_cat, ctx=ctx_cat, pos_map=pm_cat, addon_info=ar_cat, tread_rate=0.0, return_logvar=ret_lv)
            if ret_lv:
                v_all, lv_all = out
                vc, vu = v_all.chunk(2, dim=0)
                uc = lv_all.chunk(2, dim=0)[0].float()
            else:
                vc, vu = out.chunk(2, dim=0)
                uc = None
            v = (vu.float() + cfg * (vc.float() - vu.float()))
        else:
            out = model(z.to(amp_dtype), t_in, ctx=ctx_cond, pos_map=pos_map, addon_info=addon_info, tread_rate=0.0, return_logvar=ret_lv)
            if ret_lv:
                v, lv = out
                v = v.float()
                uc = lv.float()
            else:
                v = out.float()
                uc = None
    return v, uc


def _confidence_mask(uc: torch.Tensor, percentile: float) -> torch.Tensor:
    """Returns float mask [B, 1, H, W] with 1.0 on confident patches (uc <= tau_p) and 0.0 on uncertain."""
    b = uc.size(0)
    flat = uc.reshape(b, -1)
    tau = torch.quantile(flat, float(percentile), dim=1, keepdim=True).view(b, 1, 1, 1)
    return (uc <= tau).to(torch.float32)


@torch.no_grad()
def sample_look_ahead(
    model,
    z: torch.Tensor,
    ctx_cond: torch.Tensor,
    ctx_uncond: torch.Tensor | None,
    pos_map: torch.Tensor,
    addon_info: torch.Tensor,
    steps: int = 24,
    cfg: float = 4.0,
    shift: float = 1.0,
    percentile: float = 0.4,
    alpha: float = 1.5,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """
    Algorithm S1: Patch Forcing Look-Ahead Sampler (HDM convention: t=1 noise -> t=0 clean).
    Note: each step uses 2 model evaluations (base + context look-ahead), so `steps` here is the
    number of outer ODE steps (total NFE = 2 * steps, or pass `steps // 2` for NFE-matched comparison).
    """
    b, _, gh, gw = z.shape
    device = z.device
    ts = _make_hdm_schedule(steps, shift, device)
    z = z.float()

    for k in range(steps):
        t_cur = ts[k]
        t_next = ts[k + 1]
        t_map = torch.full((b, 1, gh, gw), float(t_cur.item()), device=device, dtype=torch.float32)

        v_t, uc = _predict_v_and_uc(
            model, z, t_map, ctx_cond, ctx_uncond, pos_map, addon_info, cfg, amp_dtype, need_uc=True
        )

        # Look-ahead context step: in PF convention t_pf_ctx = min(alpha * t_pf, 1)
        # In HDM convention (t_hdm = 1 - t_pf): t_hdm_ctx = max(1 - alpha * (1 - t_hdm), 0)
        t_pf = 1.0 - float(t_cur.item())
        t_hdm_ctx = max(1.0 - float(alpha) * t_pf, 0.0)

        if uc is not None and t_hdm_ctx < float(t_cur.item()) - 1e-5:
            m_conf = _confidence_mask(uc, percentile)
            m_unc = 1.0 - m_conf

            x_ctx = z + (t_hdm_ctx - t_map) * v_t
            t_ctx_map = torch.full_like(t_map, t_hdm_ctx)

            x_tilde = m_conf * x_ctx + m_unc * z
            t_tilde = m_conf * t_ctx_map + m_unc * t_map

            v_ctx, _ = _predict_v_and_uc(
                model, x_tilde, t_tilde, ctx_cond, ctx_uncond, pos_map, addon_info, cfg, amp_dtype, need_uc=False
            )
            v_final = m_unc * v_ctx + m_conf * v_t
        else:
            v_final = v_t

        z = z + (t_next - t_cur) * v_final

    return z


@torch.no_grad()
def sample_dual_loop(
    model,
    z: torch.Tensor,
    ctx_cond: torch.Tensor,
    ctx_uncond: torch.Tensor | None,
    pos_map: torch.Tensor,
    addon_info: torch.Tensor,
    outer_steps: int = 8,
    inner_steps: int = 3,
    cfg: float = 4.0,
    shift: float = 1.0,
    percentile: float = 0.4,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """
    Patch Forcing Dual-Loop Sampler (HDM convention: t=1 noise -> t=0 clean):
      For each outer interval [t_start -> t_end]:
        1. Predict (v, uc) at t_start, advance confident patches directly to t_end in one large step.
        2. Conditioned on the advanced confident patches at t_end, advance uncertain patches from
           t_start -> t_end in `inner_steps` smaller refinement steps.
        3. Both subsets are now aligned at t_end; re-estimate uncertainty on the next outer step.
      Total NFE = outer_steps * inner_steps (first inner step reuses the outer prediction for uncertain).
    """
    b, _, gh, gw = z.shape
    device = z.device
    ts_outer = _make_hdm_schedule(outer_steps, shift, device)
    z = z.float()

    for k in range(outer_steps):
        t_start = float(ts_outer[k].item())
        t_end = float(ts_outer[k + 1].item())
        t_map = torch.full((b, 1, gh, gw), t_start, device=device, dtype=torch.float32)

        v0, uc = _predict_v_and_uc(
            model, z, t_map, ctx_cond, ctx_uncond, pos_map, addon_info, cfg, amp_dtype, need_uc=True
        )
        if uc is None or inner_steps <= 1:
            z = z + (t_end - t_start) * v0
            continue

        m_conf = _confidence_mask(uc, percentile)
        m_unc = 1.0 - m_conf

        # Advance confident patches directly to t_end
        z_conf_end = z + (t_end - t_start) * v0

        # Inner loop: refine uncertain patches from t_start -> t_end conditioned on z_conf_end at t_end
        dt_inner = (t_end - t_start) / float(inner_steps)
        # First inner step advances uncertain patches by dt_inner using v0 (no extra NFE)
        z = m_conf * z_conf_end + m_unc * (z + dt_inner * v0)
        t_conf_map = torch.full_like(t_map, t_end)

        for j in range(1, inner_steps):
            t_unc_cur = t_start + j * dt_inner
            t_unc_map = torch.full_like(t_map, t_unc_cur)
            t_mixed = m_conf * t_conf_map + m_unc * t_unc_map
            v_j, _ = _predict_v_and_uc(
                model, z, t_mixed, ctx_cond, ctx_uncond, pos_map, addon_info, cfg, amp_dtype, need_uc=False
            )
            z = z + m_unc * (dt_inner * v_j)

    return z
