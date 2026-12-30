"""Vectorized fp32 marginal un-mixing math with zero CPU-GPU syncs."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from marginal_unmix.config import BISECTION_BRACKET, BISECTION_ITERS, LOG_ODDS_CLAMP

# Asymmetric fp32 bounds: fp32 ULP below 1.0 is ~6e-8, while near 0.0 normal
# fp32 extends down to ~1.18e-38. Clamping min at 1e-20 preserves legitimate
# low-posterior updates starting from W0_GRID[-1] = 1e-5.
_W_MIN_EPS = 1e-20
_W_MAX_EPS = 1.0 - 1e-7


def compute_log_odds(
    z_true: torch.Tensor,
    z_wrong: torch.Tensor,
    clamp_val: float = LOG_ODDS_CLAMP,
) -> torch.Tensor:
    """Compute clamped fp32 log-odds difference `d(v) = clamp(log p_+(v) - log p_-(v))`."""
    log_p_true = F.log_softmax(z_true.float(), dim=-1)
    log_p_wrong = F.log_softmax(z_wrong.float(), dim=-1)
    return torch.clamp(log_p_true - log_p_wrong, min=-clamp_val, max=clamp_val)


def filter_log_odds(
    p: torch.Tensor,
    d: torch.Tensor,
    d_p_min: float = 0.0,
    d_tau: float = 0.0,
    clamp_val: float = LOG_ODDS_CLAMP,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply blind-support masking, masked p-weighted centering, and softshrink to `d`.

    When both `d_p_min <= 0.0` and `d_tau <= 0.0`, returns `(d.float(), all_true)`
    unmodified for exact backward compatibility.

    Otherwise:
      1. `mask = (p >= d_p_min) | top_tok` (guarantees non-empty support).
      2. Center `d` by its masked `p`-weighted mean and zero outside `mask`.
      3. Apply `F.softshrink(d_centered, lambd=d_tau)` and clamp to `[-clamp_val, clamp_val]`
         so the bisection bracket `[logit(w) - clamp_val, logit(w) + clamp_val]` stays exact.
      4. `is_active = (d_tilde != 0.0).any(dim=-1)` (zero `.item()` CPU-GPU syncs).
    """
    p_f = p.float()
    d_f = d.float()
    if d_p_min <= 0.0 and d_tau <= 0.0:
        is_active = torch.ones(p_f.shape[:-1], dtype=torch.bool, device=p_f.device)
        return d_f, is_active

    if d_p_min > 0.0:
        top_idx = p_f.argmax(dim=-1, keepdim=True)
        top_tok = torch.zeros_like(p_f, dtype=torch.bool).scatter_(-1, top_idx, True)
        mask = (p_f >= d_p_min) | top_tok
    else:
        mask = torch.ones_like(p_f, dtype=torch.bool)

    zeros = torch.zeros_like(p_f)
    p_masked = torch.where(mask, p_f, zeros)
    p_masked_sum = p_masked.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    mu = (p_masked * d_f).sum(dim=-1, keepdim=True) / p_masked_sum
    d_centered = torch.where(mask, d_f - mu, zeros)

    if d_tau > 0.0:
        d_tilde = F.softshrink(d_centered, lambd=float(d_tau))
    else:
        d_tilde = d_centered

    d_tilde = torch.clamp(d_tilde, min=-clamp_val, max=clamp_val)
    is_active = (d_tilde != 0.0).any(dim=-1)
    return d_tilde, is_active


def logit_clamped(
    w: torch.Tensor,
    min_eps: float = _W_MIN_EPS,
    max_val: float = _W_MAX_EPS,
) -> torch.Tensor:
    """Compute fp32 logit(w) safely away from 0 and 1 without flooring low posteriors."""
    w_safe = w.float().clamp(min=min_eps, max=max_val)
    return torch.log(w_safe) - torch.log1p(-w_safe)


def solve_calibration_c(
    p: torch.Tensor,
    d: torch.Tensor,
    w: torch.Tensor,
    num_iters: int = BISECTION_ITERS,
    bracket_half_width: float = BISECTION_BRACKET,
) -> torch.Tensor:
    """Solve `sum_v p(v) * sigmoid(d(v) + c) = w` via vectorized fp32 bisection.

    Because `d(v) in [-40, 40]`, the unique root `c*` is mathematically
    guaranteed to lie in `[logit(w) - 40, logit(w) + 40]`. Runs `num_iters`
    fixed iterations purely in tensor ops with zero `.item()` CPU-GPU syncs.
    """
    p_f = p.float()
    d_f = d.float()
    w_col = w.float().clamp(min=_W_MIN_EPS, max=_W_MAX_EPS).unsqueeze(-1)  # [B, 1]

    c0 = logit_clamped(w_col)
    lo = c0 - bracket_half_width
    hi = c0 + bracket_half_width

    for _ in range(num_iters):
        mid = 0.5 * (lo + hi)
        mass = torch.sum(p_f * torch.sigmoid(d_f + mid), dim=-1, keepdim=True)
        go_right = mass < w_col
        lo = torch.where(go_right, mid, lo)
        hi = torch.where(go_right, hi, mid)

    return (0.5 * (lo + hi)).squeeze(-1)


def compute_unmixed_distribution(
    z_blind: torch.Tensor,
    z_true: torch.Tensor,
    z_wrong: torch.Tensor,
    w: torch.Tensor,
    calibrate_marginal: bool = True,
    clamp_val: float = LOG_ODDS_CLAMP,
    num_iters: int = BISECTION_ITERS,
    d_p_min: float = 0.0,
    d_tau: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute next-token unmixed distribution `q`, filtered log-odds `d_tilde`, and `c`."""
    q, d_tilde, c, _ = _compute_unmixed_distribution_internal(
        z_blind=z_blind,
        z_true=z_true,
        z_wrong=z_wrong,
        w=w,
        calibrate_marginal=calibrate_marginal,
        clamp_val=clamp_val,
        num_iters=num_iters,
        d_p_min=d_p_min,
        d_tau=d_tau,
    )
    return q, d_tilde, c


def _compute_unmixed_distribution_internal(
    z_blind: torch.Tensor,
    z_true: torch.Tensor,
    z_wrong: torch.Tensor,
    w: torch.Tensor,
    calibrate_marginal: bool = True,
    clamp_val: float = LOG_ODDS_CLAMP,
    num_iters: int = BISECTION_ITERS,
    d_p_min: float = 0.0,
    d_tau: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Internal implementation returning `(q, d_tilde, c, is_active)` with zero syncs."""
    p = F.softmax(z_blind.float(), dim=-1)
    d_raw = compute_log_odds(z_true, z_wrong, clamp_val=clamp_val)
    d_tilde, is_active = filter_log_odds(
        p=p,
        d=d_raw,
        d_p_min=d_p_min,
        d_tau=d_tau,
        clamp_val=clamp_val,
    )
    w_f = w.float().clamp(min=_W_MIN_EPS, max=_W_MAX_EPS)
    c_identity = logit_clamped(w_f)

    if calibrate_marginal:
        c_solved = solve_calibration_c(
            p=p,
            d=d_tilde,
            w=w_f,
            num_iters=num_iters,
            bracket_half_width=clamp_val,
        )
        post = torch.sigmoid(d_tilde + c_solved.unsqueeze(-1))
        q_tilted = (p * post) / w_f.unsqueeze(-1)
        q_sum = q_tilted.sum(dim=-1, keepdim=True)
        q_tilted = torch.where(q_sum > 0.0, q_tilted / q_sum.clamp_min(1e-30), p)
        c = torch.where(is_active, c_solved, c_identity)
    else:
        c = c_identity
        unnorm = p * torch.sigmoid(d_tilde + c.unsqueeze(-1))
        z = unnorm.sum(dim=-1, keepdim=True)
        q_tilted = torch.where(z > 1e-30, unnorm / z.clamp_min(1e-30), p)

    q = torch.where(is_active.unsqueeze(-1), q_tilted, p)
    return q, d_tilde, c, is_active


def unmix_sample_step_with_stats(
    z_blind: torch.Tensor,
    z_true: torch.Tensor,
    z_wrong: torch.Tensor,
    w: torch.Tensor,
    calibrate_marginal: bool = True,
    clamp_val: float = LOG_ODDS_CLAMP,
    num_iters: int = BISECTION_ITERS,
    generator: torch.Generator | None = None,
    d_p_min: float = 0.0,
    d_tau: float = 0.0,
    w_update_gamma: float = 1.0,
    w_max_in_think: float | None = None,
    in_think_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample `v_sampled ~ q` and update `w_next`, also returning `is_active`.

    - Where `~is_active` (all `d_tilde == 0`), `q = p` and `w_next = w` bit-exact.
    - When `w_update_gamma == 0.0`, `w_next = w` bit-exact (constant-`w` ablation).
    - Otherwise on active steps:
      `logit_w_next = (1 - gamma) * logit(w) + gamma * (d_tilde[v_t] + c)`
      (applied while `in_think`; once `~in_think`, `w_max_in_think` cap is lifted).
    - Zero CPU-GPU `.item()` syncs inside this function.
    """
    q, d_tilde, c, is_active = _compute_unmixed_distribution_internal(
        z_blind=z_blind,
        z_true=z_true,
        z_wrong=z_wrong,
        w=w,
        calibrate_marginal=calibrate_marginal,
        clamp_val=clamp_val,
        num_iters=num_iters,
        d_p_min=d_p_min,
        d_tau=d_tau,
    )
    v_sampled = torch.multinomial(q, num_samples=1, generator=generator).squeeze(-1)
    w_orig = w.float()

    if w_update_gamma <= 0.0:
        # Constant-w mode (Ablation C): preserve w bit-exact
        w_next = w_orig
    else:
        d_sampled = d_tilde.gather(dim=-1, index=v_sampled.unsqueeze(-1)).squeeze(-1)
        logit_w_star = d_sampled + c
        if w_update_gamma < 1.0:
            logit_w_cur = logit_clamped(w_orig)
            logit_w_damped = (1.0 - w_update_gamma) * logit_w_cur + w_update_gamma * logit_w_star
            if in_think_mask is not None:
                logit_w_target = torch.where(in_think_mask, logit_w_damped, logit_w_star)
            else:
                logit_w_target = logit_w_damped
            w_updated = torch.sigmoid(logit_w_target)
        else:
            w_updated = torch.sigmoid(logit_w_star)

        if w_max_in_think is not None:
            w_capped = torch.clamp(w_updated, max=float(w_max_in_think))
            if in_think_mask is not None:
                w_updated = torch.where(in_think_mask, w_capped, w_updated)
            else:
                w_updated = w_capped

        # Inactive steps keep bit-exact w_next = w
        w_next = torch.where(is_active, w_updated, w_orig)

    return v_sampled, w_next, c, is_active


def unmix_sample_step(
    z_blind: torch.Tensor,
    z_true: torch.Tensor,
    z_wrong: torch.Tensor,
    w: torch.Tensor,
    calibrate_marginal: bool = True,
    clamp_val: float = LOG_ODDS_CLAMP,
    num_iters: int = BISECTION_ITERS,
    generator: torch.Generator | None = None,
    d_p_min: float = 0.0,
    d_tau: float = 0.0,
    w_update_gamma: float = 1.0,
    w_max_in_think: float | None = None,
    in_think_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample `v_sampled ~ q` and update `w_next`, returning `(v_sampled, w_next, c)`."""
    v_sampled, w_next, c, _ = unmix_sample_step_with_stats(
        z_blind=z_blind,
        z_true=z_true,
        z_wrong=z_wrong,
        w=w,
        calibrate_marginal=calibrate_marginal,
        clamp_val=clamp_val,
        num_iters=num_iters,
        generator=generator,
        d_p_min=d_p_min,
        d_tau=d_tau,
        w_update_gamma=w_update_gamma,
        w_max_in_think=w_max_in_think,
        in_think_mask=in_think_mask,
    )
    return v_sampled, w_next, c
