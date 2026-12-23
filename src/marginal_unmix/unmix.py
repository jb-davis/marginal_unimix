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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute next-token unmixed distribution `q`, log-odds `d`, and scalar `c`."""
    p = F.softmax(z_blind.float(), dim=-1)
    d = compute_log_odds(z_true, z_wrong, clamp_val=clamp_val)
    w_f = w.float().clamp(min=_W_MIN_EPS, max=_W_MAX_EPS)

    if calibrate_marginal:
        c = solve_calibration_c(
            p=p,
            d=d,
            w=w_f,
            num_iters=num_iters,
            bracket_half_width=clamp_val,
        )
        post = torch.sigmoid(d + c.unsqueeze(-1))
        q = (p * post) / w_f.unsqueeze(-1)
        q_sum = q.sum(dim=-1, keepdim=True)
        q = torch.where(q_sum > 0.0, q / q_sum.clamp_min(1e-30), p)
    else:
        c = logit_clamped(w_f)
        unnorm = p * torch.sigmoid(d + c.unsqueeze(-1))
        z = unnorm.sum(dim=-1, keepdim=True)
        q = torch.where(z > 1e-30, unnorm / z.clamp_min(1e-30), p)

    return q, d, c


def unmix_sample_step(
    z_blind: torch.Tensor,
    z_true: torch.Tensor,
    z_wrong: torch.Tensor,
    w: torch.Tensor,
    calibrate_marginal: bool = True,
    clamp_val: float = LOG_ODDS_CLAMP,
    num_iters: int = BISECTION_ITERS,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample `v_sampled ~ q` and update `w_next = sigmoid(d[v_sampled] + c)`.

    Zero CPU-GPU `.item()` syncs inside this function.
    """
    q, d, c = compute_unmixed_distribution(
        z_blind=z_blind,
        z_true=z_true,
        z_wrong=z_wrong,
        w=w,
        calibrate_marginal=calibrate_marginal,
        clamp_val=clamp_val,
        num_iters=num_iters,
    )
    v_sampled = torch.multinomial(q, num_samples=1, generator=generator).squeeze(-1)
    d_sampled = d.gather(dim=-1, index=v_sampled.unsqueeze(-1)).squeeze(-1)
    w_next = torch.sigmoid(d_sampled + c)
    return v_sampled, w_next, c
