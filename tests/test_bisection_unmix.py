"""Unit tests for vectorized fp32 bisection invariant, low posteriors, and zero CPU-GPU syncs."""

from __future__ import annotations

import pytest
import torch

from marginal_unmix.config import W0_GRID
from marginal_unmix.unmix import (
    compute_log_odds,
    compute_unmixed_distribution,
    logit_clamped,
    solve_calibration_c,
    unmix_sample_step,
)


def _check_invariant(
    p: torch.Tensor,
    d: torch.Tensor,
    w: torch.Tensor,
    abs_tol: float = 1e-5,
    rel_tol: float = 1e-4,
) -> None:
    c = solve_calibration_c(p, d, w, num_iters=24, bracket_half_width=40.0)
    mass = torch.sum(p.float() * torch.sigmoid(d.float() + c.unsqueeze(-1)), dim=-1)
    abs_err = (mass - w.float()).abs().max().item()
    rel_err = ((mass - w.float()).abs() / w.float()).max().item()
    assert abs_err < abs_tol, f"Bisection abs invariant violated: {abs_err:.3e} >= {abs_tol:.1e}"
    assert rel_err < rel_tol, f"Bisection rel invariant violated: {rel_err:.3e} >= {rel_tol:.1e}"


def test_bisection_invariant_random_across_w0_grid() -> None:
    gen = torch.Generator().manual_seed(1234)
    batch = len(W0_GRID)
    vocab = 4096
    z_blind = torch.randn((batch, vocab), generator=gen) * 3.0
    z_true = torch.randn((batch, vocab), generator=gen) * 4.0
    z_wrong = torch.randn((batch, vocab), generator=gen) * 4.0

    p = torch.softmax(z_blind, dim=-1)
    d = compute_log_odds(z_true, z_wrong, clamp_val=40.0)
    w = torch.tensor(W0_GRID, dtype=torch.float32)

    _check_invariant(p, d, w, abs_tol=1e-5, rel_tol=1e-4)


def test_bisection_invariant_extreme_outlier_d_spikes() -> None:
    """Test extreme +40 / -40 log-odds spikes across rare and modal tokens."""
    vocab = 8192
    cases_p = []
    cases_d = []
    cases_w = []

    # Case 1: Single rare token (p=1e-6) has d=+40, all others d=-40, w=1e-5
    p1 = torch.full((vocab,), (1.0 - 1e-6) / (vocab - 1), dtype=torch.float32)
    p1[0] = 1e-6
    d1 = torch.full((vocab,), -40.0, dtype=torch.float32)
    d1[0] = 40.0
    cases_p.append(p1)
    cases_d.append(d1)
    cases_w.append(1e-5)

    # Case 2: Single dominant token (p=0.95) has d=-40, rare tail has d=+40, w=0.5
    p2 = torch.full((vocab,), 0.05 / (vocab - 1), dtype=torch.float32)
    p2[7] = 0.95
    d2 = torch.full((vocab,), 40.0, dtype=torch.float32)
    d2[7] = -40.0
    cases_p.append(p2)
    cases_d.append(d2)
    cases_w.append(0.5)

    # Case 3: Extreme high w=0.995 with sharp negative spike on heavy mass
    p3 = torch.full((vocab,), 0.2 / (vocab - 2), dtype=torch.float32)
    p3[1] = 0.5
    p3[2] = 0.3
    d3 = torch.zeros((vocab,), dtype=torch.float32)
    d3[1] = -40.0
    d3[2] = 40.0
    cases_p.append(p3)
    cases_d.append(d3)
    cases_w.append(0.995)

    # Case 4: All d = +40.0 (boundary of bracket)
    p4 = torch.softmax(torch.linspace(-5, 5, vocab), dim=-1)
    d4 = torch.full((vocab,), 40.0, dtype=torch.float32)
    cases_p.append(p4)
    cases_d.append(d4)
    cases_w.append(1e-4)

    # Case 5: All d = -40.0 (opposite boundary of bracket)
    p5 = p4.clone()
    d5 = torch.full((vocab,), -40.0, dtype=torch.float32)
    cases_p.append(p5)
    cases_d.append(d5)
    cases_w.append(0.99)

    # Case 6: Bimodal +/-40 spikes on Zipf-like p with tiny w=1e-5
    ranks = torch.arange(1, vocab + 1, dtype=torch.float32)
    p6 = 1.0 / (ranks**1.3)
    p6 = p6 / p6.sum()
    d6 = torch.zeros((vocab,), dtype=torch.float32)
    d6[0] = -40.0
    d6[50] = 40.0
    d6[500] = 40.0
    cases_p.append(p6)
    cases_d.append(d6)
    cases_w.append(1e-5)

    p = torch.stack(cases_p, dim=0)
    d = torch.stack(cases_d, dim=0)
    w = torch.tensor(cases_w, dtype=torch.float32)

    _check_invariant(p, d, w, abs_tol=1e-5, rel_tol=1e-4)


def test_low_posterior_preservation_below_1e_7() -> None:
    """Verify asymmetric fp32 clamp does not artificially floor posteriors below 1e-7."""
    gen = torch.Generator().manual_seed(2026)
    w = torch.tensor([1e-12, 1e-9, 1e-7, 1e-5], dtype=torch.float32)
    z_b = torch.randn((4, 512), generator=gen)
    z_t = torch.randn((4, 512), generator=gen) * 2.0
    z_w = torch.randn((4, 512), generator=gen) * 2.0

    p = torch.softmax(z_b, dim=-1)
    d = compute_log_odds(z_t, z_w, clamp_val=40.0)
    _check_invariant(p, d, w, abs_tol=1e-5, rel_tol=1e-4)

    # Logits for 1e-12 and 1e-9 must be strictly distinct (not floored at 1e-7)
    logits = logit_clamped(w)
    assert logits[0].item() < logits[1].item() < logits[2].item() < logits[3].item()


def test_calibrated_vs_uncalibrated_exact_formulas() -> None:
    gen = torch.Generator().manual_seed(77)
    z_b = torch.randn((4, 512), generator=gen)
    z_t = torch.randn((4, 512), generator=gen) * 2.0
    z_w = torch.randn((4, 512), generator=gen) * 2.0
    w = torch.tensor([1e-1, 1e-2, 1e-3, 1e-5], dtype=torch.float32)
    p = torch.softmax(z_b, dim=-1)

    q_cal, d_cal, c_cal = compute_unmixed_distribution(
        z_b, z_t, z_w, w, calibrate_marginal=True
    )
    q_unc, d_unc, c_unc = compute_unmixed_distribution(
        z_b, z_t, z_w, w, calibrate_marginal=False
    )

    assert torch.allclose(d_cal, d_unc)
    assert torch.all(q_cal >= 0) and torch.all(q_unc >= 0)
    assert torch.allclose(q_cal.sum(dim=-1), torch.ones(4), atol=1e-5)
    assert torch.allclose(q_unc.sum(dim=-1), torch.ones(4), atol=1e-5)

    # Exact analytical formula checks
    expected_q_cal = (p * torch.sigmoid(d_cal + c_cal.unsqueeze(-1))) / w.unsqueeze(-1)
    assert torch.allclose(q_cal, expected_q_cal, atol=1e-5, rtol=1e-4)

    expected_unnorm = p * torch.sigmoid(d_unc + logit_clamped(w).unsqueeze(-1))
    expected_q_unc = expected_unnorm / expected_unnorm.sum(dim=-1, keepdim=True)
    assert torch.allclose(q_unc, expected_q_unc, atol=1e-6, rtol=1e-5)
    assert not torch.allclose(c_cal, c_unc)


def test_zero_item_syncs_and_exact_posterior_update(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify zero Tensor.item() calls inside unmix math and exact posterior update."""
    gen = torch.Generator().manual_seed(99)
    z_b = torch.randn((8, 256), generator=gen)
    z_t = torch.randn((8, 256), generator=gen)
    z_w = torch.randn((8, 256), generator=gen)
    w = torch.tensor(W0_GRID, dtype=torch.float32)

    def _forbid_item(self: torch.Tensor) -> None:
        raise AssertionError("CPU-GPU sync via Tensor.item() is forbidden inside unmix math!")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
    v_sampled, w_next, c = unmix_sample_step(
        z_b, z_t, z_w, w, calibrate_marginal=True, generator=gen
    )
    d = compute_log_odds(z_t, z_w)
    expected_w_next = torch.sigmoid(d.gather(-1, v_sampled.unsqueeze(-1)).squeeze(-1) + c)
    assert v_sampled.shape == (8,)
    assert torch.allclose(w_next, expected_w_next, atol=1e-6)
