"""Unit tests for vectorized fp32 bisection invariant, low posteriors, and zero CPU-GPU syncs."""

from __future__ import annotations

import pytest
import torch

from marginal_unmix.config import W0_GRID
from marginal_unmix.unmix import (
    compute_log_odds,
    compute_unmixed_distribution,
    filter_log_odds,
    logit_clamped,
    solve_calibration_c,
    unmix_sample_step,
    unmix_sample_step_with_stats,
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


def test_masked_centered_softshrink_preserves_rare_insight_and_blocks_coinflip() -> None:
    """Fix #1: Rare insight token (p=0.005, d=+3.5) stays active; 50/50 +/-0.35 jitter shrinks to 0."""
    vocab = 16

    # Row 0: Rare insight token at idx 1 (p=0.005, d=+3.5, 0 elsewhere) -> std_p(d)=0.247,
    # MUST survive masked+centered softshrink (d_p_min=2e-4, d_tau=0.5) and be boosted.
    p0 = torch.full((vocab,), (1.0 - 0.005) / (vocab - 1), dtype=torch.float32)
    p0[1] = 0.005
    d0 = torch.zeros((vocab,), dtype=torch.float32)
    d0[1] = 3.5

    # Row 1: 50/50 "Therefore"/"Thus" coin-flip with +/-0.35 jitter -> MUST shrink to all-zero,
    # skip tilting (q == p), and preserve bit-exact w_next == w.
    p1 = torch.zeros((vocab,), dtype=torch.float32)
    p1[0] = 0.5
    p1[1] = 0.5
    d1 = torch.zeros((vocab,), dtype=torch.float32)
    d1[0] = 0.35
    d1[1] = -0.35

    # Row 2: Ultra-rare hint-leak token (p=5e-5 < 2e-4) with massive d=+40 -> MUST be masked to 0!
    p2 = torch.zeros((vocab,), dtype=torch.float32)
    p2[0] = 1.0 - 5e-5
    p2[2] = 5e-5
    d2 = torch.zeros((vocab,), dtype=torch.float32)
    d2[2] = 40.0

    p = torch.stack([p0, p1, p2], dim=0)
    d = torch.stack([d0, d1, d2], dim=0)
    d_tilde, is_active = filter_log_odds(p, d, d_p_min=2e-4, d_tau=0.5)

    # Row 0 active with strong positive d_tilde on insight token 1
    assert bool(is_active[0].item()) is True
    assert d_tilde[0, 1].item() > 2.9
    # Row 1 completely inactive (all zeros)
    assert bool(is_active[1].item()) is False
    assert torch.all(d_tilde[1] == 0.0)
    # Row 2 completely inactive (hint-leak token masked out!)
    assert bool(is_active[2].item()) is False
    assert d_tilde[2, 2].item() == 0.0

    # End-to-end unmix_sample_step_with_stats check
    z_b = torch.log(p.clamp_min(1e-30))
    z_w = torch.zeros_like(z_b)
    z_t = d.clone()
    w = torch.tensor([1e-3, 0.1234567, 1e-5], dtype=torch.float32)

    q, d_out, c, = compute_unmixed_distribution(
        z_b, z_t, z_w, w, calibrate_marginal=True, d_p_min=2e-4, d_tau=0.5
    )
    # Row 0: insight token boosted dramatically above p0[1]=0.005
    assert q[0, 1].item() > 10.0 * p0[1].item()
    # Row 1 & Row 2: exact q == p (zero distortion, zero hint-leak boost even at w0=1e-5!)
    assert torch.equal(q[1], torch.softmax(z_b[1], dim=-1))
    assert torch.equal(q[2], torch.softmax(z_b[2], dim=-1))

    gen = torch.Generator().manual_seed(7)
    v_s, w_next, _, act = unmix_sample_step_with_stats(
        z_b,
        z_t,
        z_w,
        w,
        calibrate_marginal=True,
        generator=gen,
        d_p_min=2e-4,
        d_tau=0.5,
        w_update_gamma=0.2,
        w_max_in_think=0.5,
    )
    assert act.tolist() == [True, False, False]
    # Bit-exact w preservation on inactive rows!
    assert w_next[1].item() == w[1].item()
    assert w_next[2].item() == w[2].item()


def test_top_tok_fallback_and_bisection_invariant_under_filtering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When all tokens have p < d_p_min, top_tok keeps mask non-empty; bisection invariant holds with 0 syncs."""
    vocab = 10000
    # Flat distribution where max p = 1.05e-4 < 2e-4
    z_b = torch.zeros((2, vocab), dtype=torch.float32)
    z_b[0, 42] = 0.05
    z_b[1, 0] = 5.0
    z_b[1, 1] = 3.0
    z_t = torch.zeros((2, vocab), dtype=torch.float32)
    z_w = torch.zeros((2, vocab), dtype=torch.float32)
    z_t[0, 42] = 10.0  # only top_tok is in mask -> centered diff = 0 -> inactive cleanly (no NaN!)
    z_t[1, 1] = 20.0   # in-mask spike -> active
    w = torch.tensor([1e-3, 1e-4], dtype=torch.float32)

    def _forbid_item(self: torch.Tensor) -> None:
        raise AssertionError("CPU-GPU sync via Tensor.item() forbidden!")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
    q, d_tilde, c = compute_unmixed_distribution(
        z_b, z_t, z_w, w, calibrate_marginal=True, d_p_min=2e-4, d_tau=0.5
    )
    monkeypatch.undo()

    assert torch.isfinite(q).all() and torch.isfinite(d_tilde).all() and torch.isfinite(c).all()
    p = torch.softmax(z_b, dim=-1)
    # Row 1 active: exact bisection invariant holds on d_tilde
    mass_1 = torch.sum(p[1] * torch.sigmoid(d_tilde[1] + c[1])).item()
    assert abs(mass_1 - w[1].item()) < 1e-5


def test_w_update_gamma_cap_and_constant_w_modes() -> None:
    """Fix #2: verify gamma=0.2 logit damping, w_max_in_think=0.5 cap, cap lift after </think>, and gamma=0.0."""
    vocab = 8
    z_b = torch.zeros((3, vocab), dtype=torch.float32)  # uniform p=0.125 >= 2e-4
    z_w = torch.zeros((3, vocab), dtype=torch.float32)
    z_t = torch.zeros((3, vocab), dtype=torch.float32)
    # Huge spike on token 0 so v_sampled is deterministically 0 and logit_w_star >> 0
    # (keep p[0]=0.125 < w=0.45 so calibrated sigmoid(d_0 + c) approaches 1.0)
    z_t[:, 0] = 25.0

    # Row 0: in_think=True, small w=0.01 -> damped by gamma=0.2 (doesn't slam straight to 0.5)
    # Row 1: in_think=True, higher w=0.45 -> damped update exceeds 0.5, clamped to w_max_in_think=0.5
    # Row 2: in_think=False (after </think>) -> cap lifted & undamped, rises well above 0.5
    w = torch.tensor([0.01, 0.45, 0.45], dtype=torch.float32)
    in_think = torch.tensor([True, True, False], dtype=torch.bool)

    q, d_tilde, c = compute_unmixed_distribution(
        z_b, z_t, z_w, w, calibrate_marginal=True, d_p_min=2e-4, d_tau=0.5
    )
    gen = torch.Generator().manual_seed(42)
    v_s, w_next, c_out, is_act = unmix_sample_step_with_stats(
        z_b,
        z_t,
        z_w,
        w,
        calibrate_marginal=True,
        generator=gen,
        d_p_min=2e-4,
        d_tau=0.5,
        w_update_gamma=0.2,
        w_max_in_think=0.5,
        in_think_mask=in_think,
    )
    assert is_act.all().item()
    assert torch.all(v_s == 0)

    # Row 0: verify exact logit-damped formula
    d_0 = d_tilde[0, 0]
    exp_logit_0 = 0.8 * logit_clamped(w[0]) + 0.2 * (d_0 + c_out[0])
    exp_w0 = min(torch.sigmoid(exp_logit_0).item(), 0.5)
    assert abs(w_next[0].item() - exp_w0) < 1e-6

    # Row 1: clamped at w_max_in_think=0.5
    assert abs(w_next[1].item() - 0.5) < 1e-6

    # Row 2: in_think=False -> cap lifted, rises well above 0.5
    assert w_next[2].item() > 0.9

    # Constant-w mode (Ablation C: gamma=0.0) keeps w bit-exact
    _, w_const, _, _ = unmix_sample_step_with_stats(
        z_b,
        z_t,
        z_w,
        w,
        calibrate_marginal=True,
        generator=torch.Generator().manual_seed(42),
        d_p_min=2e-4,
        d_tau=0.5,
        w_update_gamma=0.0,
        w_max_in_think=0.5,
        in_think_mask=in_think,
    )
    assert torch.equal(w_const, w)

