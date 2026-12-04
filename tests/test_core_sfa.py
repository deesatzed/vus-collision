"""Mathematical invariant and unit tests for vus-collision core SFA engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import betaln, expit, logit

from vus_collision.biochem import extract_aa_biochem_features, grantham_distance
from vus_collision.core_sfa import (
    GH_OMEGA,
    GH_Z,
    beta_kl_gate,
    beta_proper_score,
    cluster_ratio_bootstrap_diff,
    coherent_centered_voi,
    holm_adjust,
    net_benefit_per_1000,
    sample_two_phase_pilot,
    two_phase_mean_se,
    waterfill_neyman_allocation,
)


def test_beta_kl_exact_identity() -> None:
    p = np.linspace(0.01, 0.99, 99)
    for tau in (0.05, 0.15, 0.25, 0.50):
        for kappa in (8.0, 20.0, 40.0):
            alpha = 1.0 + kappa * tau
            beta = 1.0 + kappa * (1.0 - tau)
            log_w_p = (alpha - 1.0) * np.log(p) + (beta - 1.0) * np.log(1.0 - p) - betaln(alpha, beta)
            log_w_t = (alpha - 1.0) * np.log(tau) + (beta - 1.0) * np.log(1.0 - tau) - betaln(alpha, beta)
            ratio = np.exp(log_w_p - log_w_t)
            gate = beta_kl_gate(p, tau=tau, kappa=kappa)
            assert np.max(np.abs(ratio - gate)) < 1e-13


def test_beta_proper_score_strict_propriety() -> None:
    rng = np.random.default_rng(7)
    p_true = rng.uniform(0.05, 0.95, size=2000)
    for tau in (0.10, 0.25):
        # Expected score under y ~ Bern(p_true) is maximized at q = p_true
        s_true = p_true * beta_proper_score(np.ones_like(p_true), p_true, tau, 20.0) + (
            1.0 - p_true
        ) * beta_proper_score(np.zeros_like(p_true), p_true, tau, 20.0)
        for shift in (-0.08, 0.08):
            q = np.clip(p_true + shift, 0.01, 0.99)
            s_q = p_true * beta_proper_score(np.ones_like(p_true), q, tau, 20.0) + (
                1.0 - p_true
            ) * beta_proper_score(np.zeros_like(p_true), q, tau, 20.0)
            assert np.all(s_true >= s_q - 1e-12)
            assert float(np.mean(s_true - s_q)) > 1e-4


def test_two_phase_variance_reduces_to_srs() -> None:
    rng = np.random.default_rng(123)
    N = 1000
    n_eval = 200
    psi_eval = rng.normal(0.1, 0.5, size=n_eval)
    full_strata = np.zeros(N, dtype=int)
    strata_eval = np.zeros(n_eval, dtype=int)
    g_hat, se = two_phase_mean_se(psi_eval, strata_eval, full_strata, groups_eval=None)
    assert abs(g_hat - float(np.mean(psi_eval))) < 1e-12
    expected_se = float(np.sqrt(np.var(psi_eval, ddof=1) / n_eval))
    assert abs(se - expected_se) < 1e-10


def test_waterfill_neyman_budget_and_bounds() -> None:
    strata = np.repeat(np.arange(6), [100, 200, 50, 400, 150, 100])
    sigmas = {0: 0.1, 1: 0.5, 2: 2.0, 3: 0.2, 4: 1.0, 5: 0.05}
    alloc = waterfill_neyman_allocation(strata, sigmas, total_budget=250, min_per_stratum=8)
    assert sum(alloc.values()) == 250
    for h, nh in alloc.items():
        Nh = int(np.sum(strata == h))
        assert 8 <= nh <= Nh


def test_coherent_centered_voi_nonnegative_and_peak_at_tau() -> None:
    p1 = np.linspace(0.01, 0.99, 99)
    sig = np.full_like(p1, 0.8)
    tau = 0.20
    voi = coherent_centered_voi(p1, sig, tau=tau)
    assert np.all(voi >= 0.0)
    # Peak VOI must occur near tau
    peak_p = float(p1[int(np.argmax(voi))])
    assert abs(peak_p - tau) <= 0.04
    # Zero dispersion gives identically zero VOI
    voi_zero = coherent_centered_voi(p1, np.zeros_like(p1), tau=tau)
    assert np.max(voi_zero) < 1e-12


def test_pilot_sampler_breslow_cain_offsets() -> None:
    rng = np.random.default_rng(99)
    N = 2000
    p1 = rng.beta(1.5, 6.0, size=N)
    y = rng.binomial(1, p1)
    idx, w, bc, _strata = sample_two_phase_pilot(y, p1, tau=0.20, kappa=20.0, rho=0.15, rng=rng)
    assert len(idx) == len(w) == len(bc)
    # Sum of HT weights must equal N exactly
    assert abs(float(np.sum(w)) - N) < 1e-6
    assert np.all(np.isfinite(bc))


def test_holm_and_cluster_bootstrap_and_biochem() -> None:
    adj = holm_adjust([0.001, 0.04, 0.02, 0.50])
    assert abs(adj[0] - 0.004) < 1e-12
    assert abs(adj[2] - 0.06) < 1e-12
    assert abs(adj[1] - 0.08) < 1e-12
    assert abs(adj[3] - 0.50) < 1e-12

    rng = np.random.default_rng(1)
    u_a = rng.normal(2.0, 1.0, size=500)
    u_b = rng.normal(0.0, 1.0, size=500)
    groups = np.repeat(np.arange(50), 10)
    res = cluster_ratio_bootstrap_diff(u_a, u_b, groups, n_boot=1000, seed=7)
    assert res["diff"] > 1.0 and res["ci_lo"] > 0.5 and res["p_dh"] < 0.01

    assert grantham_distance("A", "A") == 0.0
    assert grantham_distance("C", "W") > 200.0
    feats = extract_aa_biochem_features(
        pd.Series(["R", "G"]), pd.Series(["C", "D"]), pd.Series([10, 20]), pd.Series([100, 100]), pd.Series(["A" * 100, "A" * 100])
    )
    assert feats.shape == (2, 20)
    assert feats["s1_cys_change"].iloc[0] == 1.0
    assert feats["s1_gly_change"].iloc[1] == 1.0
    assert net_benefit_per_1000(np.array([1, 0]), np.array([0.8, 0.1]), 0.2, np.array([0.0, 0.0])) == 500.0
    # Unused import guard check
    assert abs(float(np.sum(GH_OMEGA)) - 1.0) < 1e-12 and abs(float(np.sum(GH_OMEGA * (GH_Z ** 2))) - 1.0) < 1e-12
    assert abs(float(expit(logit(0.25))) - 0.25) < 1e-12
