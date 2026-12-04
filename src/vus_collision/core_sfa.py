"""Core Selective Feature Acquisition & Multi-Modality VOI engine for VUS-Collision."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
from scipy.special import betainc, expit, logit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

EPS = 1e-6

# 7-point Gauss-Hermite nodes/weights for N(0, 1) expectation
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(7)
GH_Z = (_GH_X * np.sqrt(2.0)).astype(np.float64)
GH_OMEGA = (_GH_W / np.sqrt(np.pi)).astype(np.float64)


def clip_prob(p: np.ndarray, eps: float = EPS) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def beta_kl_gate(p: np.ndarray, tau: float, kappa: float) -> np.ndarray:
    """Normalized mode-aligned Beta density == Boltzmann Bernoulli KL gate."""
    p_c = clip_prob(p)
    kl = tau * np.log(tau / p_c) + (1.0 - tau) * np.log((1.0 - tau) / (1.0 - p_c))
    return np.exp(-kappa * np.maximum(kl, 0.0))


def beta_proper_score(y: np.ndarray, p: np.ndarray, tau: float, kappa: float) -> np.ndarray:
    """Closed-form strictly proper mode-aligned Beta score S_{tau,kappa}(y, p) (higher = better)."""
    y_a = np.asarray(y, dtype=np.float64)
    p_c = clip_prob(p)
    alpha = 1.0 + kappa * tau
    beta = 1.0 + kappa * (1.0 - tau)
    term_pos = (beta / (alpha + beta)) * (1.0 - betainc(alpha, beta + 1.0, p_c))
    term_neg = (alpha / (alpha + beta)) * betainc(alpha + 1.0, beta, p_c)
    return -(y_a * term_pos + (1.0 - y_a) * term_neg)


def platt_calibrate_fit(raw_logits: np.ndarray, y: np.ndarray) -> LogisticRegression:
    lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
    lr.fit(np.asarray(raw_logits, dtype=np.float64).reshape(-1, 1), np.asarray(y, dtype=int))
    return lr


def platt_calibrate_predict(lr: LogisticRegression, raw_logits: np.ndarray) -> np.ndarray:
    return clip_prob(lr.predict_proba(np.asarray(raw_logits, dtype=np.float64).reshape(-1, 1))[:, 1])


def waterfill_neyman_allocation(
    stratum_ids: np.ndarray,
    stratum_sigmas: dict[int, float],
    total_budget: int,
    min_per_stratum: int = 4,
) -> dict[int, int]:
    """Exact constrained water-filling Neyman allocation n_h* = min(N_h, max(l_h, lam * N_h * sig_h))."""
    uniq, counts = np.unique(stratum_ids, return_counts=True)
    N_h = {int(h): int(c) for h, c in zip(uniq, counts)}
    l_h = {h: min(N_h[h], min_per_stratum) for h in N_h}
    n_tot = min(sum(N_h.values()), max(total_budget, sum(l_h.values())))

    weights = {h: N_h[h] * max(float(stratum_sigmas.get(h, 1e-6)), 1e-6) for h in N_h}

    def alloc(lam: float) -> dict[int, float]:
        return {h: min(float(N_h[h]), max(float(l_h[h]), lam * weights[h])) for h in N_h}

    lo, hi = 0.0, 1.0
    while sum(alloc(hi).values()) < n_tot and hi < 1e12:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if sum(alloc(mid).values()) < n_tot:
            lo = mid
        else:
            hi = mid

    raw = alloc(0.5 * (lo + hi))
    n_int = {h: int(np.floor(v)) for h, v in raw.items()}
    rem = n_tot - sum(n_int.values())
    if rem > 0:
        order = sorted(N_h.keys(), key=lambda h: raw[h] - n_int[h], reverse=True)
        for h in order:
            if rem <= 0:
                break
            if n_int[h] < N_h[h]:
                n_int[h] += 1
                rem -= 1
    elif rem < 0:
        order = sorted(N_h.keys(), key=lambda h: raw[h] - n_int[h])
        for h in order:
            if rem >= 0:
                break
            if n_int[h] > l_h[h]:
                n_int[h] -= 1
                rem += 1
    return n_int


def sample_two_phase_pilot(
    y: np.ndarray,
    p1: np.ndarray,
    tau: float,
    kappa: float,
    rho: float,
    rng: np.random.Generator,
    n_bins: int = 8,
    min_per_stratum: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Draw a constrained Neyman two-phase pilot targeting the collision zone.

    Returns:
      pilot_idx: indices of sampled pilot rows
      ht_weights: N_h / n_h Horvitz-Thompson evaluation weights for pilot rows
      bc_offsets: Breslow-Cain log-odds shift log(pi_{1,b} / pi_{0,b}) for pilot rows
      stratum_ids: stratum label per full-frame row (2 * bin + y)
    """
    n = len(y)
    l1 = logit(clip_prob(p1))
    edges = np.quantile(l1, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    bins = np.clip(np.digitize(l1, edges[1:-1]), 0, n_bins - 1)
    strata = (2 * bins + y.astype(int)).astype(int)

    # Proxy score SD per stratum: high near tau* (Beta-KL gate weight) & cases/high-signal FP
    gate = beta_kl_gate(p1, tau=tau, kappa=kappa)
    sigmas: dict[int, float] = {}
    for h in np.unique(strata):
        mask = strata == h
        # Expected score-gain dispersion scales with gate * sqrt(p*(1-p)) + floor
        g_m = float(np.mean(gate[mask]))
        p_m = float(np.mean(p1[mask]))
        y_val = int(h % 2)
        case_boost = 1.6 if y_val == 1 else 1.0
        sigmas[int(h)] = max(case_boost * (g_m + 0.10) * np.sqrt(max(p_m * (1.0 - p_m), 1e-4)), 1e-4)

    n_pilot = max(round(rho * n), len(sigmas) * min_per_stratum)
    alloc = waterfill_neyman_allocation(strata, sigmas, n_pilot, min_per_stratum=min_per_stratum)

    pilot_idx_list = []
    ht_w_list = []
    pi_yb: dict[tuple[int, int], float] = {}
    for h, nh in sorted(alloc.items()):
        idx_h = np.where(strata == h)[0]
        Nh = len(idx_h)
        pi_yb[(int(h % 2), int(h // 2))] = nh / max(Nh, 1)
        chosen = rng.choice(idx_h, size=nh, replace=False)
        pilot_idx_list.append(chosen)
        ht_w_list.append(np.full(nh, Nh / max(nh, 1), dtype=np.float64))

    pilot_idx = np.concatenate(pilot_idx_list)
    ht_weights = np.concatenate(ht_w_list)
    order = np.argsort(pilot_idx)
    pilot_idx = pilot_idx[order]
    ht_weights = ht_weights[order]

    bc_offsets = np.empty(len(pilot_idx), dtype=np.float64)
    for k, i in enumerate(pilot_idx):
        b = int(bins[i])
        pi1 = max(pi_yb.get((1, b), rho), 1e-6)
        pi0 = max(pi_yb.get((0, b), rho), 1e-6)
        bc_offsets[k] = np.log(pi1 / pi0)

    return pilot_idx, ht_weights, bc_offsets, strata


def two_phase_mean_se(
    psi_eval: np.ndarray,
    strata_eval: np.ndarray,
    full_strata: np.ndarray,
    groups_eval: np.ndarray | None = None,
) -> tuple[float, float]:
    """Exact two-phase Horvitz-Thompson mean and cluster-safe standard error (V_I + V_II)."""
    N = float(len(full_strata))
    uniq_f, cnt_f = np.unique(full_strata, return_counts=True)
    N_h_map = {int(h): int(c) for h, c in zip(uniq_f, cnt_f)}

    uniq_e, cnt_e = np.unique(strata_eval, return_counts=True)
    n_h_map = {int(h): int(c) for h, c in zip(uniq_e, cnt_e)}

    w = np.array([N_h_map[int(h)] / max(n_h_map[int(h)], 1) for h in strata_eval], dtype=np.float64)
    g_hat = float(np.sum(w * psi_eval) / N)
    r = psi_eval - g_hat

    n_e = len(psi_eval)
    v1_iid = (n_e / max(n_e - 1, 1)) * float(np.sum(w * (r ** 2))) / (N ** 2)
    v1 = v1_iid
    if groups_eval is not None:
        uniq_g = np.unique(groups_eval)
        C = len(uniq_g)
        if C >= 2:
            g_sums = np.array(
                [np.sum(w[groups_eval == g] * r[groups_eval == g]) for g in uniq_g],
                dtype=np.float64,
            )
            v1_cl = (C / (C - 1)) * (
                float(np.sum(g_sums ** 2)) - float(np.sum(w * (w - 1.0) * (r ** 2)))
            ) / (N ** 2)
            v1 = max(v1_iid, v1_cl)

    v2 = 0.0
    for h, nh in n_h_map.items():
        if nh >= 2:
            Nh = N_h_map[h]
            mask = strata_eval == h
            s2_h = float(np.var(psi_eval[mask], ddof=1))
            v2 += (Nh ** 2) * (1.0 - nh / Nh) * (s2_h / nh)
    v2 /= (N ** 2)
    se = float(np.sqrt(max(v1 + v2, 1e-18)))
    return g_hat, se


def fit_offset_gbdt(
    X_train: np.ndarray,
    y_train: np.ndarray,
    init_logit: np.ndarray,
    sample_weight: np.ndarray | None = None,
    seed: int = 42,
    n_estimators: int = 80,
    num_leaves: int = 15,
    learning_rate: float = 0.05,
    n_jobs: int = 4,
) -> lgb.Booster:
    """Fit an offset-anchored LightGBM binary booster (Breslow-Cain or Stage-1 offset)."""
    ds = lgb.Dataset(
        X_train,
        label=y_train.astype(np.float64),
        init_score=np.asarray(init_logit, dtype=np.float64),
        weight=sample_weight,
        free_raw_data=False,
    )
    params = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "num_leaves": num_leaves,
        "min_child_samples": 40,
        "learning_rate": learning_rate,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 5.0,
        "max_delta_step": 1.0,
        "verbose": -1,
        "seed": seed,
        "n_jobs": n_jobs,
    }
    return lgb.train(params, ds, num_boost_round=n_estimators)


def coherent_centered_voi(
    p1: np.ndarray,
    sigma: np.ndarray,
    tau: float,
) -> np.ndarray:
    """Exact mean-centered Gauss-Hermite VOI in C_FN units (matching Net Benefit scale).

    At decision threshold tau = C_FP / (C_FP + C_FN), the Net Benefit value of resolving
    posterior p2 relative to acting on p1 (in C_FN-normalized units where TP=+1, FP=-tau/(1-tau)) is:
      u(p) = max(0, p - (1-p)*tau/(1-tau)) = max(0, (p - tau)/(1 - tau))
      VOI_NB(x) = E_{p2|x}[u(p2)] - u(p1) >= 0.
    """
    p1_c = clip_prob(p1)
    sig = np.maximum(np.asarray(sigma, dtype=np.float64), 0.0)
    l1 = logit(p1_c)

    # Solve unique mu*(p1, sig) via vectorized bisection so sum_r w_r expit(l1 + mu + sig*z_r) = p1
    lo = np.full_like(p1_c, -6.0)
    hi = np.full_like(p1_c, 6.0)
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        logits_r = l1[:, None] + mid[:, None] + sig[:, None] * GH_Z[None, :]
        mean_p = expit(logits_r) @ GH_OMEGA
        too_high = mean_p > p1_c
        hi = np.where(too_high, mid, hi)
        lo = np.where(too_high, lo, mid)
    mu_star = np.where(sig <= 1e-12, 0.0, 0.5 * (lo + hi))

    p2_r = expit(l1[:, None] + mu_star[:, None] + sig[:, None] * GH_Z[None, :])
    u_r = np.maximum(0.0, (p2_r - tau) / (1.0 - tau))
    eu = u_r @ GH_OMEGA
    u1 = np.maximum(0.0, (p1_c - tau) / (1.0 - tau))
    return np.maximum(0.0, eu - u1)


def net_benefit_per_1000(
    y: np.ndarray,
    p_route: np.ndarray,
    tau: float,
    cost_per_item: np.ndarray,
) -> float:
    """Vickers Net Benefit per 1,000 variants net of acquisition cost (in C_FN units)."""
    y_a = np.asarray(y, dtype=np.float64)
    act = (np.asarray(p_route, dtype=np.float64) >= tau).astype(np.float64)
    odds = tau / (1.0 - tau)
    nb_i = act * y_a - odds * act * (1.0 - y_a) - np.asarray(cost_per_item, dtype=np.float64)
    return float(1000.0 * np.mean(nb_i))


def unit_nb_contributions(
    y: np.ndarray,
    p_route: np.ndarray,
    tau: float,
    cost_per_item: np.ndarray,
) -> np.ndarray:
    y_a = np.asarray(y, dtype=np.float64)
    act = (np.asarray(p_route, dtype=np.float64) >= tau).astype(np.float64)
    odds = tau / (1.0 - tau)
    return 1000.0 * (act * y_a - odds * act * (1.0 - y_a) - np.asarray(cost_per_item, dtype=np.float64))


def cluster_ratio_bootstrap_diff(
    u_a: np.ndarray,
    u_b: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 10_000,
    seed: int = 2026,
) -> dict[str, float]:
    """Exact gene/protein-cluster ratio bootstrap for paired Delta NB with Davison-Hinkley p."""
    diff = np.asarray(u_a, dtype=np.float64) - np.asarray(u_b, dtype=np.float64)
    uniq_g, inv = np.unique(groups, return_inverse=True)
    G = len(uniq_g)
    g_sum = np.bincount(inv, weights=diff, minlength=G)
    g_cnt = np.bincount(inv, minlength=G).astype(np.float64)
    obs = float(np.sum(g_sum) / np.sum(g_cnt))

    rng = np.random.default_rng(seed)
    # Vectorized multinomial / Dirichlet-free exact cluster resampling in chunks
    boots = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        idx = rng.integers(0, G, size=(end - start, G))
        num = np.sum(g_sum[idx], axis=1)
        den = np.sum(g_cnt[idx], axis=1)
        boots[start:end] = num / den

    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    # Two-sided Davison-Hinkley p-value around null 0
    k_pos = int(np.sum(boots <= 0.0))
    k_neg = int(np.sum(boots >= 0.0))
    p_dh = float(min(1.0, 2.0 * (min(k_pos, k_neg) + 1) / (n_boot + 1)))
    return {
        "diff": obs,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "se": float(np.std(boots, ddof=1)),
        "p_dh": p_dh,
        "n_clusters": G,
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    """Holm step-down family-wise error adjustment."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def calibration_metrics(
    y: np.ndarray,
    p: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> dict[str, float]:
    """CITL, calibration slope, quantile-binned ICI, AUROC, and AUPRC (supports importance weights)."""
    y_a = np.asarray(y, dtype=int)
    p_c = clip_prob(p)
    l_p = logit(p_c)
    w = np.ones(len(y_a), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    lr = LogisticRegression(C=1e4, solver="lbfgs", max_iter=500)
    lr.fit(l_p.reshape(-1, 1), y_a, sample_weight=w)
    slope = float(lr.coef_[0, 0])
    # Weighted CITL: intercept with slope fixed to 1 via damped Newton steps
    citl = 0.0
    for _ in range(25):
        pr = expit(np.clip(l_p + citl, -20.0, 20.0))
        grad = float(np.sum(w * (y_a - pr)))
        hess = float(np.sum(w * pr * (1.0 - pr))) + 1e-6
        step = np.clip(grad / hess, -2.0, 2.0)
        citl += float(step)
        if abs(step) < 1e-7:
            break
    # Weighted 20-quantile ICI
    q_bins = np.quantile(p_c, np.linspace(0.0, 1.0, 21))
    b_idx = np.clip(np.digitize(p_c, q_bins[1:-1]), 0, 19)
    ici = 0.0
    w_tot = float(np.sum(w))
    for b in range(20):
        m = b_idx == b
        if np.any(m):
            wb = float(np.sum(w[m]))
            if wb > 0:
                y_bar = float(np.sum(w[m] * y_a[m]) / wb)
                p_bar = float(np.sum(w[m] * p_c[m]) / wb)
                ici += (wb / w_tot) * abs(y_bar - p_bar)
    return {
        "citl": float(citl),
        "slope": slope,
        "ici": float(ici),
        "auroc": float(roc_auc_score(y_a, p_c, sample_weight=w)) if len(np.unique(y_a)) > 1 else np.nan,
        "auprc": float(average_precision_score(y_a, p_c, sample_weight=w)) if len(np.unique(y_a)) > 1 else np.nan,
    }


def skipped_action_flip_bounds(
    p1: np.ndarray,
    p_full: np.ndarray,
    queried_mask: np.ndarray,
    tau: float,
    groups: np.ndarray,
    n_boot: int = 5000,
    seed: int = 2026,
) -> dict[str, float]:
    """Patient/gene-cluster 95% upper bounds on skipped-variant action flips."""
    skip = ~np.asarray(queried_mask, dtype=bool)
    n_skip = int(np.sum(skip))
    if n_skip == 0:
        return {"n_skip": 0, "flip_rate": 0.0, "ub95_total": 0.0, "ub95_neg_to_pos": 0.0, "ub95_pos_to_neg": 0.0}

    a1 = (p1[skip] >= tau).astype(int)
    a2 = (p_full[skip] >= tau).astype(int)
    flips = (a1 != a2).astype(np.float64)
    n2p = ((a1 == 0) & (a2 == 1)).astype(np.float64)
    p2n = ((a1 == 1) & (a2 == 0)).astype(np.float64)
    g_skip = groups[skip]

    uniq_g, inv = np.unique(g_skip, return_inverse=True)
    G = len(uniq_g)
    cnt = np.bincount(inv, minlength=G).astype(np.float64)

    def cl_ub95(vec: np.ndarray) -> float:
        s = np.bincount(inv, weights=vec, minlength=G)
        if np.sum(s) == 0:
            return float(1.0 - 0.05 ** (1.0 / max(G, 1)))
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, G, size=(n_boot, G))
        rates = np.sum(s[idx], axis=1) / np.sum(cnt[idx], axis=1)
        return float(np.percentile(rates, 95.0))

    return {
        "n_skip": n_skip,
        "n_skip_clusters": G,
        "flip_rate": float(np.mean(flips)),
        "neg_to_pos_rate": float(np.mean(n2p)),
        "pos_to_neg_rate": float(np.mean(p2n)),
        "ub95_total": cl_ub95(flips),
        "ub95_neg_to_pos": cl_ub95(n2p),
        "ub95_pos_to_neg": cl_ub95(p2n),
    }


def fit_dispersion_model(
    X_base: np.ndarray,
    l1: np.ndarray,
    l2: np.ndarray,
    groups: np.ndarray,
    seed: int = 42,
) -> tuple[lgb.LGBMRegressor, float]:
    """Fit a gene-grouped heteroscedastic logit-update dispersion model sigma_a(X_base)."""
    delta_sq = (np.asarray(l2, dtype=np.float64) - np.asarray(l1, dtype=np.float64)) ** 2
    target = np.log(delta_sq + 1e-4)

    # OOF scale calibration so E[sigma_hat^2] matches E[delta^2] without overfitting
    n_splits = min(5, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=max(n_splits, 2))
    oof_pred = np.zeros(len(target), dtype=np.float64)
    for tr, va in gkf.split(X_base, target, groups):
        m = lgb.LGBMRegressor(
            n_estimators=60,
            num_leaves=15,
            min_child_samples=50,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=10.0,
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
        m.fit(X_base[tr], target[tr])
        oof_pred[va] = m.predict(X_base[va])

    raw_sig_oof = np.sqrt(np.maximum(np.exp(np.clip(oof_pred, -9.0, 4.0)) - 1e-4, 1e-4))
    scale = float(np.sqrt(np.mean(delta_sq) / max(np.mean(raw_sig_oof ** 2), 1e-8)))
    scale = float(np.clip(scale, 0.25, 4.0))

    final_m = lgb.LGBMRegressor(
        n_estimators=60,
        num_leaves=15,
        min_child_samples=50,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=10.0,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    final_m.fit(X_base, target)
    return final_m, scale


def predict_dispersion(model: lgb.LGBMRegressor, scale: float, X_base: np.ndarray) -> np.ndarray:
    pred = model.predict(X_base)
    raw_sig = np.sqrt(np.maximum(np.exp(np.clip(pred, -9.0, 4.0)) - 1e-4, 1e-4))
    return np.clip(scale * raw_sig, 0.02, 5.0)


def one_sided_normal_pvalue(g_hat: float, se: float) -> float:
    return float(1.0 - norm.cdf(g_hat / max(se, 1e-12)))
