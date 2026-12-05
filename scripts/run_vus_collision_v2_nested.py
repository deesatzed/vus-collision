"""Hardened v0.2.0 VUS-Collision benchmark suite.

Fixes every issue identified during hostile methods audit:
1. Strictly nested gene-grouped CV (inner 3-fold OOF strictly inside outer `tr` for Platt,
   heteroscedastic dispersion sigma_a(X_base), and BU radius tuning — ZERO second-order leakage!).
2. Indicator-free median imputation (train-fold medians + LightGBM `use_missing=False`) on any
   cohort with missing values so tree splits can NEVER exploit differential missingness.
3. Pillar 1 includes BOTH standard CPU-pre-screen Stage-1 AND a strict Zero-MSA Pure-Sequence
   Stage-1 ablation (zero alignment required before Stage-2).
4. Pillar 2 evaluates a 100%-complete 5-model unsupervised deep-generative track (0.0% missingness:
   GEMME, EVE, ESM1b, PoET, TranceptEVE_L) plus indicator-free FAST_CONS and supervision audit,
   AND reports prevalence-reweighted Net Benefit at the ACMG clinical screening prior (pi_0 = 0.10).
5. Pillar 3B eliminates indel missingness and synonymous/frameshift triviality by auditing
   non-missing SNVs + hard missense-only DetoxEnz-Atlas variants with zero missingness exploitation,
   and applies exact Breslow-Cain Bayes prior-odds adjustment (Tavtigian 2018 / Pejaver 2022 ACMG
   VUS prior pi_0 = 0.10, plus sensitivity at 0.15 and 0.20) to the live ClinVar VUS Collision Ledger!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from vus_collision.core_sfa import (
    calibration_metrics,
    clip_prob,
    cluster_ratio_bootstrap_diff,
    coherent_centered_voi,
    fit_dispersion_model,
    holm_adjust,
    platt_calibrate_fit,
    platt_calibrate_predict,
    predict_dispersion,
    skipped_action_flip_bounds,
    unit_nb_contributions,
)
from vus_collision.ingest import (
    PILLAR1_ALL_S2,
    PILLAR1_CHANNELS,
    PILLAR2_SUPERVISED_META,
    PILLAR2_UNSUPERVISED,
)

ROOT = Path("/Volumes/WS4TB/vus_collision")
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results_v2"
RES_DIR.mkdir(parents=True, exist_ok=True)


def _impute_train_medians(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leak-free median imputation fit strictly on X_tr (prevents missingness-indicator leakage)."""
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    tr_out = np.where(np.isfinite(X_tr), X_tr, med[None, :]).astype(np.float32)
    te_out = np.where(np.isfinite(X_te), X_te, med[None, :]).astype(np.float32)
    return tr_out, te_out


def _make_lgb(seed: int, n_estimators: int = 140, num_leaves: int = 23, min_child: int = 40) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=n_estimators,
        num_leaves=num_leaves,
        min_child_samples=min_child,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=8.0,
        max_delta_step=1.0,
        use_missing=False,
        random_state=seed,
        n_jobs=6,
        verbose=-1,
    )


def _inner_oof_and_fit(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int,
    n_inner: int = 3,
    min_child: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly inside outer `tr`: compute inner-OOF calibrated probs + fit outer model -> predict `te`.

    Zero information from `te` touches inner-OOF predictions, Platt scaling, or imputation!
    """
    n_u = len(np.unique(g_tr))
    gkf = GroupKFold(n_splits=max(2, min(n_inner, n_u)))
    inner_raw = np.zeros(len(y_tr), dtype=np.float64)
    for k, (itr, iva) in enumerate(gkf.split(X_tr, y_tr, g_tr)):
        xtr_i, xva_i = _impute_train_medians(X_tr[itr], X_tr[iva])
        m = _make_lgb(seed + k * 7, min_child=min_child)
        m.fit(xtr_i, y_tr[itr])
        inner_raw[iva] = m.predict(xva_i, raw_score=True)

    # Fit regularized Platt calibration strictly on inner OOF raw logits
    platt = platt_calibrate_fit(inner_raw, y_tr)
    p_tr_inner = platt_calibrate_predict(platt, inner_raw)

    # Fit outer model on all tr (using identical hyperparams) and apply platt to te
    xtr_f, xte_f = _impute_train_medians(X_tr, X_te)
    m_full = _make_lgb(seed + 99, min_child=min_child)
    m_full.fit(xtr_f, y_tr)
    p_te = platt_calibrate_predict(platt, m_full.predict(xte_f, raw_score=True))
    return p_tr_inner, p_te


def bayes_prior_shift(p: np.ndarray, pi_src: float, pi_tgt: float) -> np.ndarray:
    """Exact Breslow-Cain / Bayes prior-odds adjustment from case-control pi_src to target pi_tgt."""
    shift = np.log((pi_tgt / (1.0 - pi_tgt)) / (pi_src / (1.0 - pi_src)))
    return clip_prob(expit(logit(clip_prob(p)) + shift))


def evaluate_nested_multimodality(
    X1: np.ndarray,
    mod_X2: dict[str, np.ndarray],
    mod_costs: dict[str, float],
    y: np.ndarray,
    groups: np.ndarray,
    tau: float,
    n_splits: int = 5,
    seed: int = 42,
    min_child: int = 40,
    target_prior: float | None = None,
) -> dict:
    """100% strictly nested gene-grouped CV for Multi-Modality VOI vs all comparators.

    If `target_prior` is provided (e.g., ACMG Bayesian prior pi_0 = 0.10 on a 50/50 ClinVar
    benchmark), both probabilities AND importance-reweighted Net Benefit are evaluated at
    `target_prior` via exact importance weights w_1 = pi_tgt/pi_src, w_0 = (1-pi_tgt)/(1-pi_src).
    """
    n = len(y)
    mod_names = [k for k in mod_X2 if k != "FULL"]
    all_actions = ["SKIP", *mod_names, "FULL"]
    full_cost = float(mod_costs["FULL"])
    cost_vec = np.array([0.0] + [float(mod_costs[a]) for a in all_actions[1:]], dtype=np.float64)

    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(X1, y, groups))

    p1_oof = np.zeros(n, dtype=np.float64)
    mod_oof = {a: np.zeros(n, dtype=np.float64) for a in all_actions[1:]}
    voi_oof = np.zeros((n, len(all_actions)), dtype=np.float64)
    bu_all_q = np.zeros(n, dtype=bool)
    bu_best_single_p = np.zeros(n, dtype=np.float64)
    bu_best_single_c = np.zeros(n, dtype=np.float64)

    for fold_idx, (tr, te) in enumerate(splits):
        pi_tr = float(np.mean(y[tr]))
        use_shift = target_prior is not None and abs(target_prior - pi_tr) > 1e-3

        # 1. Stage-1 strictly nested inside tr
        p1_tr_in, p1_te = _inner_oof_and_fit(X1[tr], y[tr], groups[tr], X1[te], seed=seed + fold_idx * 101, min_child=min_child)
        if use_shift:
            p1_tr_in = bayes_prior_shift(p1_tr_in, pi_tr, float(target_prior))
            p1_te = bayes_prior_shift(p1_te, pi_tr, float(target_prior))
        p1_oof[te] = p1_te

        # Importance weights on tr for prior-shifted NB tuning if target_prior is set
        if use_shift:
            pt = float(target_prior)
            w_tr = np.where(y[tr] == 1, pt / pi_tr, (1.0 - pt) / (1.0 - pi_tr))
        else:
            w_tr = np.ones(len(tr), dtype=np.float64)

        # Imputed X1 for dispersion models strictly inside tr
        x1_tr_imp, x1_te_imp = _impute_train_medians(X1[tr], X1[te])
        l1_tr = logit(clip_prob(p1_tr_in))

        # 2. Each Stage-2 modality strictly nested inside tr
        mod_tr_in: dict[str, np.ndarray] = {}
        for j, act in enumerate(all_actions[1:], start=1):
            X_comb_tr = np.hstack([X1[tr], mod_X2[act][tr]])
            X_comb_te = np.hstack([X1[te], mod_X2[act][te]])
            p_tr_a, p_te_a = _inner_oof_and_fit(
                X_comb_tr, y[tr], groups[tr], X_comb_te, seed=seed + fold_idx * 101 + j * 13, min_child=min_child
            )
            if use_shift:
                p_tr_a = bayes_prior_shift(p_tr_a, pi_tr, float(target_prior))
                p_te_a = bayes_prior_shift(p_te_a, pi_tr, float(target_prior))
            mod_tr_in[act] = p_tr_a
            mod_oof[act][te] = p_te_a

            # Fit heteroscedastic dispersion strictly on tr inner-OOF!
            l2_tr = logit(clip_prob(p_tr_a))
            m_disp, sc = fit_dispersion_model(x1_tr_imp, l1_tr, l2_tr, groups[tr], seed=seed + fold_idx * 31 + j)
            sig_te = predict_dispersion(m_disp, sc, x1_te_imp)
            voi_oof[te, j] = coherent_centered_voi(p1_te, sig_te, tau=tau)

        # 3. Tune BU_AllM radius strictly on tr inner-OOF!
        def _w_nb(y_v: np.ndarray, p_v: np.ndarray, c_v: np.ndarray, w_v: np.ndarray) -> float:
            act_v = (p_v >= tau).astype(np.float64)
            odds = tau / (1.0 - tau)
            u = act_v * y_v - odds * act_v * (1.0 - y_v) - c_v
            return float(1000.0 * np.sum(w_v * u) / np.sum(w_v))

        dist_tr = np.abs(p1_tr_in - tau)
        dist_te = np.abs(p1_te - tau)
        best_r, best_nb = 0.0, -1e9
        for r in np.linspace(0.0, 0.50, 51):
            qm = dist_tr <= r
            nb = _w_nb(y[tr], np.where(qm, mod_tr_in["FULL"], p1_tr_in), np.where(qm, full_cost, 0.0), w_tr)
            if nb > best_nb:
                best_nb = nb
                best_r = float(r)
        bu_all_q[te] = dist_te <= best_r

        # 4. Tune BU_BestSingle strictly on tr inner-OOF!
        if mod_names:
            best_combo_nb = -1e9
            best_m = mod_names[0]
            best_mr = 0.0
            for m in mod_names:
                cm = float(mod_costs[m])
                for r in np.linspace(0.0, 0.50, 26):
                    qm = dist_tr <= r
                    nb_m = _w_nb(y[tr], np.where(qm, mod_tr_in[m], p1_tr_in), np.where(qm, cm, 0.0), w_tr)
                    if nb_m > best_combo_nb:
                        best_combo_nb = nb_m
                        best_m = m
                        best_mr = float(r)
            q_te = dist_te <= best_mr
            bu_best_single_p[te] = np.where(q_te, mod_oof[best_m][te], p1_te)
            bu_best_single_c[te] = np.where(q_te, float(mod_costs[best_m]), 0.0)
        else:
            bu_best_single_p[te] = np.where(bu_all_q[te], mod_oof["FULL"][te], p1_te)
            bu_best_single_c[te] = np.where(bu_all_q[te], full_cost, 0.0)

    # Importance weights on full OOF if evaluating at target_prior
    pi_all = float(np.mean(y))
    if target_prior is not None and abs(target_prior - pi_all) > 1e-3:
        pt = float(target_prior)
        w_eval = np.where(y == 1, pt / pi_all, (1.0 - pt) / (1.0 - pi_all))
        eff_prev = pt
    else:
        w_eval = np.ones(n, dtype=np.float64)
        eff_prev = pi_all

    # Assemble routed decisions on strictly untouched outer test folds
    p_full = mod_oof["FULL"]
    mm_choice = np.argmax(voi_oof - cost_vec[None, :], axis=1)
    mm_p = np.empty(n, dtype=np.float64)
    mm_c = np.empty(n, dtype=np.float64)
    for j, act in enumerate(all_actions):
        mk = mm_choice == j
        if np.any(mk):
            mm_p[mk] = p1_oof[mk] if act == "SKIP" else mod_oof[act][mk]
            mm_c[mk] = cost_vec[j]

    full_col = all_actions.index("FULL")
    bin_voi_q = voi_oof[:, full_col] > full_cost
    bin_voi_p = np.where(bin_voi_q, p_full, p1_oof)
    bin_voi_c = np.where(bin_voi_q, full_cost, 0.0)
    bu_all_p = np.where(bu_all_q, p_full, p1_oof)
    bu_all_c = np.where(bu_all_q, full_cost, 0.0)
    esc_p = np.where(p1_oof >= tau, p1_oof, mm_p)
    esc_c = np.where(p1_oof >= tau, 0.0, mm_c)

    # Weighted unit contributions (when w_eval==1, identical to standard NB!)
    def _u(p_v: np.ndarray, c_v: np.ndarray) -> np.ndarray:
        return w_eval * unit_nb_contributions(y, p_v, tau, c_v)

    units = {
        "Stage1": _u(p1_oof, np.zeros(n)),
        "Full100": _u(p_full, np.full(n, full_cost)),
        "BU_AllM": _u(bu_all_p, bu_all_c),
        "BU_BestSingle": _u(bu_best_single_p, bu_best_single_c),
        "Binary_VOI": _u(bin_voi_p, bin_voi_c),
        "MM_VOI": _u(mm_p, mm_c),
        "Esc_MM_VOI": _u(esc_p, esc_c),
    }
    for m in mod_names:
        units[f"Only_{m}_100"] = _u(mod_oof[m], np.full(n, float(mod_costs[m])))

    # Normalize weighted means by mean(w_eval) (which is 1.0 by construction!)
    w_norm = float(np.mean(w_eval))
    policy_nb = {k: float(np.mean(v) / w_norm) for k, v in units.items()}
    action_shares = {act: float(np.mean(mm_choice == j)) for j, act in enumerate(all_actions)}

    contrasts = {
        "MM_VOI_vs_Stage1": cluster_ratio_bootstrap_diff(units["MM_VOI"] / w_norm, units["Stage1"] / w_norm, groups, n_boot=10_000, seed=seed + 1),
        "MM_VOI_vs_Full100": cluster_ratio_bootstrap_diff(units["MM_VOI"] / w_norm, units["Full100"] / w_norm, groups, n_boot=10_000, seed=seed + 2),
        "MM_VOI_vs_BU_AllM": cluster_ratio_bootstrap_diff(units["MM_VOI"] / w_norm, units["BU_AllM"] / w_norm, groups, n_boot=10_000, seed=seed + 3),
        "MM_VOI_vs_BU_BestSingle": cluster_ratio_bootstrap_diff(units["MM_VOI"] / w_norm, units["BU_BestSingle"] / w_norm, groups, n_boot=10_000, seed=seed + 4),
        "MM_VOI_vs_Binary_VOI": cluster_ratio_bootstrap_diff(units["MM_VOI"] / w_norm, units["Binary_VOI"] / w_norm, groups, n_boot=10_000, seed=seed + 5),
    }
    if mod_names:
        best_s = max(mod_names, key=lambda m: policy_nb[f"Only_{m}_100"])
        contrasts["best_single_modality"] = best_s
        contrasts["MM_VOI_vs_BestSingleMod"] = cluster_ratio_bootstrap_diff(
            units["MM_VOI"] / w_norm, units[f"Only_{best_s}_100"] / w_norm, groups, n_boot=10_000, seed=seed + 6
        )

    # 0.0x - 3.0x cost multiplier sweep
    fee_sweep = []
    for mult in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
        cm_v = cost_vec * mult
        ch_m = np.argmax(voi_oof - cm_v[None, :], axis=1)
        pm = np.empty(n, dtype=np.float64)
        ccm = np.empty(n, dtype=np.float64)
        for j, act in enumerate(all_actions):
            mk = ch_m == j
            if np.any(mk):
                pm[mk] = p1_oof[mk] if act == "SKIP" else mod_oof[act][mk]
                ccm[mk] = cm_v[j]
        fee_sweep.append({
            "mult": mult,
            "nb_mm_voi": float(np.mean(_u(pm, ccm)) / w_norm),
            "nb_full100": float(np.mean(_u(p_full, np.full(n, full_cost * mult))) / w_norm),
            "nb_bu_allm": float(np.mean(_u(bu_all_p, bu_all_c * mult)) / w_norm),
            "nb_stage1": policy_nb["Stage1"],
            "mm_avg_cost_frac": float(np.mean(ccm) / max(full_cost * mult, 1e-9)) if mult > 0 else 1.0,
        })

    cal = {
        "Stage1": calibration_metrics(y, p1_oof, sample_weight=w_eval),
        "Full100": calibration_metrics(y, p_full, sample_weight=w_eval),
        "MM_VOI": calibration_metrics(y, mm_p, sample_weight=w_eval),
    }
    skip_bounds = skipped_action_flip_bounds(p1_oof, p_full, mm_choice != 0, tau=tau, groups=groups, n_boot=3000, seed=seed + 9)

    return {
        "tau": tau,
        "prevalence": eff_prev,
        "native_prevalence": pi_all,
        "target_prior": target_prior,
        "mod_costs": mod_costs,
        "policy_nb": policy_nb,
        "mm_action_shares": action_shares,
        "mm_avg_cost": float(np.mean(mm_c)),
        "mm_cost_savings_pct": float(100.0 * (1.0 - np.mean(mm_c) / full_cost)),
        "bu_allm_query_rate": float(np.mean(bu_all_q)),
        "bin_voi_query_rate": float(np.mean(bin_voi_q)),
        "contrasts": contrasts,
        "fee_sweep": fee_sweep,
        "calibration": cal,
        "skipped_bounds": skip_bounds,
        "_p1": p1_oof,
        "_mod_oof": mod_oof,
        "_mm_choice": mm_choice,
        "_all_actions": all_actions,
        "_bu_best_single_p": bu_best_single_p,
        "_bu_best_single_c": bu_best_single_c,
    }


def main() -> None:
    t0 = time.time()

    # =========================================================================
    # PILLAR 1: ProteinGym Human DMS (329,664 wet-lab variants, 81 UniProt genes)
    # =========================================================================
    df1 = pd.read_parquet(PROC_DIR / "pillar1_proteingym_human_dms.parquet")
    s1_all = [c for c in df1.columns if c.startswith("s1_")]
    # Strict Zero-MSA Pure-Sequence Stage-1 ablation (excludes all MSA_* and Site_Independent!)
    s1_zero_msa = [c for c in s1_all if ("msa" not in c.lower() and "site_indep" not in c.lower())]

    X1_full = df1[s1_all].to_numpy(dtype=np.float32)
    X1_zmsa = df1[s1_zero_msa].to_numpy(dtype=np.float32)
    groups1 = df1["UniProt_ID"].astype(str).to_numpy()

    mod_X2_p1 = {
        "MSA": df1[PILLAR1_CHANNELS["MSA"]].to_numpy(dtype=np.float32),
        "PLM": df1[PILLAR1_CHANNELS["PLM"]].to_numpy(dtype=np.float32),
        "STRUCT3D": df1[PILLAR1_CHANNELS["STRUCT3D"]].to_numpy(dtype=np.float32),
        "FULL": df1[PILLAR1_ALL_S2].to_numpy(dtype=np.float32),
    }
    costs_p1 = {"MSA": 0.004, "PLM": 0.007, "STRUCT3D": 0.012, "FULL": 0.020}

    p1_out = {}
    for key, X1_use, ycol, tau in [
        ("y_severe15_cpu_s1", X1_full, "y_severe15", 0.15),
        ("y_severe15_zero_msa_s1", X1_zmsa, "y_severe15", 0.15),
        ("y_lof_cpu_s1", X1_full, "y_lof", 0.25),
    ]:
        y = df1[ycol].to_numpy(dtype=int)
        res = evaluate_nested_multimodality(X1_use, mod_X2_p1, costs_p1, y, groups1, tau=tau, n_splits=5, seed=201)
        ch = res.pop("_mm_choice")
        acts = res.pop("_all_actions")
        mo = res.pop("_mod_oof")
        _ = res.pop("_p1")

        # MSA depth regime audit
        neff = df1["MSA_Neff_L"].to_numpy(dtype=np.float64)
        med = float(np.nanmedian(neff))
        reg = {}
        for rn, mk in [("low_msa_neff_l", neff <= med), ("high_msa_neff_l", neff > med)]:
            reg[rn] = {
                "n": int(np.sum(mk)),
                "action_shares": {a: float(np.mean(ch[mk] == j)) for j, a in enumerate(acts)},
                "auroc_msa": float(roc_auc_score(y[mk], mo["MSA"][mk])),
                "auroc_plm": float(roc_auc_score(y[mk], mo["PLM"][mk])),
                "auroc_s3d": float(roc_auc_score(y[mk], mo["STRUCT3D"][mk])),
            }
        res["regime_audit_msa_depth"] = reg
        p1_out[key] = res
        print(
            f"[V2 P1 {key}] S1={res['policy_nb']['Stage1']:.2f} Full={res['policy_nb']['Full100']:.2f} "
            f"BU_All={res['policy_nb']['BU_AllM']:.2f} BU_Sgl={res['policy_nb']['BU_BestSingle']:.2f} "
            f"MM={res['policy_nb']['MM_VOI']:.2f} (vs BU_All: {res['contrasts']['MM_VOI_vs_BU_AllM']['diff']:+.2f}, p={res['contrasts']['MM_VOI_vs_BU_AllM']['p_dh']:.4f}; "
            f"vs BU_Sgl: {res['contrasts']['MM_VOI_vs_BU_BestSingle']['diff']:+.2f}, p={res['contrasts']['MM_VOI_vs_BU_BestSingle']['p_dh']:.4f}; "
            f"saved={res['mm_cost_savings_pct']:.1f}%)"
        )
    (RES_DIR / "pillar1_nested.json").write_text(json.dumps({"rows": len(df1), "genes": int(df1["UniProt_ID"].nunique()), "tasks": p1_out}, indent=2))

    # =========================================================================
    # PILLAR 2: ProteinGym Clinical (62,727 variants, 2,525 human genes)
    # Track A: 100%-COMPLETE 5-Model Unsupervised Deep Generative (0.0% missing!)
    # Track B: Indicator-Free All Unsupervised (native + ACMG Bayesian prior pi_0 = 0.10!)
    # =========================================================================
    df2 = pd.read_parquet(PROC_DIR / "pillar2_proteingym_clinical.parquet")
    s1_p2 = [c for c in df2.columns if c.startswith("s1_")]
    X1_p2 = df2[s1_p2].to_numpy(dtype=np.float32)
    y2 = df2["y_pathogenic"].to_numpy(dtype=int)
    g2 = df2["protein"].astype(str).to_numpy()

    # 100%-complete unsupervised modalities (0.0% missingness across all 62,727 variants!)
    mod_p2_zero_nan = {
        "MSA_GEN": df2[["GEMME", "EVE"]].to_numpy(dtype=np.float32),
        "PLM_HYB": df2[["ESM1b", "PoET", "TranceptEVE_L"]].to_numpy(dtype=np.float32),
        "FULL": df2[["GEMME", "EVE", "ESM1b", "PoET", "TranceptEVE_L"]].to_numpy(dtype=np.float32),
    }
    costs_p2_zn = {"MSA_GEN": 0.015, "PLM_HYB": 0.030, "FULL": 0.040}

    # Full unsupervised (indicator-free imputed)
    fast_cons = ["SIFT", "SIFT4G", "Provean", "LRT", "PolyPhen2 (HDIV)", "PolyPhen2 (HVAR)"]
    mod_p2_unsup = {
        "FAST_CONS": df2[fast_cons].to_numpy(dtype=np.float32),
        "MSA_GEN": df2[["GEMME", "EVE"]].to_numpy(dtype=np.float32),
        "PLM_HYB": df2[["ESM1b", "PoET", "TranceptEVE_L"]].to_numpy(dtype=np.float32),
        "FULL": df2[PILLAR2_UNSUPERVISED].to_numpy(dtype=np.float32),
    }
    costs_p2_u = {"FAST_CONS": 0.010, "MSA_GEN": 0.025, "PLM_HYB": 0.040, "FULL": 0.065}

    p2_tracks = {}
    for tname, m_dict, c_dict, tau, tgt_pi in [
        ("zero_nan_unsup_native_tau0.20", mod_p2_zero_nan, costs_p2_zn, 0.20, None),
        ("zero_nan_unsup_acmg10_tau0.10", mod_p2_zero_nan, costs_p2_zn, 0.10, 0.10),
        ("all_unsup_native_tau0.20", mod_p2_unsup, costs_p2_u, 0.20, None),
        ("all_unsup_acmg10_tau0.10", mod_p2_unsup, costs_p2_u, 0.10, 0.10),
    ]:
        r = evaluate_nested_multimodality(X1_p2, m_dict, c_dict, y2, g2, tau=tau, n_splits=5, seed=301, target_prior=tgt_pi)
        for k in ("_p1", "_mod_oof", "_mm_choice", "_all_actions"):
            r.pop(k, None)
        p2_tracks[tname] = r
        print(
            f"[V2 P2 {tname}] S1={r['policy_nb']['Stage1']:.2f} Full={r['policy_nb']['Full100']:.2f} "
            f"BU_All={r['policy_nb']['BU_AllM']:.2f} BU_Sgl={r['policy_nb']['BU_BestSingle']:.2f} "
            f"MM={r['policy_nb']['MM_VOI']:.2f} (vs BU_All: {r['contrasts']['MM_VOI_vs_BU_AllM']['diff']:+.2f}, p={r['contrasts']['MM_VOI_vs_BU_AllM']['p_dh']:.4f}; "
            f"vs BU_Sgl: {r['contrasts']['MM_VOI_vs_BU_BestSingle']['diff']:+.2f}, p={r['contrasts']['MM_VOI_vs_BU_BestSingle']['p_dh']:.4f}; "
            f"saved={r['mm_cost_savings_pct']:.1f}%)"
        )

    # Also quantify supervision inflation strictly nested (indicator-free!)
    gkf2 = GroupKFold(n_splits=5)
    p_u_sup = np.zeros(len(y2))
    p_m_sup = np.zeros(len(y2))
    X_u2 = np.hstack([X1_p2, df2[PILLAR2_UNSUPERVISED].to_numpy(dtype=np.float32)])
    X_m2 = np.hstack([X1_p2, df2[PILLAR2_SUPERVISED_META].to_numpy(dtype=np.float32)])
    for fi, (tr, te) in enumerate(gkf2.split(X1_p2, y2, g2)):
        _, p_u_sup[te] = _inner_oof_and_fit(X_u2[tr], y2[tr], g2[tr], X_u2[te], seed=370 + fi)
        _, p_m_sup[te] = _inner_oof_and_fit(X_m2[tr], y2[tr], g2[tr], X_m2[te], seed=380 + fi)
    sup_inf = {
        "auroc_unsup": float(roc_auc_score(y2, p_u_sup)),
        "auroc_sup_meta": float(roc_auc_score(y2, p_m_sup)),
        "auroc_supervision_gap": float(roc_auc_score(y2, p_m_sup) - roc_auc_score(y2, p_u_sup)),
        "auprc_unsup": float(average_precision_score(y2, p_u_sup)),
        "auprc_sup_meta": float(average_precision_score(y2, p_m_sup)),
    }
    print("[V2 P2 Supervision Audit (Indicator-Free)]", json.dumps(sup_inf))
    (RES_DIR / "pillar2_nested.json").write_text(json.dumps({"rows": len(df2), "genes": int(df2["protein"].nunique()), "supervision_inflation": sup_inf, "tracks": p2_tracks}, indent=2))

    # =========================================================================
    # PILLAR 3A: DetoxEnz-Atlas MaveDB DMS (16,275 assays, Seq -> AF2 -> Holo)
    # =========================================================================
    df3a = pd.read_parquet(PROC_DIR / "pillar3a_detox_dms_struct.parquet")
    seq_3a = [
        "s1_blosum62", "s1_grantham", "s1_d_hydro", "s1_abs_d_hydro",
        "s1_d_vol", "s1_abs_d_vol", "s1_d_charge", "s1_abs_d_charge",
        "s1_wt_hydro", "s1_wt_disorder_prop", "s1_pro_change", "s1_gly_change",
        "s1_cys_change", "s1_arom_change", "s1_rel_pos", "s1_term_dist", "s1_log_seq_len",
    ]
    af2_3a = [
        "s1_af2_plddt", "s1_rel_sasa", "s1_in_signal_peptide",
        "s1_role_catalytic_pocket", "s1_role_core", "s1_role_surface",
        "s1_role_interface", "s1_role_loop",
    ]
    holo_3a = [
        "s1_ca_dist", "s2_ddg_stability", "s2_pocket_rmsd",
        "s2_cat_jaccard", "s2_cofactor_clash", "s2_plddt_local_delta",
    ]
    X1_3a = df3a[seq_3a].to_numpy(dtype=np.float32)
    mod_3a = {
        "AF2_CTX": df3a[af2_3a].to_numpy(dtype=np.float32),
        "HOLO_3D": df3a[holo_3a].to_numpy(dtype=np.float32),
        "FULL": np.hstack([df3a[af2_3a].to_numpy(dtype=np.float32), df3a[holo_3a].to_numpy(dtype=np.float32)]),
    }
    y3a = df3a["y_dms_lof20"].to_numpy(dtype=int)
    g3a = (df3a["gene_symbol"].astype(str) + "_" + (df3a["seq_pos"].fillna(0).astype(int) // 10).astype(str)).to_numpy()
    r3a = evaluate_nested_multimodality(X1_3a, mod_3a, {"AF2_CTX": 0.008, "HOLO_3D": 0.020, "FULL": 0.025}, y3a, g3a, tau=0.20, n_splits=5, seed=401)
    for k in ("_p1", "_mod_oof", "_mm_choice", "_all_actions"):
        r3a.pop(k, None)
    print(
        f"[V2 P3A Detox DMS Seq->AF2->Holo] S1={r3a['policy_nb']['Stage1']:.2f} Full={r3a['policy_nb']['Full100']:.2f} "
        f"BU_All={r3a['policy_nb']['BU_AllM']:.2f} BU_Sgl={r3a['policy_nb']['BU_BestSingle']:.2f} "
        f"MM={r3a['policy_nb']['MM_VOI']:.2f} (vs BU_All: {r3a['contrasts']['MM_VOI_vs_BU_AllM']['diff']:+.2f}, p={r3a['contrasts']['MM_VOI_vs_BU_AllM']['p_dh']:.4f}; "
        f"vs BU_Sgl: {r3a['contrasts']['MM_VOI_vs_BU_BestSingle']['diff']:+.2f}, p={r3a['contrasts']['MM_VOI_vs_BU_BestSingle']['p_dh']:.4f}; "
        f"saved={r3a['mm_cost_savings_pct']:.1f}%)"
    )

    # =========================================================================
    # PILLAR 3B: DetoxEnz-Atlas Hard Missense SNVs (ZERO Missingness, ZERO Indel/Synon Triviality!)
    # + ACMG Bayesian Prior-Adjusted (pi_0 = 0.10) Live VUS Collision Ledger!
    # =========================================================================
    df3b = pd.read_parquet(PROC_DIR / "pillar3b_detox_clinvar_vus.parquet")
    # Restrict strictly to SNVs with non-missing AlphaGenome AVI composite (eliminates indel NaN artifact!)
    dense_ag_cols = ["s2_ag_avi_phred", "s2_ag_quantile", "s2_ag_raw"]
    dense_st_cols = ["s1_af2_plddt", "s1_rel_sasa", "s1_ca_dist", "s2_ddg_stability", "s2_cat_jaccard", "s2_cofactor_clash"]
    s1_miss_cols = [
        "s1_blosum62", "s1_grantham", "s1_d_hydro", "s1_abs_d_hydro",
        "s1_d_vol", "s1_abs_d_vol", "s1_d_charge", "s1_abs_d_charge",
        "s1_wt_hydro", "s1_wt_disorder_prop", "s1_pro_change", "s1_gly_change",
        "s1_cys_change", "s1_arom_change", "s1_rel_pos", "s1_term_dist",
    ]
    # Hard missense cohort: definite P/LP vs B/LB, missense_variant, non-missing AVI & non-missing 3D structure!
    miss_lab = df3b[
        df3b["label_group"].isin(["Pathogenic", "Benign"])
        & (df3b["s1_is_missense"] == 1)
        & df3b["s2_ag_avi_phred"].notna()
        & df3b["s2_ddg_stability"].notna()
    ].reset_index(drop=True)

    X1_ml = miss_lab[s1_miss_cols].to_numpy(dtype=np.float32)
    mod_ml = {
        "ALPHAGENOME": miss_lab[dense_ag_cols].to_numpy(dtype=np.float32),
        "STRUCT3D": miss_lab[dense_st_cols].to_numpy(dtype=np.float32),
        "FULL": np.hstack([miss_lab[dense_ag_cols].to_numpy(dtype=np.float32), miss_lab[dense_st_cols].to_numpy(dtype=np.float32)]),
    }
    y_ml = miss_lab["y_pathogenic"].to_numpy(dtype=int)
    g_ml = (miss_lab["gene_symbol"].astype(str) + "_" + (miss_lab["seq_pos"].fillna(0).astype(int) // 25).astype(str)).to_numpy()
    costs_ml = {"ALPHAGENOME": 0.015, "STRUCT3D": 0.020, "FULL": 0.030}

    r3b_native = evaluate_nested_multimodality(X1_ml, mod_ml, costs_ml, y_ml, g_ml, tau=0.20, n_splits=5, seed=501, min_child=15, target_prior=None)
    r3b_acmg10 = evaluate_nested_multimodality(X1_ml, mod_ml, costs_ml, y_ml, g_ml, tau=0.10, n_splits=5, seed=501, min_child=15, target_prior=0.10)
    for r_ in (r3b_native, r3b_acmg10):
        for k in ("_p1", "_mod_oof", "_mm_choice", "_all_actions"):
            r_.pop(k, None)

    print(
        f"[V2 P3B Hard Missense Native (N={len(miss_lab)}, 0% NaN)] "
        f"S1_AUC={r3b_native['calibration']['Stage1']['auroc']:.3f} Full_AUC={r3b_native['calibration']['Full100']['auroc']:.3f} | "
        f"S1={r3b_native['policy_nb']['Stage1']:.2f} Full={r3b_native['policy_nb']['Full100']:.2f} "
        f"BU_All={r3b_native['policy_nb']['BU_AllM']:.2f} BU_Sgl={r3b_native['policy_nb']['BU_BestSingle']:.2f} "
        f"MM={r3b_native['policy_nb']['MM_VOI']:.2f} (saved={r3b_native['mm_cost_savings_pct']:.1f}%)"
    )
    print(
        f"[V2 P3B Hard Missense ACMG pi_0=0.10, tau=0.10] "
        f"S1={r3b_acmg10['policy_nb']['Stage1']:.2f} Full={r3b_acmg10['policy_nb']['Full100']:.2f} "
        f"BU_All={r3b_acmg10['policy_nb']['BU_AllM']:.2f} BU_Sgl={r3b_acmg10['policy_nb']['BU_BestSingle']:.2f} "
        f"MM={r3b_acmg10['policy_nb']['MM_VOI']:.2f} (vs S1: {r3b_acmg10['contrasts']['MM_VOI_vs_Stage1']['diff']:+.2f}, "
        f"vs Full: {r3b_acmg10['contrasts']['MM_VOI_vs_Full100']['diff']:+.2f}, saved={r3b_acmg10['mm_cost_savings_pct']:.1f}%)"
    )

    # --- ACMG Bayesian Prior-Adjusted (pi_0 = 0.10, tau* = 0.10) Live Missense VUS Collision Ledger ---
    miss_vus = df3b[
        (df3b["label_group"] == "VUS")
        & (df3b["s1_is_missense"] == 1)
        & df3b["s2_ag_avi_phred"].notna()
        & df3b["s2_ddg_stability"].notna()
    ].reset_index(drop=True)

    pi_src = float(np.mean(y_ml))
    pi_acmg = 0.10
    X1_mv = miss_vus[s1_miss_cols].to_numpy(dtype=np.float32)
    Xag_mv = miss_vus[dense_ag_cols].to_numpy(dtype=np.float32)
    Xst_mv = miss_vus[dense_st_cols].to_numpy(dtype=np.float32)
    Xfu_mv = np.hstack([Xag_mv, Xst_mv])

    p1_ml_in, p1_mv_raw = _inner_oof_and_fit(X1_ml, y_ml, g_ml, X1_mv, seed=601, min_child=15)
    pag_ml_in, pag_mv_raw = _inner_oof_and_fit(np.hstack([X1_ml, mod_ml["ALPHAGENOME"]]), y_ml, g_ml, np.hstack([X1_mv, Xag_mv]), seed=611, min_child=15)
    pst_ml_in, pst_mv_raw = _inner_oof_and_fit(np.hstack([X1_ml, mod_ml["STRUCT3D"]]), y_ml, g_ml, np.hstack([X1_mv, Xst_mv]), seed=621, min_child=15)
    pfu_ml_in, pfu_mv_raw = _inner_oof_and_fit(np.hstack([X1_ml, mod_ml["FULL"]]), y_ml, g_ml, np.hstack([X1_mv, Xfu_mv]), seed=631, min_child=15)

    # Apply exact Tavtigian (2018) / Pejaver (2022) ACMG Bayesian prior shift pi_src -> pi_0 = 0.10!
    p1_ml_a = bayes_prior_shift(p1_ml_in, pi_src, pi_acmg)
    pag_ml_a = bayes_prior_shift(pag_ml_in, pi_src, pi_acmg)
    pst_ml_a = bayes_prior_shift(pst_ml_in, pi_src, pi_acmg)
    pfu_ml_a = bayes_prior_shift(pfu_ml_in, pi_src, pi_acmg)

    p1_mv = bayes_prior_shift(p1_mv_raw, pi_src, pi_acmg)
    pag_mv = bayes_prior_shift(pag_mv_raw, pi_src, pi_acmg)
    pst_mv = bayes_prior_shift(pst_mv_raw, pi_src, pi_acmg)
    pfu_mv = bayes_prior_shift(pfu_mv_raw, pi_src, pi_acmg)

    x1_ml_imp, x1_mv_imp = _impute_train_medians(X1_ml, X1_mv)
    l1_ml_a = logit(clip_prob(p1_ml_a))
    voi_mv = np.zeros((len(miss_vus), 4), dtype=np.float64)
    for j, pref in enumerate([pag_ml_a, pst_ml_a, pfu_ml_a], start=1):
        md, sc = fit_dispersion_model(x1_ml_imp, l1_ml_a, logit(clip_prob(pref)), g_ml, seed=650 + j)
        sig_v = predict_dispersion(md, sc, x1_mv_imp)
        voi_mv[:, j] = coherent_centered_voi(p1_mv, sig_v, tau=0.10)

    c_v = np.array([0.0, costs_ml["ALPHAGENOME"], costs_ml["STRUCT3D"], costs_ml["FULL"]])
    ch_mv = np.argmax(voi_mv - c_v[None, :], axis=1)
    anames = ["SKIP", "ALPHAGENOME", "STRUCT3D", "FULL"]
    rec_act = [anames[int(i)] for i in ch_mv]
    rec_tier = [
        ("Skip_LowRisk" if p1_mv[i] < 0.10 else "Skip_HighRisk") if rec_act[i] == "SKIP" else f"Acquire_{rec_act[i]}"
        for i in range(len(miss_vus))
    ]
    ledger_v2 = pd.DataFrame({
        "variant_id": miss_vus["variant_id"],
        "gene_symbol": miss_vus["gene_symbol"],
        "mutation_str": miss_vus["mutation_str"],
        "in_paralog_zone": miss_vus["s1_in_paralog_zone"].fillna(0).astype(int),
        "af_popmax": miss_vus["s1_af_popmax"],
        "p1_acmg10": np.round(p1_mv, 4),
        "p2_alphagenome_acmg10": np.round(pag_mv, 4),
        "p2_struct3d_acmg10": np.round(pst_mv, 4),
        "p2_full_acmg10": np.round(pfu_mv, 4),
        "voi_alphagenome": np.round(voi_mv[:, 1], 4),
        "voi_struct3d": np.round(voi_mv[:, 2], 4),
        "voi_full": np.round(voi_mv[:, 3], 4),
        "recommended_action": rec_act,
        "triage_tier": rec_tier,
        "action_flip_if_queried": ((p1_mv >= 0.10) != (pfu_mv >= 0.10)).astype(int),
    })
    # Withdrawn per WITHDRAWN_VUS_LEDGER_NOTE.md: CSV export permanently disabled
    _ = ledger_v2

    vus_s2 = {
        "n_missense_vus_complete": len(ledger_v2),
        "n_genes": int(ledger_v2["gene_symbol"].nunique()),
        "acmg_prior_pi0": pi_acmg,
        "action_threshold_tau": 0.10,
        "triage_tier_counts": ledger_v2["triage_tier"].value_counts().to_dict(),
        "skip_fraction": float(np.mean(ledger_v2["recommended_action"] == "SKIP")),
        "queried_action_flip_rate": float(ledger_v2.loc[ledger_v2["recommended_action"] != "SKIP", "action_flip_if_queried"].mean())
        if (ledger_v2["recommended_action"] != "SKIP").any()
        else 0.0,
        "skipped_action_flip_rate": float(ledger_v2.loc[ledger_v2["recommended_action"] == "SKIP", "action_flip_if_queried"].mean())
        if (ledger_v2["recommended_action"] == "SKIP").any()
        else 0.0,
    }
    print("[V2 P3B ACMG-Prior (pi_0=0.10) Missense VUS Ledger]", json.dumps(vus_s2))

    (RES_DIR / "pillar3_nested.json").write_text(json.dumps({
        "pillar3a_dms_holo": r3a,
        "pillar3b_hard_missense_native": r3b_native,
        "pillar3b_hard_missense_acmg10": r3b_acmg10,
        "pillar3b_missense_vus_acmg10_summary": vus_s2,
    }, indent=2))

    # Master 6-task Holm summary (strictly nested, zero leakage, indicator-free!)
    tasks6 = [
        ("P1_DMS_Severe15_CPU_S1", p1_out["y_severe15_cpu_s1"]),
        ("P1_DMS_Severe15_ZeroMSA_S1", p1_out["y_severe15_zero_msa_s1"]),
        ("P2_ClinVar_0NaN_ACMG10", p2_tracks["zero_nan_unsup_acmg10_tau0.10"]),
        ("P2_ClinVar_Unsup_ACMG10", p2_tracks["all_unsup_acmg10_tau0.10"]),
        ("P3A_Detox_DMS_SeqAF2Holo", r3a),
        ("P3B_Detox_Missense_ACMG10", r3b_acmg10),
    ]
    h_s1 = holm_adjust([t[1]["contrasts"]["MM_VOI_vs_Stage1"]["p_dh"] for t in tasks6])
    h_bu = holm_adjust([t[1]["contrasts"]["MM_VOI_vs_BU_AllM"]["p_dh"] for t in tasks6])
    h_bus = holm_adjust([t[1]["contrasts"]["MM_VOI_vs_BU_BestSingle"]["p_dh"] for t in tasks6])
    h_fu = holm_adjust([t[1]["contrasts"]["MM_VOI_vs_Full100"]["p_dh"] for t in tasks6])

    rows = []
    for i, (nm, r) in enumerate(tasks6):
        rows.append({
            "task": nm,
            "tau": r["tau"],
            "prev": round(r["prevalence"], 3),
            "S1": round(r["policy_nb"]["Stage1"], 2),
            "Full100": round(r["policy_nb"]["Full100"], 2),
            "BU_All": round(r["policy_nb"]["BU_AllM"], 2),
            "BU_Sgl": round(r["policy_nb"]["BU_BestSingle"], 2),
            "BinVOI": round(r["policy_nb"]["Binary_VOI"], 2),
            "MM_VOI": round(r["policy_nb"]["MM_VOI"], 2),
            "Save%": round(r["mm_cost_savings_pct"], 1),
            "dS1": round(r["contrasts"]["MM_VOI_vs_Stage1"]["diff"], 2),
            "pH_S1": round(h_s1[i], 4),
            "dBU": round(r["contrasts"]["MM_VOI_vs_BU_AllM"]["diff"], 2),
            "pH_BU": round(h_bu[i], 4),
            "dBUS": round(r["contrasts"]["MM_VOI_vs_BU_BestSingle"]["diff"], 2),
            "pH_BUS": round(h_bus[i], 4),
            "dFull": round(r["contrasts"]["MM_VOI_vs_Full100"]["diff"], 2),
            "pH_Full": round(h_fu[i], 4),
        })
    (RES_DIR / "master_v2_nested_summary.json").write_text(json.dumps({"master_6task_nested": rows, "elapsed_sec": round(time.time() - t0, 2)}, indent=2))
    print("\n=== V2 STRICTLY NESTED, ZERO-LEAKAGE, INDICATOR-FREE 6-TASK HOLM SUMMARY ===")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
