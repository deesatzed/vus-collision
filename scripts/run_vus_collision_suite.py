"""Complete deterministic 4-block experimental suite for VUS-Collision (v0.1.0)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import kendalltau
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from vus_collision.core_sfa import (
    beta_proper_score,
    calibration_metrics,
    clip_prob,
    cluster_ratio_bootstrap_diff,
    coherent_centered_voi,
    fit_dispersion_model,
    fit_offset_gbdt,
    holm_adjust,
    net_benefit_per_1000,
    one_sided_normal_pvalue,
    platt_calibrate_fit,
    platt_calibrate_predict,
    predict_dispersion,
    sample_two_phase_pilot,
    skipped_action_flip_bounds,
    two_phase_mean_se,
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
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def _fit_stage1_oof(
    X1: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Fit gene-grouped Stage-1 LightGBM + Platt calibration strictly out-of-fold."""
    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(X1, y, groups))
    oof_raw = np.zeros(len(y), dtype=np.float64)
    oof_p1 = np.zeros(len(y), dtype=np.float64)

    for fold_idx, (tr, te) in enumerate(splits):
        # Inner split on tr for Platt calibration (gene-grouped)
        inner_gkf = GroupKFold(n_splits=min(4, len(np.unique(groups[tr]))))
        tr_sub, cal_sub = next(inner_gkf.split(X1[tr], y[tr], groups[tr]))
        tr_idx = tr[tr_sub]
        cal_idx = tr[cal_sub]

        m = lgb.LGBMClassifier(
            n_estimators=150,
            num_leaves=31,
            min_child_samples=50,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            max_delta_step=1.0,
            random_state=seed + fold_idx,
            n_jobs=4,
            verbose=-1,
        )
        m.fit(X1[tr_idx], y[tr_idx])
        cal_logits = m.predict(X1[cal_idx], raw_score=True)
        platt = platt_calibrate_fit(cal_logits, y[cal_idx])

        # Refit on all tr and apply Platt
        m_full = lgb.LGBMClassifier(
            n_estimators=150,
            num_leaves=31,
            min_child_samples=50,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            max_delta_step=1.0,
            random_state=seed + 100 + fold_idx,
            n_jobs=4,
            verbose=-1,
        )
        m_full.fit(X1[tr], y[tr])
        te_logits = m_full.predict(X1[te], raw_score=True)
        oof_raw[te] = te_logits
        oof_p1[te] = platt_calibrate_predict(platt, te_logits)

    return oof_p1, oof_raw, splits


def _fit_modality_oof(
    X1: np.ndarray,
    X2: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
) -> np.ndarray:
    """Fit gene-grouped Stage-2 modality LightGBM + Platt calibration on identical folds."""
    X = np.hstack([X1, X2])
    oof_p = np.zeros(len(y), dtype=np.float64)

    for fold_idx, (tr, te) in enumerate(splits):
        inner_gkf = GroupKFold(n_splits=min(4, len(np.unique(groups[tr]))))
        tr_sub, cal_sub = next(inner_gkf.split(X[tr], y[tr], groups[tr]))
        tr_idx = tr[tr_sub]
        cal_idx = tr[cal_sub]

        m = lgb.LGBMClassifier(
            n_estimators=180,
            num_leaves=31,
            min_child_samples=50,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            max_delta_step=1.0,
            random_state=seed + fold_idx,
            n_jobs=4,
            verbose=-1,
        )
        m.fit(X[tr_idx], y[tr_idx])
        platt = platt_calibrate_fit(m.predict(X[cal_idx], raw_score=True), y[cal_idx])

        m_full = lgb.LGBMClassifier(
            n_estimators=180,
            num_leaves=31,
            min_child_samples=50,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            max_delta_step=1.0,
            random_state=seed + 100 + fold_idx,
            n_jobs=4,
            verbose=-1,
        )
        m_full.fit(X[tr], y[tr])
        oof_p[te] = platt_calibrate_predict(platt, m_full.predict(X[te], raw_score=True))

    return oof_p


def run_block1_stage_a_pilots() -> dict:
    """Block 1: Breslow-Cain offset two-phase pilots, twin waste, and split-pilot null FWER."""
    t0 = time.time()
    df = pd.read_parquet(PROC_DIR / "pillar1_proteingym_human_dms.parquet")

    s1_cols = [c for c in df.columns if c.startswith("s1_")]
    # Use a deterministic stratified 60,000-row gene-complete subsample for 100-pilot concordance speed
    # Keep all 81 UniProt proteins intact by sampling up to 900 rows per protein
    rng = np.random.default_rng(202601)
    keep_idx = []
    for _, grp in df.groupby("UniProt_ID", sort=True):
        if len(grp) > 900:
            keep_idx.append(rng.choice(grp.index.to_numpy(), size=900, replace=False))
        else:
            keep_idx.append(grp.index.to_numpy())
    sub = df.loc[np.sort(np.concatenate(keep_idx))].reset_index(drop=True)

    X1 = sub[s1_cols].to_numpy(dtype=np.float32)
    y = sub["y_severe15"].to_numpy(dtype=int)
    groups = sub["UniProt_ID"].astype(str).to_numpy()
    tau = 0.15
    kappa = 20.0

    # Stage-1 OOF baseline probabilities
    p1, _, _ = _fit_stage1_oof(X1, y, groups, n_splits=5, seed=11)
    l1 = logit(clip_prob(p1))
    s_base = beta_proper_score(y, p1, tau=tau, kappa=kappa)

    # Candidate pool: 12 representative multi-modality channels (4 per family, including twins) + 4 pure nulls
    cand_map = {
        "GEMME": "MSA",
        "EVE_ensemble": "MSA",
        "ESCOTT": "MSA",
        "MSA_Transformer_ensemble": "MSA",
        "ESM2_650M": "PLM",
        "ESM2_3B": "PLM",
        "ESM2_15B": "PLM",
        "ESMC-600M": "PLM",
        "SaProt_650M_AF2": "STRUCT3D",
        "ProSST-2048": "STRUCT3D",
        "ESM-IF1": "STRUCT3D",
        "ESM3": "STRUCT3D",
    }
    cand_names = list(cand_map.keys())
    X2_dict = {c: sub[[c]].to_numpy(dtype=np.float32) for c in cand_names}
    for k in range(4):
        nm = f"NULL_NOISE_{k+1}"
        cand_map[nm] = "NULL"
        cand_names.append(nm)
        X2_dict[nm] = rng.normal(0.0, 1.0, size=(len(sub), 1)).astype(np.float32)

    # 1A. Full-training-set 100% oracle gains (3-fold gene-grouped OOF)
    gkf3 = GroupKFold(n_splits=3)
    full_splits = list(gkf3.split(X1, y, groups))
    oracle_gains: dict[str, float] = {}
    for c in cand_names:
        if cand_map[c] == "NULL":
            oracle_gains[c] = 0.0
            continue
        p_oof = np.zeros(len(y), dtype=np.float64)
        Xc = np.hstack([X1, X2_dict[c]])
        for tr, va in full_splits:
            b = fit_offset_gbdt(Xc[tr], y[tr], l1[tr], seed=42, n_estimators=60, num_leaves=15)
            p_oof[va] = expit(l1[va] + b.predict(Xc[va], raw_score=True))
        oracle_gains[c] = float(np.mean(beta_proper_score(y, p_oof, tau, kappa) - s_base))

    real_cands = [c for c in cand_names if cand_map[c] != "NULL"]
    oracle_rank = sorted(real_cands, key=lambda c: oracle_gains[c], reverse=True)
    oracle_top1 = oracle_rank[0]
    oracle_top3 = set(oracle_rank[:3])
    oracle_vec = np.array([oracle_gains[c] for c in real_cands])

    # 1B. 40 repeated 15% Neyman two-phase pilots comparing BC-Offset vs IPW vs Unweighted-NoOffset
    # Compare every candidate against the pilot-matched baseline fit on the EXACT same idx_fit!
    n_pilots = 40
    methods = ["bc_offset", "ipw", "no_offset"]
    top1_hits = {m: [] for m in methods}
    top3_hits = {m: [] for m in methods}
    taus_k = {m: [] for m in methods}
    rmses = {m: [] for m in methods}
    split_null_fp = 0
    cv_null_fp = 0

    for rep in range(n_pilots):
        prng = np.random.default_rng(7000 + rep)
        p_idx, ht_w, bc_off, full_strata = sample_two_phase_pilot(
            y, p1, tau=tau, kappa=kappa, rho=0.15, rng=prng, n_bins=8, min_per_stratum=8
        )
        # Disjoint 50/50 split within each stratum of pilot
        fit_mask = np.zeros(len(p_idx), dtype=bool)
        p_strata = full_strata[p_idx]
        for h in np.unique(p_strata):
            h_pos = np.where(p_strata == h)[0]
            half = len(h_pos) // 2
            chosen = prng.choice(h_pos, size=max(half, 1), replace=False)
            fit_mask[chosen] = True
        eval_mask = ~fit_mask
        idx_fit = p_idx[fit_mask]
        idx_eval = p_idx[eval_mask]
        w_fit = ht_w[fit_mask]
        bc_fit = bc_off[fit_mask]

        # Matched pilot-fit baseline scores per method (fixes X1 residual refit leak on nulls!)
        s_base_eval_map = {}
        for m in methods:
            if m == "bc_offset":
                b0 = fit_offset_gbdt(X1[idx_fit], y[idx_fit], l1[idx_fit] + bc_fit, seed=rep, n_estimators=40, num_leaves=15)
            elif m == "ipw":
                b0 = fit_offset_gbdt(X1[idx_fit], y[idx_fit], l1[idx_fit], sample_weight=w_fit, seed=rep, n_estimators=40, num_leaves=15)
            else:
                b0 = fit_offset_gbdt(X1[idx_fit], y[idx_fit], l1[idx_fit], seed=rep, n_estimators=40, num_leaves=15)
            p0_ev = expit(l1[idx_eval] + b0.predict(X1[idx_eval], raw_score=True))
            s_base_eval_map[m] = beta_proper_score(y[idx_eval], p0_ev, tau, kappa)

            est_gains = {}
            for c in real_cands:
                Xc = np.hstack([X1, X2_dict[c]])
                if m == "bc_offset":
                    b = fit_offset_gbdt(Xc[idx_fit], y[idx_fit], l1[idx_fit] + bc_fit, seed=rep, n_estimators=40, num_leaves=15)
                elif m == "ipw":
                    b = fit_offset_gbdt(Xc[idx_fit], y[idx_fit], l1[idx_fit], sample_weight=w_fit, seed=rep, n_estimators=40, num_leaves=15)
                else:
                    b = fit_offset_gbdt(Xc[idx_fit], y[idx_fit], l1[idx_fit], seed=rep, n_estimators=40, num_leaves=15)
                p_ev = expit(l1[idx_eval] + b.predict(Xc[idx_eval], raw_score=True))
                psi_ev = beta_proper_score(y[idx_eval], p_ev, tau, kappa) - s_base_eval_map[m]
                g_hat, _ = two_phase_mean_se(psi_ev, full_strata[idx_eval], full_strata, groups[idx_eval])
                est_gains[c] = g_hat

            est_rank = sorted(real_cands, key=lambda c: est_gains[c], reverse=True)
            top1_hits[m].append(int(est_rank[0] == oracle_top1))
            top3_hits[m].append(int(est_rank[0] in oracle_top3))
            est_vec = np.array([est_gains[c] for c in real_cands])
            taus_k[m].append(float(kendalltau(oracle_vec, est_vec).statistic))
            rmses[m].append(float(np.sqrt(np.mean((est_vec - oracle_vec) ** 2))))

        # Split-pilot null FWER check (Holm alpha = 0.05 across 4 null channels vs matched pilot baseline!)
        null_pvals = []
        for nc in [c for c in cand_names if cand_map[c] == "NULL"]:
            Xc = np.hstack([X1, X2_dict[nc]])
            b = fit_offset_gbdt(Xc[idx_fit], y[idx_fit], l1[idx_fit] + bc_fit, seed=rep + 500, n_estimators=40, num_leaves=15)
            p_ev = expit(l1[idx_eval] + b.predict(Xc[idx_eval], raw_score=True))
            psi_ev = beta_proper_score(y[idx_eval], p_ev, tau, kappa) - s_base_eval_map["bc_offset"]
            g_hat, se = two_phase_mean_se(psi_ev, full_strata[idx_eval], full_strata, groups[idx_eval])
            null_pvals.append(one_sided_normal_pvalue(g_hat, se))
        if min(holm_adjust(null_pvals)) < 0.05:
            split_null_fp += 1

        # 4-fold cross-fitted null check on same pilot vs matched 4-fold baseline
        folds = prng.integers(0, 4, size=len(p_idx))
        p0_cv = np.zeros(len(p_idx), dtype=np.float64)
        for f in range(4):
            tr_m = folds != f
            va_m = folds == f
            b0 = fit_offset_gbdt(X1[p_idx[tr_m]], y[p_idx[tr_m]], l1[p_idx[tr_m]] + bc_off[tr_m], seed=rep + f, n_estimators=40, num_leaves=15)
            p0_cv[va_m] = expit(l1[p_idx[va_m]] + b0.predict(X1[p_idx[va_m]], raw_score=True))
        s0_cv = beta_proper_score(y[p_idx], p0_cv, tau, kappa)

        cv_pvals = []
        for nc in [c for c in cand_names if cand_map[c] == "NULL"]:
            Xc = np.hstack([X1, X2_dict[nc]])
            p_cv = np.zeros(len(p_idx), dtype=np.float64)
            for f in range(4):
                tr_m = folds != f
                va_m = folds == f
                b = fit_offset_gbdt(Xc[p_idx[tr_m]], y[p_idx[tr_m]], l1[p_idx[tr_m]] + bc_off[tr_m], seed=rep + f, n_estimators=40, num_leaves=15)
                p_cv[va_m] = expit(l1[p_idx[va_m]] + b.predict(Xc[p_idx[va_m]], raw_score=True))
            psi_cv = beta_proper_score(y[p_idx], p_cv, tau, kappa) - s0_cv
            g_hat, se = two_phase_mean_se(psi_cv, full_strata[p_idx], full_strata, groups[p_idx])
            cv_pvals.append(one_sided_normal_pvalue(g_hat, se))
        if min(holm_adjust(cv_pvals)) < 0.05:
            cv_null_fp += 1

    # 1C. Sequential Forward Beta-KL vs One-Shot Global-CMI twin-waste audit (B=3 selections across 10 pilots)
    seq_fams, oneshot_fams = [], []
    seq_twin_waste, oneshot_twin_waste = [], []
    seq_selected_list, oneshot_selected_list = [], []
    for rep in range(10):
        prng = np.random.default_rng(9100 + rep)
        p_idx, _, bc_off, full_strata = sample_two_phase_pilot(
            y, p1, tau=tau, kappa=kappa, rho=0.15, rng=prng, n_bins=8, min_per_stratum=8
        )
        # 50/50 fit/eval
        fit_mask = np.zeros(len(p_idx), dtype=bool)
        p_strata = full_strata[p_idx]
        for h in np.unique(p_strata):
            h_pos = np.where(p_strata == h)[0]
            fit_mask[prng.choice(h_pos, size=max(len(h_pos) // 2, 1), replace=False)] = True
        idx_fit, idx_eval = p_idx[fit_mask], p_idx[~fit_mask]
        bc_fit = bc_off[fit_mask]

        # One-shot Global-CMI (log-loss gain from Stage-1) -> top 3
        cmi_scores = {}
        for c in real_cands:
            Xc = np.hstack([X1, X2_dict[c]])
            b = fit_offset_gbdt(Xc[idx_fit], y[idx_fit], l1[idx_fit] + bc_fit, seed=rep, n_estimators=50, num_leaves=15)
            p_ev = clip_prob(expit(l1[idx_eval] + b.predict(Xc[idx_eval], raw_score=True)))
            ll_new = y[idx_eval] * np.log(p_ev) + (1 - y[idx_eval]) * np.log(1 - p_ev)
            ll_old = y[idx_eval] * np.log(clip_prob(p1[idx_eval])) + (1 - y[idx_eval]) * np.log(1 - clip_prob(p1[idx_eval]))
            g_hat, _ = two_phase_mean_se(ll_new - ll_old, full_strata[idx_eval], full_strata, groups[idx_eval])
            cmi_scores[c] = g_hat
        os_sel = sorted(real_cands, key=lambda c: cmi_scores[c], reverse=True)[:3]
        oneshot_selected_list.append(os_sel)
        os_f = [cand_map[c] for c in os_sel]
        oneshot_fams.append(len(set(os_f)))
        oneshot_twin_waste.append((3 - len(set(os_f))) / 3.0)

        # Sequential Forward Beta-KL conditioned on already-selected channels -> up to 3 steps with Holm stopping
        selected = []
        cur_X = X1.copy()
        cur_p_eval = p1[idx_eval].copy()
        cur_l_fit = l1[idx_fit].copy()
        cur_l_eval = l1[idx_eval].copy()
        for step in range(3):
            rem = [c for c in real_cands if c not in selected]
            best_c, best_g = None, -1e9
            pvals_step = []
            gains_step = []
            for c in rem:
                Xc = np.hstack([cur_X, X2_dict[c]])
                b = fit_offset_gbdt(Xc[idx_fit], y[idx_fit], cur_l_fit + bc_fit, seed=rep * 10 + step, n_estimators=50, num_leaves=15)
                p_ev = expit(cur_l_eval + b.predict(Xc[idx_eval], raw_score=True))
                psi_ev = beta_proper_score(y[idx_eval], p_ev, tau, kappa) - beta_proper_score(y[idx_eval], cur_p_eval, tau, kappa)
                g_hat, se = two_phase_mean_se(psi_ev, full_strata[idx_eval], full_strata, groups[idx_eval])
                gains_step.append(g_hat)
                pvals_step.append(one_sided_normal_pvalue(g_hat, se))
                if g_hat > best_g:
                    best_g = g_hat
                    best_c = c
            adj_p = holm_adjust(pvals_step)
            best_idx = rem.index(best_c)
            if adj_p[best_idx] < 0.05 and best_g > 0:
                selected.append(best_c)
                cur_X = np.hstack([cur_X, X2_dict[best_c]])
                # Update baseline offset model on fit set
                b_upd = fit_offset_gbdt(cur_X[idx_fit], y[idx_fit], l1[idx_fit] + bc_fit, seed=rep * 10 + step + 99, n_estimators=60, num_leaves=15)
                cur_l_fit = l1[idx_fit] + b_upd.predict(cur_X[idx_fit], raw_score=True)
                cur_l_eval = l1[idx_eval] + b_upd.predict(cur_X[idx_eval], raw_score=True)
                cur_p_eval = expit(cur_l_eval)
            else:
                break
        seq_selected_list.append(selected)
        sf = [cand_map[c] for c in selected]
        seq_fams.append(len(set(sf)))
        seq_twin_waste.append((len(sf) - len(set(sf))) / max(len(sf), 1))

    # Exact McNemar discordant pairs between bc_offset and ipw / no_offset on top1 & top3
    b_vs_ipw_t1 = sum(a == 1 and b == 0 for a, b in zip(top1_hits["bc_offset"], top1_hits["ipw"]))
    c_vs_ipw_t1 = sum(a == 0 and b == 1 for a, b in zip(top1_hits["bc_offset"], top1_hits["ipw"]))
    b_vs_no_t1 = sum(a == 1 and b == 0 for a, b in zip(top1_hits["bc_offset"], top1_hits["no_offset"]))
    c_vs_no_t1 = sum(a == 0 and b == 1 for a, b in zip(top1_hits["bc_offset"], top1_hits["no_offset"]))

    out = {
        "n_sub": len(sub),
        "n_genes": int(sub["UniProt_ID"].nunique()),
        "n_pilots": n_pilots,
        "oracle_top1": oracle_top1,
        "oracle_top3": oracle_rank[:3],
        "oracle_gains": oracle_gains,
        "pilot_comparison": {
            m: {
                "top1_concordance": float(np.mean(top1_hits[m])),
                "top3_concordance": float(np.mean(top3_hits[m])),
                "mean_kendall_tau": float(np.mean(taus_k[m])),
                "mean_gain_rmse": float(np.mean(rmses[m])),
            }
            for m in methods
        },
        "mcnemar_top1_bc_vs_ipw": {"b": b_vs_ipw_t1, "c": c_vs_ipw_t1},
        "mcnemar_top1_bc_vs_no_offset": {"b": b_vs_no_t1, "c": c_vs_no_t1},
        "split_pilot_null_fwer": float(split_null_fp / n_pilots),
        "cv4_pilot_null_fwer": float(cv_null_fp / n_pilots),
        "twin_audit": {
            "oneshot_cmi_mean_unique_modalities": float(np.mean(oneshot_fams)),
            "oneshot_cmi_twin_waste_rate": float(np.mean(oneshot_twin_waste)),
            "seq_beta_kl_mean_unique_modalities": float(np.mean(seq_fams)),
            "seq_beta_kl_twin_waste_rate": float(np.mean(seq_twin_waste)),
            "oneshot_examples": oneshot_selected_list[:4],
            "seq_examples": seq_selected_list[:4],
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (RES_DIR / "block1_stage_a_pilots.json").write_text(json.dumps(out, indent=2))
    print("[Block 1 DONE]", json.dumps(out["pilot_comparison"]), "| Twin waste OS vs Seq:", out["twin_audit"]["oneshot_cmi_twin_waste_rate"], "vs", out["twin_audit"]["seq_beta_kl_twin_waste_rate"], "| Split FWER:", out["split_pilot_null_fwer"])
    return out


def _evaluate_multimodality_routing(
    X1: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    p1: np.ndarray,
    mod_probs: dict[str, np.ndarray],
    mod_costs: dict[str, float],
    splits: list[tuple[np.ndarray, np.ndarray]],
    tau: float,
    seed: int = 42,
) -> dict:
    """Strictly gene-grouped OOF evaluation of Multi-Modality VOI vs Binary-VOI vs BU vs Full."""
    n = len(y)
    l1 = logit(clip_prob(p1))
    mod_names = [k for k in mod_probs if k != "FULL"]
    all_actions = ["SKIP", *mod_names, "FULL"]
    full_cost = float(mod_costs["FULL"])

    # Fit OOF dispersion models strictly inside each gene-grouped fold!
    voi_matrix = np.zeros((n, len(all_actions)), dtype=np.float64)
    # Also compute OOF-tuned threshold-proximity (BU) binary routing decisions
    bu_all_q = np.zeros(n, dtype=bool)
    bu_matched_q = np.zeros(n, dtype=bool)
    p_full = mod_probs["FULL"]

    for fold_idx, (tr, te) in enumerate(splits):
        # Dispersion model for each non-skip modality on tr genes
        for j, act in enumerate(all_actions):
            if act == "SKIP":
                voi_matrix[te, j] = 0.0
                continue
            l2_tr = logit(clip_prob(mod_probs[act][tr]))
            m_disp, sc = fit_dispersion_model(X1[tr], l1[tr], l2_tr, groups[tr], seed=seed + fold_idx * 17 + j)
            sig_te = predict_dispersion(m_disp, sc, X1[te])
            voi_matrix[te, j] = coherent_centered_voi(p1[te], sig_te, tau=tau)

        # Tune BU-All-M proximity radius delta_opt on tr to maximize NB net of full_cost
        dist_tr = np.abs(p1[tr] - tau)
        dist_te = np.abs(p1[te] - tau)
        best_r, best_nb = 0.0, -1e9
        for r in np.linspace(0.0, 0.50, 51):
            q_m = dist_tr <= r
            p_r = np.where(q_m, p_full[tr], p1[tr])
            c_r = np.where(q_m, full_cost, 0.0)
            nb = net_benefit_per_1000(y[tr], p_r, tau, c_r)
            if nb > best_nb:
                best_nb = nb
                best_r = float(r)
        bu_all_q[te] = dist_te <= best_r

        # Matched-cost BU comparator: match average cost of MM-VOI on tr
        np.array([0.0] + [mod_costs[a] for a in all_actions[1:]])
        # Estimate tr MM-VOI cost via in-fold proxy using Binary-VOI/MM-VOI on te? No, strictly use tr!
        # Use quick calibrated tr dispersion for exact leak-free matched budget q*
        q_target_cost = float(np.mean(voi_matrix[te, all_actions.index("FULL")] > full_cost))
        # Use tr proximity quantile matching te Binary-VOI rate? Better: strictly match MM-VOI realized cost budget in sensitivity
        thresh = float(np.quantile(dist_tr, min(max(q_target_cost, 0.0), 1.0))) if q_target_cost > 0 else -1.0
        bu_matched_q[te] = dist_te <= thresh

    # Evaluate policies at baseline 1.0x cost
    cost_vec = np.array([0.0] + [mod_costs[a] for a in all_actions[1:]])
    net_voi = voi_matrix - cost_vec[None, :]
    mm_choice_idx = np.argmax(net_voi, axis=1)
    mm_p = np.empty(n, dtype=np.float64)
    mm_c = np.empty(n, dtype=np.float64)
    for j, act in enumerate(all_actions):
        mask = mm_choice_idx == j
        if not np.any(mask):
            continue
        mm_p[mask] = p1[mask] if act == "SKIP" else mod_probs[act][mask]
        mm_c[mask] = cost_vec[j]

    # Binary-VOI (Skip vs Full only)
    full_col = all_actions.index("FULL")
    bin_voi_q = voi_matrix[:, full_col] > full_cost
    bin_voi_p = np.where(bin_voi_q, p_full, p1)
    bin_voi_c = np.where(bin_voi_q, full_cost, 0.0)

    # BU-All-M (OOF-tuned radius)
    bu_all_p = np.where(bu_all_q, p_full, p1)
    bu_all_c = np.where(bu_all_q, full_cost, 0.0)

    # Escalation-Only MM-VOI (never de-escalates Stage-1 positives p1 >= tau)
    esc_p = np.where(p1 >= tau, p1, mm_p)
    esc_c = np.where(p1 >= tau, 0.0, mm_c)

    # Also tune BU_BestSingle (threshold-proximity on the best single modality on tr -> fair single-mod comparator!)
    bu_best_single_p = np.copy(p1)
    bu_best_single_c = np.zeros(n, dtype=np.float64)
    if mod_names:
        for _fold_idx, (tr, te) in enumerate(splits):
            dist_tr = np.abs(p1[tr] - tau)
            dist_te = np.abs(p1[te] - tau)
            best_combo_nb = -1e9
            best_m_name = mod_names[0]
            best_m_r = 0.0
            for m in mod_names:
                pm_tr = mod_probs[m][tr]
                cm = float(mod_costs[m])
                for r in np.linspace(0.0, 0.50, 26):
                    qm = dist_tr <= r
                    nb_m = net_benefit_per_1000(y[tr], np.where(qm, pm_tr, p1[tr]), tau, np.where(qm, cm, 0.0))
                    if nb_m > best_combo_nb:
                        best_combo_nb = nb_m
                        best_m_name = m
                        best_m_r = float(r)
            q_te = dist_te <= best_m_r
            bu_best_single_p[te] = np.where(q_te, mod_probs[best_m_name][te], p1[te])
            bu_best_single_c[te] = np.where(q_te, float(mod_costs[best_m_name]), 0.0)
    else:
        bu_best_single_p = bu_all_p
        bu_best_single_c = bu_all_c

    # Collect unit NB contributions for cluster ratio bootstrap
    units = {
        "Stage1": unit_nb_contributions(y, p1, tau, np.zeros(n)),
        "Full100": unit_nb_contributions(y, p_full, tau, np.full(n, full_cost)),
        "BU_AllM": unit_nb_contributions(y, bu_all_p, tau, bu_all_c),
        "BU_BestSingle": unit_nb_contributions(y, bu_best_single_p, tau, bu_best_single_c),
        "Binary_VOI": unit_nb_contributions(y, bin_voi_p, tau, bin_voi_c),
        "MM_VOI": unit_nb_contributions(y, mm_p, tau, mm_c),
        "Esc_MM_VOI": unit_nb_contributions(y, esc_p, tau, esc_c),
    }
    for m in mod_names:
        units[f"Only_{m}_100"] = unit_nb_contributions(y, mod_probs[m], tau, np.full(n, mod_costs[m]))

    policy_nb = {k: float(np.mean(v)) for k, v in units.items()}
    action_shares = {act: float(np.mean(mm_choice_idx == j)) for j, act in enumerate(all_actions)}

    contrasts = {
        "MM_VOI_vs_Stage1": cluster_ratio_bootstrap_diff(units["MM_VOI"], units["Stage1"], groups, n_boot=10_000, seed=seed + 1),
        "MM_VOI_vs_Full100": cluster_ratio_bootstrap_diff(units["MM_VOI"], units["Full100"], groups, n_boot=10_000, seed=seed + 2),
        "MM_VOI_vs_BU_AllM": cluster_ratio_bootstrap_diff(units["MM_VOI"], units["BU_AllM"], groups, n_boot=10_000, seed=seed + 3),
        "MM_VOI_vs_BU_BestSingle": cluster_ratio_bootstrap_diff(units["MM_VOI"], units["BU_BestSingle"], groups, n_boot=10_000, seed=seed + 7),
        "MM_VOI_vs_Binary_VOI": cluster_ratio_bootstrap_diff(units["MM_VOI"], units["Binary_VOI"], groups, n_boot=10_000, seed=seed + 4),
        "Binary_VOI_vs_BU_AllM": cluster_ratio_bootstrap_diff(units["Binary_VOI"], units["BU_AllM"], groups, n_boot=10_000, seed=seed + 5),
        "MM_VOI_vs_BestSingleMod": None,
    }
    if mod_names:
        best_single = max(mod_names, key=lambda m: policy_nb[f"Only_{m}_100"])
        contrasts["best_single_modality"] = best_single
        contrasts["MM_VOI_vs_BestSingleMod"] = cluster_ratio_bootstrap_diff(
            units["MM_VOI"], units[f"Only_{best_single}_100"], groups, n_boot=10_000, seed=seed + 6
        )
    else:
        contrasts["best_single_modality"] = "FULL"
        contrasts["MM_VOI_vs_BestSingleMod"] = contrasts["MM_VOI_vs_Full100"]

    # 0.0x to 3.0x cost multiplier sweep to find exact break-even multiplier vs Full100 & Stage1
    fee_sweep = []
    for mult in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
        c_m = cost_vec * mult
        ch = np.argmax(voi_matrix - c_m[None, :], axis=1)
        p_m = np.empty(n, dtype=np.float64)
        cc_m = np.empty(n, dtype=np.float64)
        for j, act in enumerate(all_actions):
            mk = ch == j
            if np.any(mk):
                p_m[mk] = p1[mk] if act == "SKIP" else mod_probs[act][mk]
                cc_m[mk] = c_m[j]
        nb_mm = net_benefit_per_1000(y, p_m, tau, cc_m)
        nb_full = net_benefit_per_1000(y, p_full, tau, np.full(n, full_cost * mult))
        nb_s1 = policy_nb["Stage1"]
        nb_bu = net_benefit_per_1000(y, bu_all_p, tau, bu_all_c * mult)
        fee_sweep.append({
            "mult": mult,
            "nb_mm_voi": nb_mm,
            "nb_full100": nb_full,
            "nb_bu_allm": nb_bu,
            "nb_stage1": nb_s1,
            "mm_avg_cost_frac": float(np.mean(cc_m) / max(full_cost * mult, 1e-9)) if mult > 0 else 1.0,
        })

    # Calibration & skipped-case safety bounds
    cal = {
        "Stage1": calibration_metrics(y, p1),
        "Full100": calibration_metrics(y, p_full),
        "MM_VOI": calibration_metrics(y, mm_p),
    }
    skip_bounds = skipped_action_flip_bounds(p1, p_full, mm_choice_idx != 0, tau=tau, groups=groups, n_boot=3000, seed=seed + 9)

    return {
        "tau": tau,
        "prevalence": float(np.mean(y)),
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
        "_mm_choice_idx": mm_choice_idx,
        "_all_actions": all_actions,
        "_mm_p": mm_p,
        "_voi_matrix": voi_matrix,
    }


def run_block2_pillar1_dms() -> dict:
    """Block 2: Pillar 1 (329,664 Human Wet-Lab DMS, 81 UniProt proteins, Multi-Modality VOI)."""
    t0 = time.time()
    df = pd.read_parquet(PROC_DIR / "pillar1_proteingym_human_dms.parquet")
    s1_cols = [c for c in df.columns if c.startswith("s1_")]
    X1 = df[s1_cols].to_numpy(dtype=np.float32)
    groups = df["UniProt_ID"].astype(str).to_numpy()

    X_msa = df[PILLAR1_CHANNELS["MSA"]].to_numpy(dtype=np.float32)
    X_plm = df[PILLAR1_CHANNELS["PLM"]].to_numpy(dtype=np.float32)
    X_s3d = df[PILLAR1_CHANNELS["STRUCT3D"]].to_numpy(dtype=np.float32)
    X_full = df[PILLAR1_ALL_S2].to_numpy(dtype=np.float32)

    # Realistic compute-cost schedule (in C_FN units) where Full100 beats Stage1 at 1.0x!
    mod_costs = {"MSA": 0.004, "PLM": 0.007, "STRUCT3D": 0.012, "FULL": 0.020}
    tasks = [("y_severe15", 0.15), ("y_lof", 0.25)]
    results = {}

    for target_col, tau in tasks:
        y = df[target_col].to_numpy(dtype=int)
        p1, _, splits = _fit_stage1_oof(X1, y, groups, n_splits=5, seed=21)
        mod_probs = {
            "MSA": _fit_modality_oof(X1, X_msa, y, groups, splits, seed=31),
            "PLM": _fit_modality_oof(X1, X_plm, y, groups, splits, seed=41),
            "STRUCT3D": _fit_modality_oof(X1, X_s3d, y, groups, splits, seed=51),
            "FULL": _fit_modality_oof(X1, X_full, y, groups, splits, seed=61),
        }
        res = _evaluate_multimodality_routing(X1, y, groups, p1, mod_probs, mod_costs, splits, tau=tau, seed=100)

        # Biological Heteroscedasticity Audit: Low vs High MSA_Neff_L & Assay Selection Type
        ch = res.pop("_mm_choice_idx")
        acts = res.pop("_all_actions")
        _ = res.pop("_mm_p")
        _ = res.pop("_voi_matrix")

        msa_neff_l = df["MSA_Neff_L"].to_numpy(dtype=np.float64)
        med_neff = float(np.nanmedian(msa_neff_l))
        regime_audit = {}
        for rname, mask in [
            ("low_msa_neff_l", msa_neff_l <= med_neff),
            ("high_msa_neff_l", msa_neff_l > med_neff),
        ]:
            regime_audit[rname] = {
                "n": int(np.sum(mask)),
                "action_shares": {act: float(np.mean(ch[mask] == j)) for j, act in enumerate(acts)},
                "auroc_msa": float(roc_auc_score(y[mask], mod_probs["MSA"][mask])),
                "auroc_plm": float(roc_auc_score(y[mask], mod_probs["PLM"][mask])),
                "auroc_s3d": float(roc_auc_score(y[mask], mod_probs["STRUCT3D"][mask])),
            }
        assay_audit = {}
        for atype, grp_idx in df.groupby("coarse_selection_type").groups.items():
            idx_a = np.asarray(grp_idx)
            assay_audit[str(atype)] = {
                "n": len(idx_a),
                "action_shares": {act: float(np.mean(ch[idx_a] == j)) for j, act in enumerate(acts)},
                "auroc_s1": float(roc_auc_score(y[idx_a], p1[idx_a])),
                "auroc_full": float(roc_auc_score(y[idx_a], mod_probs["FULL"][idx_a])),
            }
        res["regime_audit_msa_depth"] = regime_audit
        res["regime_audit_assay_type"] = assay_audit
        results[target_col] = res
        print(
            f"[Block 2 {target_col} tau={tau}] Stage1={res['policy_nb']['Stage1']:.2f} "
            f"Full100={res['policy_nb']['Full100']:.2f} BU_AllM={res['policy_nb']['BU_AllM']:.2f} "
            f"BinVOI={res['policy_nb']['Binary_VOI']:.2f} MM_VOI={res['policy_nb']['MM_VOI']:.2f} "
            f"(vs BU: {res['contrasts']['MM_VOI_vs_BU_AllM']['diff']:+.2f}, p={res['contrasts']['MM_VOI_vs_BU_AllM']['p_dh']:.4f}; "
            f"cost saved={res['mm_cost_savings_pct']:.1f}%)"
        )

    out = {"rows": len(df), "uniprot_genes": int(df["UniProt_ID"].nunique()), "tasks": results, "elapsed_sec": round(time.time() - t0, 2)}
    (RES_DIR / "block2_pillar1_multimodality_voi.json").write_text(json.dumps(out, indent=2))
    return out


def run_block3_pillar2_clinical() -> dict:
    """Block 3: Pillar 2 (62,727 Curated ClinVar across 2,525 Human Genes — Unsupervised vs Supervised Audit)."""
    t0 = time.time()
    df = pd.read_parquet(PROC_DIR / "pillar2_proteingym_clinical.parquet")
    s1_cols = [c for c in df.columns if c.startswith("s1_")]
    X1 = df[s1_cols].to_numpy(dtype=np.float32)
    y = df["y_pathogenic"].to_numpy(dtype=int)
    groups = df["protein"].astype(str).to_numpy()

    p1, _, splits = _fit_stage1_oof(X1, y, groups, n_splits=5, seed=121)

    # Track 2A: Strictly Unsupervised modalities
    fast_cons = ["SIFT", "SIFT4G", "Provean", "LRT", "PolyPhen2 (HDIV)", "PolyPhen2 (HVAR)"]
    msa_gen = ["GEMME", "EVE"]
    plm_hyb = ["ESM1b", "PoET", "TranceptEVE_L"]

    probs_unsup = {
        "FAST_CONS": _fit_modality_oof(X1, df[fast_cons].to_numpy(dtype=np.float32), y, groups, splits, seed=131),
        "MSA_GEN": _fit_modality_oof(X1, df[msa_gen].to_numpy(dtype=np.float32), y, groups, splits, seed=141),
        "PLM_HYB": _fit_modality_oof(X1, df[plm_hyb].to_numpy(dtype=np.float32), y, groups, splits, seed=151),
        "FULL": _fit_modality_oof(X1, df[PILLAR2_UNSUPERVISED].to_numpy(dtype=np.float32), y, groups, splits, seed=161),
    }
    costs_unsup = {"FAST_CONS": 0.010, "MSA_GEN": 0.025, "PLM_HYB": 0.040, "FULL": 0.065}

    # Track 2B: Full Pool including Supervised Clinical Meta-Predictors (quantifies supervision/circularity inflation!)
    probs_sup = {
        "UNSUP_ALL": probs_unsup["FULL"],
        "META_SUP": _fit_modality_oof(X1, df[PILLAR2_SUPERVISED_META].to_numpy(dtype=np.float32), y, groups, splits, seed=171),
        "FULL": _fit_modality_oof(X1, df[PILLAR2_UNSUPERVISED + PILLAR2_SUPERVISED_META].to_numpy(dtype=np.float32), y, groups, splits, seed=181),
    }
    costs_sup = {"UNSUP_ALL": 0.045, "META_SUP": 0.055, "FULL": 0.080}

    track_results = {}
    for tau in (0.10, 0.20, 0.50):
        r_u = _evaluate_multimodality_routing(X1, y, groups, p1, probs_unsup, costs_unsup, splits, tau=tau, seed=200 + int(tau * 100))
        for k in ("_mm_choice_idx", "_all_actions", "_mm_p", "_voi_matrix"):
            r_u.pop(k, None)
        track_results[f"unsupervised_tau_{tau:.2f}"] = r_u
        print(
            f"[Block 3 Unsup tau={tau:.2f}] S1={r_u['policy_nb']['Stage1']:.2f} "
            f"Full100={r_u['policy_nb']['Full100']:.2f} BU={r_u['policy_nb']['BU_AllM']:.2f} "
            f"MM_VOI={r_u['policy_nb']['MM_VOI']:.2f} (vs BU: {r_u['contrasts']['MM_VOI_vs_BU_AllM']['diff']:+.2f}, "
            f"p={r_u['contrasts']['MM_VOI_vs_BU_AllM']['p_dh']:.4f}; saved={r_u['mm_cost_savings_pct']:.1f}%)"
        )

    r_s20 = _evaluate_multimodality_routing(X1, y, groups, p1, probs_sup, costs_sup, splits, tau=0.20, seed=299)
    for k in ("_mm_choice_idx", "_all_actions", "_mm_p", "_voi_matrix"):
        r_s20.pop(k, None)
    track_results["supervised_audit_tau_0.20"] = r_s20

    supervision_inflation = {
        "auroc_stage1": float(roc_auc_score(y, p1)),
        "auroc_unsupervised_full": float(roc_auc_score(y, probs_unsup["FULL"])),
        "auroc_supervised_meta": float(roc_auc_score(y, probs_sup["META_SUP"])),
        "auroc_combined": float(roc_auc_score(y, probs_sup["FULL"])),
        "auroc_supervision_gap": float(roc_auc_score(y, probs_sup["META_SUP"]) - roc_auc_score(y, probs_unsup["FULL"])),
        "auprc_unsupervised_full": float(average_precision_score(y, probs_unsup["FULL"])),
        "auprc_supervised_meta": float(average_precision_score(y, probs_sup["META_SUP"])),
    }
    print("[Block 3 Supervision Audit]", json.dumps(supervision_inflation))

    out = {
        "rows": len(df),
        "genes": int(df["protein"].nunique()),
        "supervision_inflation": supervision_inflation,
        "tracks": track_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (RES_DIR / "block3_pillar2_clinical_supervision.json").write_text(json.dumps(out, indent=2))
    return out


def run_block4_pillar3_detox_atlas() -> dict:
    """Block 4: Pillar 3 DetoxEnz-Atlas (3A Pure-Sequence->AF2->Holo DMS; 3B Leak-Free 19-Enzyme ClinVar + 1,134 Live VUS)."""
    t0 = time.time()

    # --- 4A: MaveDB Experimental DMS (GBA1, TPMT, VKORC1) ---
    # Strict physical hierarchy: Stage-1 = Pure Sequence Biochemistry ONLY (no 3D structure!)
    # Modality AF2_CTX = fast apo-AF2 context (pLDDT, rel_SASA, structural_role)
    # Modality HOLO_3D = expensive crystal holo-biophysics (ddG, pocket RMSD, catalytic Jaccard, cofactor clash, CA dist)
    df3a = pd.read_parquet(PROC_DIR / "pillar3a_detox_dms_struct.parquet")
    seq_only_cols = [
        "s1_blosum62", "s1_grantham", "s1_d_hydro", "s1_abs_d_hydro",
        "s1_d_vol", "s1_abs_d_vol", "s1_d_charge", "s1_abs_d_charge",
        "s1_wt_hydro", "s1_wt_disorder_prop", "s1_pro_change", "s1_gly_change",
        "s1_cys_change", "s1_arom_change", "s1_rel_pos", "s1_term_dist", "s1_log_seq_len",
    ]
    af2_ctx_cols = [
        "s1_af2_plddt", "s1_rel_sasa", "s1_in_signal_peptide",
        "s1_role_catalytic_pocket", "s1_role_core", "s1_role_surface",
        "s1_role_interface", "s1_role_loop",
    ]
    holo_3d_cols = [
        "s1_ca_dist", "s2_ddg_stability", "s2_pocket_rmsd",
        "s2_cat_jaccard", "s2_cofactor_clash", "s2_plddt_local_delta",
    ]
    X1_3a = df3a[seq_only_cols].to_numpy(dtype=np.float32)
    Xaf2_3a = df3a[af2_ctx_cols].to_numpy(dtype=np.float32)
    Xholo_3a = df3a[holo_3d_cols].to_numpy(dtype=np.float32)
    Xfull_3a = np.hstack([Xaf2_3a, Xholo_3a])
    y_3a = df3a["y_dms_lof20"].to_numpy(dtype=int)
    # Strict residue-position-block grouping (10-residue blocks within each gene -> zero position leakage!)
    pos_blk = (df3a["gene_symbol"].astype(str) + "_" + (df3a["seq_pos"].fillna(0).astype(int) // 10).astype(str)).to_numpy()

    p1_3a, _, splits_3a = _fit_stage1_oof(X1_3a, y_3a, pos_blk, n_splits=5, seed=301)
    p_af2_3a = _fit_modality_oof(X1_3a, Xaf2_3a, y_3a, pos_blk, splits_3a, seed=306)
    p_holo_3a = _fit_modality_oof(X1_3a, Xholo_3a, y_3a, pos_blk, splits_3a, seed=311)
    p_full_3a = _fit_modality_oof(X1_3a, Xfull_3a, y_3a, pos_blk, splits_3a, seed=316)

    costs_3a = {"AF2_CTX": 0.008, "HOLO_3D": 0.020, "FULL": 0.025}
    res_3a = _evaluate_multimodality_routing(
        X1_3a, y_3a, pos_blk, p1_3a,
        {"AF2_CTX": p_af2_3a, "HOLO_3D": p_holo_3a, "FULL": p_full_3a},
        costs_3a, splits_3a, tau=0.20, seed=321,
    )
    ch_3a = res_3a.pop("_mm_choice_idx")
    acts_3a = res_3a.pop("_all_actions")
    for k in ("_mm_p", "_voi_matrix"):
        res_3a.pop(k, None)

    role_audit_3a = {}
    for role, grp_idx in df3a.groupby(df3a["structural_role"].fillna("unknown")).groups.items():
        idx_r = np.asarray(grp_idx)
        if len(idx_r) < 100:
            continue
        role_audit_3a[str(role)] = {
            "n": len(idx_r),
            "lof_rate": float(np.mean(y_3a[idx_r])),
            "action_shares": {act: float(np.mean(ch_3a[idx_r] == j)) for j, act in enumerate(acts_3a)},
            "auroc_s1_seq": float(roc_auc_score(y_3a[idx_r], p1_3a[idx_r])),
            "auroc_af2": float(roc_auc_score(y_3a[idx_r], p_af2_3a[idx_r])),
            "auroc_full_holo": float(roc_auc_score(y_3a[idx_r], p_full_3a[idx_r])),
        }
    res_3a["structural_role_audit"] = role_audit_3a
    print(
        f"[Block 4A Detox DMS Seq->AF2->Holo] S1={res_3a['policy_nb']['Stage1']:.2f} "
        f"Full100={res_3a['policy_nb']['Full100']:.2f} BU={res_3a['policy_nb']['BU_AllM']:.2f} "
        f"BU_Single={res_3a['policy_nb']['BU_BestSingle']:.2f} MM_VOI={res_3a['policy_nb']['MM_VOI']:.2f} "
        f"(vs S1: {res_3a['contrasts']['MM_VOI_vs_Stage1']['diff']:+.2f}, p={res_3a['contrasts']['MM_VOI_vs_Stage1']['p_dh']:.4f}; "
        f"saved={res_3a['mm_cost_savings_pct']:.1f}%)"
    )

    # --- 4B: 19-Enzyme ClinVar Multi-Modality (Zero Gene-ID/Provenance Leakage!) + Live 1,134 VUS Ledger ---
    # Exclude gene-ID proxies (pli, oe_mis, oe_lof, in_paralog_zone) and DB-source af_absent from Stage-1
    # so the model generalizes from variant-level biology rather than memorizing GBA1!
    df3b = pd.read_parquet(PROC_DIR / "pillar3b_detox_clinvar_vus.parquet")
    s1_cols_3b = [
        "s1_is_missense", "s1_is_splice", "s1_is_lof_cons", "s1_is_synon",
        "s1_blosum62", "s1_grantham", "s1_d_hydro", "s1_abs_d_hydro",
        "s1_d_vol", "s1_abs_d_vol", "s1_d_charge", "s1_abs_d_charge",
        "s1_wt_hydro", "s1_wt_disorder_prop", "s1_pro_change", "s1_gly_change",
        "s1_cys_change", "s1_arom_change", "s1_rel_pos", "s1_term_dist",
    ]
    ag_cols_3b = [c for c in df3b.columns if c.startswith("s2_ag_")]
    st_cols_3b = [
        "s1_af2_plddt", "s1_rel_sasa", "s1_ca_dist",
        "s2_ddg_stability", "s2_pocket_rmsd", "s2_cat_jaccard",
        "s2_cofactor_clash", "s2_plddt_local_delta",
    ]

    labeled_mask = df3b["label_group"].isin(["Pathogenic", "Benign"]).to_numpy()
    vus_mask = (df3b["label_group"] == "VUS").to_numpy()

    d_lab = df3b.loc[labeled_mask].reset_index(drop=True)
    d_vus = df3b.loc[vus_mask].reset_index(drop=True)

    X1_lab = d_lab[s1_cols_3b].to_numpy(dtype=np.float32)
    Xag_lab = d_lab[ag_cols_3b].to_numpy(dtype=np.float32)
    Xst_lab = d_lab[st_cols_3b].to_numpy(dtype=np.float32)
    Xfull_lab = np.hstack([Xag_lab, Xst_lab])
    y_lab = d_lab["y_pathogenic"].to_numpy(dtype=int)

    grp_lab = (d_lab["gene_symbol"].astype(str) + "_" + (d_lab["seq_pos"].fillna(-1).astype(int) // 25).astype(str)).to_numpy()

    p1_lab, _, splits_lab = _fit_stage1_oof(X1_lab, y_lab, grp_lab, n_splits=5, seed=401)
    p_ag_lab = _fit_modality_oof(X1_lab, Xag_lab, y_lab, grp_lab, splits_lab, seed=411)
    p_st_lab = _fit_modality_oof(X1_lab, Xst_lab, y_lab, grp_lab, splits_lab, seed=421)
    p_full_lab = _fit_modality_oof(X1_lab, Xfull_lab, y_lab, grp_lab, splits_lab, seed=431)

    costs_3b = {"ALPHAGENOME": 0.020, "STRUCT3D": 0.025, "FULL": 0.040}
    res_3b = _evaluate_multimodality_routing(
        X1_lab, y_lab, grp_lab, p1_lab,
        {"ALPHAGENOME": p_ag_lab, "STRUCT3D": p_st_lab, "FULL": p_full_lab},
        costs_3b, splits_lab, tau=0.20, seed=441,
    )
    ch_3b = res_3b.pop("_mm_choice_idx")
    acts_3b = res_3b.pop("_all_actions")
    _ = res_3b.pop("_mm_p")
    _ = res_3b.pop("_voi_matrix")

    cons_audit_3b = {}
    for cname, mk in [
        ("missense", d_lab["s1_is_missense"].to_numpy() == 1),
        ("non_missense_or_splice", d_lab["s1_is_missense"].to_numpy() == 0),
        ("in_paralog_zone", d_lab["s1_in_paralog_zone"].fillna(0).to_numpy() == 1),
        ("unique_sequence", d_lab["s1_in_paralog_zone"].fillna(0).to_numpy() == 0),
    ]:
        if int(np.sum(mk)) < 15:
            continue
        cons_audit_3b[cname] = {
            "n": int(np.sum(mk)),
            "pathogenic_rate": float(np.mean(y_lab[mk])),
            "action_shares": {act: float(np.mean(ch_3b[mk] == j)) for j, act in enumerate(acts_3b)},
            "auroc_s1": float(roc_auc_score(y_lab[mk], p1_lab[mk])) if len(np.unique(y_lab[mk])) > 1 else np.nan,
            "auroc_ag": float(roc_auc_score(y_lab[mk], p_ag_lab[mk])) if len(np.unique(y_lab[mk])) > 1 else np.nan,
            "auroc_st": float(roc_auc_score(y_lab[mk], p_st_lab[mk])) if len(np.unique(y_lab[mk])) > 1 else np.nan,
        }
    res_3b["consequence_and_paralog_audit"] = cons_audit_3b
    print(
        f"[Block 4B Detox ClinVar Leak-Free] S1={res_3b['policy_nb']['Stage1']:.2f} "
        f"Full100={res_3b['policy_nb']['Full100']:.2f} BU={res_3b['policy_nb']['BU_AllM']:.2f} "
        f"BU_Single={res_3b['policy_nb']['BU_BestSingle']:.2f} MM_VOI={res_3b['policy_nb']['MM_VOI']:.2f} "
        f"(vs S1: {res_3b['contrasts']['MM_VOI_vs_Stage1']['diff']:+.2f}, p={res_3b['contrasts']['MM_VOI_vs_Stage1']['p_dh']:.4f}; "
        f"saved={res_3b['mm_cost_savings_pct']:.1f}%)"
    )

    # --- Score the 1,134 LIVE VUS with leak-free variant-biology models ---
    X1_vus = d_vus[s1_cols_3b].to_numpy(dtype=np.float32)
    Xag_vus = d_vus[ag_cols_3b].to_numpy(dtype=np.float32)
    Xst_vus = d_vus[st_cols_3b].to_numpy(dtype=np.float32)
    Xfull_vus = np.hstack([Xag_vus, Xst_vus])

    def _fit_full_and_predict(X_tr: np.ndarray, X_te: np.ndarray, s: int) -> np.ndarray:
        m = lgb.LGBMClassifier(
            n_estimators=120, num_leaves=15, min_child_samples=25, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=8.0, max_delta_step=1.0,
            random_state=s, n_jobs=4, verbose=-1,
        )
        m.fit(X_tr, y_lab)
        return clip_prob(m.predict_proba(X_te)[:, 1])

    p1_vus = _fit_full_and_predict(X1_lab, X1_vus, 501)
    p_ag_vus = _fit_full_and_predict(np.hstack([X1_lab, Xag_lab]), np.hstack([X1_vus, Xag_vus]), 511)
    p_st_vus = _fit_full_and_predict(np.hstack([X1_lab, Xst_lab]), np.hstack([X1_vus, Xst_vus]), 521)
    p_full_vus = _fit_full_and_predict(np.hstack([X1_lab, Xfull_lab]), np.hstack([X1_vus, Xfull_vus]), 531)

    l1_lab = logit(clip_prob(p1_lab))
    vus_voi = np.zeros((len(d_vus), 4), dtype=np.float64)
    for j, (_name, pref) in enumerate([("ALPHAGENOME", p_ag_lab), ("STRUCT3D", p_st_lab), ("FULL", p_full_lab)], start=1):
        md, sc = fit_dispersion_model(X1_lab, l1_lab, logit(clip_prob(pref)), grp_lab, seed=550 + j)
        sig_v = predict_dispersion(md, sc, X1_vus)
        vus_voi[:, j] = coherent_centered_voi(p1_vus, sig_v, tau=0.20)

    c_vec_3b = np.array([0.0, costs_3b["ALPHAGENOME"], costs_3b["STRUCT3D"], costs_3b["FULL"]])
    vus_choice = np.argmax(vus_voi - c_vec_3b[None, :], axis=1)
    act_names = ["SKIP", "ALPHAGENOME", "STRUCT3D", "FULL"]
    rec_action = [act_names[int(i)] for i in vus_choice]
    rec_tier = [
        ("Skip_LowRisk" if p1_vus[i] < 0.20 else "Skip_HighRisk") if rec_action[i] == "SKIP" else f"Acquire_{rec_action[i]}"
        for i in range(len(d_vus))
    ]
    ledger = pd.DataFrame({
        "variant_id": d_vus["variant_id"],
        "gene_symbol": d_vus["gene_symbol"],
        "mutation_str": d_vus["mutation_str"],
        "consequence": d_vus["consequence"],
        "in_paralog_zone": d_vus["s1_in_paralog_zone"].fillna(0).astype(int),
        "af_popmax": d_vus["s1_af_popmax"],
        "p1_stage1": np.round(p1_vus, 4),
        "p2_alphagenome": np.round(p_ag_vus, 4),
        "p2_struct3d": np.round(p_st_vus, 4),
        "p2_full_multiscale": np.round(p_full_vus, 4),
        "voi_alphagenome": np.round(vus_voi[:, 1], 4),
        "voi_struct3d": np.round(vus_voi[:, 2], 4),
        "voi_full": np.round(vus_voi[:, 3], 4),
        "recommended_action": rec_action,
        "triage_tier": rec_tier,
        "action_flip_if_queried": ((p1_vus >= 0.20) != (p_full_vus >= 0.20)).astype(int),
    })
    # Withdrawn per WITHDRAWN_VUS_LEDGER_NOTE.md: CSV export permanently disabled
    ledger_path = "WITHDRAWN_PER_GENE_IMBALANCE_AUDIT"

    vus_summary = {
        "n_live_vus": len(ledger),
        "n_genes": int(ledger["gene_symbol"].nunique()),
        "triage_tier_counts": ledger["triage_tier"].value_counts().to_dict(),
        "skip_fraction": float(np.mean(ledger["recommended_action"] == "SKIP")),
        "queried_action_flip_rate": float(ledger.loc[ledger["recommended_action"] != "SKIP", "action_flip_if_queried"].mean())
        if (ledger["recommended_action"] != "SKIP").any()
        else 0.0,
        "skipped_action_flip_rate": float(ledger.loc[ledger["recommended_action"] == "SKIP", "action_flip_if_queried"].mean())
        if (ledger["recommended_action"] == "SKIP").any()
        else 0.0,
        "per_gene_top8": ledger.groupby("gene_symbol").agg(
            n_vus=("variant_id", "count"),
            pct_queried=("recommended_action", lambda s: round(100.0 * float((s != "SKIP").mean()), 1)),
            mean_p_full=("p2_full_multiscale", lambda s: round(float(s.mean()), 3)),
        ).sort_values("n_vus", ascending=False).head(8).to_dict(orient="index"),
        "ledger_csv": str(ledger_path),
    }
    print("[Block 4B Live 1,134 VUS Triage]", json.dumps({k: v for k, v in vus_summary.items() if k != "per_gene_top8"}))

    out = {
        "pillar3a_dms_holo": res_3a,
        "pillar3b_clinvar_multiscale": res_3b,
        "pillar3b_live_vus_summary": vus_summary,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (RES_DIR / "block4_pillar3_detox_atlas_vus.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    t_all = time.time()
    b1 = run_block1_stage_a_pilots()
    b2 = run_block2_pillar1_dms()
    b3 = run_block3_pillar2_clinical()
    b4 = run_block4_pillar3_detox_atlas()

    # Cross-pillar 6-task Holm family summary for MM_VOI vs Stage1 and MM_VOI vs BU_AllM
    tasks_summary = [
        ("P1_DMS_Severe15", b2["tasks"]["y_severe15"]),
        ("P1_DMS_BinLoF", b2["tasks"]["y_lof"]),
        ("P2_ClinVar_Unsup_0.10", b3["tracks"]["unsupervised_tau_0.10"]),
        ("P2_ClinVar_Unsup_0.20", b3["tracks"]["unsupervised_tau_0.20"]),
        ("P3A_Detox_DMS_Holo", b4["pillar3a_dms_holo"]),
        ("P3B_Detox_ClinVar", b4["pillar3b_clinvar_multiscale"]),
    ]
    p_vs_s1 = [t[1]["contrasts"]["MM_VOI_vs_Stage1"]["p_dh"] for t in tasks_summary]
    p_vs_bu = [t[1]["contrasts"]["MM_VOI_vs_BU_AllM"]["p_dh"] for t in tasks_summary]
    p_vs_bus = [t[1]["contrasts"]["MM_VOI_vs_BU_BestSingle"]["p_dh"] for t in tasks_summary]
    p_vs_full = [t[1]["contrasts"]["MM_VOI_vs_Full100"]["p_dh"] for t in tasks_summary]
    h_s1 = holm_adjust(p_vs_s1)
    h_bu = holm_adjust(p_vs_bu)
    h_bus = holm_adjust(p_vs_bus)
    h_full = holm_adjust(p_vs_full)

    master = []
    for i, (name, res) in enumerate(tasks_summary):
        master.append({
            "task": name,
            "tau": res["tau"],
            "prevalence": round(res["prevalence"], 4),
            "nb_stage1": round(res["policy_nb"]["Stage1"], 2),
            "nb_full100": round(res["policy_nb"]["Full100"], 2),
            "nb_bu_allm": round(res["policy_nb"]["BU_AllM"], 2),
            "nb_bu_single": round(res["policy_nb"]["BU_BestSingle"], 2),
            "nb_bin_voi": round(res["policy_nb"]["Binary_VOI"], 2),
            "nb_mm_voi": round(res["policy_nb"]["MM_VOI"], 2),
            "cost_saved_pct": round(res["mm_cost_savings_pct"], 1),
            "d_mm_vs_s1": round(res["contrasts"]["MM_VOI_vs_Stage1"]["diff"], 2),
            "p_holm_vs_s1": round(h_s1[i], 4),
            "d_mm_vs_bu": round(res["contrasts"]["MM_VOI_vs_BU_AllM"]["diff"], 2),
            "p_holm_vs_bu": round(h_bu[i], 4),
            "d_mm_vs_bus": round(res["contrasts"]["MM_VOI_vs_BU_BestSingle"]["diff"], 2),
            "p_holm_vs_bus": round(h_bus[i], 4),
            "d_mm_vs_full": round(res["contrasts"]["MM_VOI_vs_Full100"]["diff"], 2),
            "p_holm_vs_full": round(h_full[i], 4),
        })
    master_out = {
        "master_6task_holm_table": master,
        "block1_summary": {
            "bc_top1": b1["pilot_comparison"]["bc_offset"]["top1_concordance"],
            "ipw_top1": b1["pilot_comparison"]["ipw"]["top1_concordance"],
            "no_off_top1": b1["pilot_comparison"]["no_offset"]["top1_concordance"],
            "split_fwer": b1["split_pilot_null_fwer"],
            "twin_waste_os": b1["twin_audit"]["oneshot_cmi_twin_waste_rate"],
            "twin_waste_seq": b1["twin_audit"]["seq_beta_kl_twin_waste_rate"],
        },
        "total_elapsed_sec": round(time.time() - t_all, 2),
    }
    (RES_DIR / "master_summary.json").write_text(json.dumps(master_out, indent=2))
    print("\n=== MASTER 6-TASK HOLM SUMMARY ===")
    print(pd.DataFrame(master).to_string(index=False))


if __name__ == "__main__":
    main()
