"""VUS-Collision v1.1.0 hardening calculations:
1. Full 0.0x-3.0x modeled fee sweep including strictly nested, multiplier-re-tuned
   BU_BestSingle(m) and Only_Best_100(m) across all 5 primary tasks, plus exact
   break-even multipliers m_BE vs Full100, Only_Best_100, and BU_BestSingle.
2. Strictly leak-free 30-pilot Stage-A Sequential Beta-KL vs One-Shot Global-CMI
   twin-waste audit (eliminating the in-sample cur_l_fit residual update in steps 2-3
   by refitting both baseline cur_X and candidate [cur_X, c] cleanly from fixed OOF
   l1 + bc_fit on idx_fit and evaluating on disjoint idx_eval).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold

ROOT = Path("/Volumes/WS4TB/vus_collision")
PROC_DIR = ROOT / "data" / "processed"
RES_V3 = ROOT / "results_v3"
sys.path.insert(0, str(ROOT / "scripts"))

from run_vus_collision_suite import _fit_stage1_oof
from run_vus_collision_v2_nested import (
    _impute_train_medians,
    _inner_oof_and_fit,
    bayes_prior_shift,
)

from vus_collision.core_sfa import (
    beta_proper_score,
    clip_prob,
    cluster_ratio_bootstrap_diff,
    coherent_centered_voi,
    fit_dispersion_model,
    fit_offset_gbdt,
    holm_adjust,
    one_sided_normal_pvalue,
    predict_dispersion,
    sample_two_phase_pilot,
    two_phase_mean_se,
    unit_nb_contributions,
)
from vus_collision.ingest import (
    PILLAR1_ALL_S2,
    PILLAR1_CHANNELS,
    PILLAR2_UNSUPERVISED,
)

MULTS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def _compute_break_even(rows: list[dict], comp_key: str) -> float | None:
    """Linear-interpolated break-even fee multiplier where MM_VOI crosses comp_key from below."""
    for i in range(len(rows) - 1):
        d0 = rows[i]["nb_mm_voi"] - rows[i][comp_key]
        d1 = rows[i + 1]["nb_mm_voi"] - rows[i + 1][comp_key]
        if i == 0 and d0 >= 0.0:
            return 0.0
        if d0 < 0.0 and d1 >= 0.0:
            frac = (-d0) / (d1 - d0) if (d1 - d0) != 0 else 0.0
            return float(rows[i]["mult"] + frac * (rows[i + 1]["mult"] - rows[i]["mult"]))
    return None


def _run_nested_fee_sweep_with_bu(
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
    """Reproduce exact v1.0.0 outer/inner folds and evaluate BU_BestSingle(m) at every m."""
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

    # Store per-multiplier BU_BestSingle routed probs & costs (strictly nested per multiplier!)
    bu_sgl_p_by_m = {m: np.zeros(n, dtype=np.float64) for m in MULTS}
    bu_sgl_c_by_m = {m: np.zeros(n, dtype=np.float64) for m in MULTS}

    def _w_nb(y_v: np.ndarray, p_v: np.ndarray, c_v: np.ndarray, w_v: np.ndarray) -> float:
        act_v = (p_v >= tau).astype(np.float64)
        odds = tau / (1.0 - tau)
        u = act_v * y_v - odds * act_v * (1.0 - y_v) - c_v
        return float(1000.0 * np.sum(w_v * u) / np.sum(w_v))

    for fold_idx, (tr, te) in enumerate(splits):
        pi_tr = float(np.mean(y[tr]))
        use_shift = target_prior is not None and abs(target_prior - pi_tr) > 1e-3

        p1_tr_in, p1_te = _inner_oof_and_fit(
            X1[tr], y[tr], groups[tr], X1[te], seed=seed + fold_idx * 101, min_child=min_child
        )
        if use_shift:
            p1_tr_in = bayes_prior_shift(p1_tr_in, pi_tr, float(target_prior))
            p1_te = bayes_prior_shift(p1_te, pi_tr, float(target_prior))
        p1_oof[te] = p1_te

        if use_shift:
            pt = float(target_prior)
            w_tr = np.where(y[tr] == 1, pt / pi_tr, (1.0 - pt) / (1.0 - pi_tr))
        else:
            w_tr = np.ones(len(tr), dtype=np.float64)

        x1_tr_imp, x1_te_imp = _impute_train_medians(X1[tr], X1[te])
        l1_tr = logit(clip_prob(p1_tr_in))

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

            l2_tr = logit(clip_prob(p_tr_a))
            m_disp, sc = fit_dispersion_model(x1_tr_imp, l1_tr, l2_tr, groups[tr], seed=seed + fold_idx * 31 + j)
            sig_te = predict_dispersion(m_disp, sc, x1_te_imp)
            voi_oof[te, j] = coherent_centered_voi(p1_te, sig_te, tau=tau)

        # Strictly nested BU_BestSingle re-tuned at EVERY fee multiplier!
        dist_tr = np.abs(p1_tr_in - tau)
        dist_te = np.abs(p1_te - tau)
        radii = np.linspace(0.0, 0.50, 26)
        for mult in MULTS:
            best_combo_nb = -1e9
            best_m = mod_names[0]
            best_mr = 0.0
            for m_mod in mod_names:
                cm = float(mod_costs[m_mod]) * mult
                for r in radii:
                    qm = dist_tr <= r
                    nb_m = _w_nb(
                        y[tr],
                        np.where(qm, mod_tr_in[m_mod], p1_tr_in),
                        np.where(qm, cm, 0.0),
                        w_tr,
                    )
                    if nb_m > best_combo_nb:
                        best_combo_nb = nb_m
                        best_m = m_mod
                        best_mr = float(r)
            q_te = dist_te <= best_mr
            bu_sgl_p_by_m[mult][te] = np.where(q_te, mod_oof[best_m][te], p1_te)
            bu_sgl_c_by_m[mult][te] = np.where(q_te, float(mod_costs[best_m]) * mult, 0.0)

    pi_all = float(np.mean(y))
    if target_prior is not None and abs(target_prior - pi_all) > 1e-3:
        pt = float(target_prior)
        w_eval = np.where(y == 1, pt / pi_all, (1.0 - pt) / (1.0 - pi_all))
    else:
        w_eval = np.ones(n, dtype=np.float64)
    w_norm = float(np.mean(w_eval))

    def _u(p_v: np.ndarray, c_v: np.ndarray) -> np.ndarray:
        return (w_eval * unit_nb_contributions(y, p_v, tau, c_v)) / w_norm

    p_full = mod_oof["FULL"]
    u_s1 = _u(p1_oof, np.zeros(n))

    # Fixed reference best single modality at 1.0x (matching Table 4)
    nb_1x_mods = {
        m_mod: float(np.mean(_u(mod_oof[m_mod], np.full(n, float(mod_costs[m_mod])))))
        for m_mod in mod_names
    }
    best_1x_mod = max(mod_names, key=lambda m_mod: nb_1x_mods[m_mod])

    sweep_rows = []
    for mult in MULTS:
        cm_v = cost_vec * mult
        ch_m = np.argmax(voi_oof - cm_v[None, :], axis=1)
        pm = np.empty(n, dtype=np.float64)
        ccm = np.empty(n, dtype=np.float64)
        for j, act in enumerate(all_actions):
            mk = ch_m == j
            if np.any(mk):
                pm[mk] = p1_oof[mk] if act == "SKIP" else mod_oof[act][mk]
                ccm[mk] = cm_v[j]
        u_mm = _u(pm, ccm)
        u_bu_sgl = _u(bu_sgl_p_by_m[mult], bu_sgl_c_by_m[mult])
        u_full = _u(p_full, np.full(n, full_cost * mult))
        u_only_best_1x = _u(mod_oof[best_1x_mod], np.full(n, float(mod_costs[best_1x_mod]) * mult))
        # Also track best single modality at this multiplier (dynamic cost-optimal single 100%)
        nb_dyn_mods = {
            m_mod: float(np.mean(_u(mod_oof[m_mod], np.full(n, float(mod_costs[m_mod]) * mult))))
            for m_mod in mod_names
        }
        best_dyn_mod = max(mod_names, key=lambda m_mod: nb_dyn_mods[m_mod])

        c_vs_bu = cluster_ratio_bootstrap_diff(u_mm, u_bu_sgl, groups, n_boot=5000, seed=seed + int(mult * 100))
        sweep_rows.append({
            "mult": mult,
            "nb_mm_voi": float(np.mean(u_mm)),
            "nb_bu_best_single": float(np.mean(u_bu_sgl)),
            "nb_only_best_1x": float(np.mean(u_only_best_1x)),
            "nb_only_best_dyn": float(nb_dyn_mods[best_dyn_mod]),
            "best_dyn_mod": best_dyn_mod,
            "nb_full100": float(np.mean(u_full)),
            "nb_stage1": float(np.mean(u_s1)),
            "mm_avg_cost_frac": float(np.mean(ccm) / max(full_cost * mult, 1e-9)) if mult > 0 else 1.0,
            "bu_sgl_avg_cost_frac": float(np.mean(bu_sgl_c_by_m[mult]) / max(full_cost * mult, 1e-9)) if mult > 0 else 1.0,
            "diff_mm_vs_bu_sgl": round(c_vs_bu["diff"], 3),
            "p_mm_vs_bu_sgl": round(c_vs_bu["p_dh"], 4),
        })

    return {
        "best_1x_mod": best_1x_mod,
        "m_be_vs_full100": _compute_break_even(sweep_rows, "nb_full100"),
        "m_be_vs_only_best_1x": _compute_break_even(sweep_rows, "nb_only_best_1x"),
        "m_be_vs_only_best_dyn": _compute_break_even(sweep_rows, "nb_only_best_dyn"),
        "m_be_vs_bu_best_single": _compute_break_even(sweep_rows, "nb_bu_best_single"),
        "fee_sweep": sweep_rows,
    }


def run_leakfree_30pilot_twin_audit() -> dict:
    """Strictly leak-free 30-pilot Stage-A twin audit (zero in-sample cur_l_fit stacking)."""
    df = pd.read_parquet(PROC_DIR / "pillar1_proteingym_human_dms.parquet")
    s1_cols = [c for c in df.columns if c.startswith("s1_")]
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
    tau, kappa = 0.15, 20.0

    p1, _, _ = _fit_stage1_oof(X1, y, groups, n_splits=5, seed=11)
    l1 = logit(clip_prob(p1))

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
    real_cands = list(cand_map.keys())
    X2_dict = {c: sub[[c]].to_numpy(dtype=np.float32) for c in real_cands}

    n_pilots = 30
    oneshot_fams, seq_fams = [], []
    oneshot_waste, seq_waste = [], []
    oneshot_lists, seq_lists = [], []

    for rep in range(n_pilots):
        prng = np.random.default_rng(9100 + rep)
        p_idx, _, bc_off, full_strata = sample_two_phase_pilot(
            y, p1, tau=tau, kappa=kappa, rho=0.15, rng=prng, n_bins=8, min_per_stratum=8
        )
        fit_mask = np.zeros(len(p_idx), dtype=bool)
        p_strata = full_strata[p_idx]
        for h in np.unique(p_strata):
            h_pos = np.where(p_strata == h)[0]
            fit_mask[prng.choice(h_pos, size=max(len(h_pos) // 2, 1), replace=False)] = True
        idx_fit, idx_eval = p_idx[fit_mask], p_idx[~fit_mask]
        bc_fit = bc_off[fit_mask]

        # Matched pilot-fit baseline on X1 alone from fixed OOF l1 + bc_fit
        b0 = fit_offset_gbdt(X1[idx_fit], y[idx_fit], l1[idx_fit] + bc_fit, seed=rep, n_estimators=50, num_leaves=15, n_jobs=6)
        p0_ev = clip_prob(expit(l1[idx_eval] + b0.predict(X1[idx_eval], raw_score=True)))
        ll0_ev = y[idx_eval] * np.log(p0_ev) + (1 - y[idx_eval]) * np.log(1 - p0_ev)

        # One-shot Global-CMI (log-loss gain from matched Stage-1) -> top 3
        cmi_scores = {}
        for c in real_cands:
            Xc = np.hstack([X1, X2_dict[c]])
            b = fit_offset_gbdt(Xc[idx_fit], y[idx_fit], l1[idx_fit] + bc_fit, seed=rep, n_estimators=50, num_leaves=15, n_jobs=6)
            p_ev = clip_prob(expit(l1[idx_eval] + b.predict(Xc[idx_eval], raw_score=True)))
            ll_new = y[idx_eval] * np.log(p_ev) + (1 - y[idx_eval]) * np.log(1 - p_ev)
            g_hat, _ = two_phase_mean_se(ll_new - ll0_ev, full_strata[idx_eval], full_strata, groups[idx_eval])
            cmi_scores[c] = g_hat
        os_sel = sorted(real_cands, key=lambda c: cmi_scores[c], reverse=True)[:3]
        oneshot_lists.append(os_sel)
        os_f = [cand_map[c] for c in os_sel]
        oneshot_fams.append(len(set(os_f)))
        oneshot_waste.append((3 - len(set(os_f))) / 3.0)

        # Leak-free Sequential Conditional Beta-KL: refit BOTH cur_X and [cur_X, c] directly from fixed OOF l1 + bc_fit!
        selected: list[str] = []
        cur_X = X1.copy()
        cur_s_ev = beta_proper_score(y[idx_eval], p0_ev, tau, kappa)
        for step in range(3):
            rem = [c for c in real_cands if c not in selected]
            best_c, best_g = None, -1e9
            pvals_step = []
            for c in rem:
                Xc = np.hstack([cur_X, X2_dict[c]])
                b = fit_offset_gbdt(Xc[idx_fit], y[idx_fit], l1[idx_fit] + bc_fit, seed=rep * 10 + step, n_estimators=50, num_leaves=15, n_jobs=6)
                p_ev = clip_prob(expit(l1[idx_eval] + b.predict(Xc[idx_eval], raw_score=True)))
                psi_ev = beta_proper_score(y[idx_eval], p_ev, tau, kappa) - cur_s_ev
                g_hat, se = two_phase_mean_se(psi_ev, full_strata[idx_eval], full_strata, groups[idx_eval])
                pvals_step.append(one_sided_normal_pvalue(g_hat, se))
                if g_hat > best_g:
                    best_g = g_hat
                    best_c = c
            adj_p = holm_adjust(pvals_step)
            best_idx = rem.index(best_c)
            if adj_p[best_idx] < 0.05 and best_g > 0:
                selected.append(best_c)
                cur_X = np.hstack([cur_X, X2_dict[best_c]])
                # Refit matched baseline cleanly on idx_fit from fixed OOF l1 + bc_fit (zero in-sample stacking!)
                b_base = fit_offset_gbdt(cur_X[idx_fit], y[idx_fit], l1[idx_fit] + bc_fit, seed=rep * 10 + step + 1, n_estimators=50, num_leaves=15, n_jobs=6)
                p_base_ev = clip_prob(expit(l1[idx_eval] + b_base.predict(cur_X[idx_eval], raw_score=True)))
                cur_s_ev = beta_proper_score(y[idx_eval], p_base_ev, tau, kappa)
            else:
                break
        seq_lists.append(selected)
        sf = [cand_map[c] for c in selected]
        seq_fams.append(len(set(sf)))
        seq_waste.append((len(sf) - len(set(sf))) / max(len(sf), 1))

    tot_os_slots = sum(len(s) for s in oneshot_lists)
    tot_os_twins = sum(len(s) - len({cand_map[c] for c in s}) for s in oneshot_lists)
    tot_seq_slots = sum(len(s) for s in seq_lists)
    tot_seq_twins = sum(len(s) - len({cand_map[c] for c in s}) for s in seq_lists)

    return {
        "n_pilots": n_pilots,
        "oneshot_cmi_mean_unique_modalities": float(np.mean(oneshot_fams)),
        "oneshot_cmi_twin_waste_rate": float(tot_os_twins / max(tot_os_slots, 1)),
        "oneshot_cmi_twins_and_slots": [int(tot_os_twins), int(tot_os_slots)],
        "seq_beta_kl_mean_unique_modalities": float(np.mean(seq_fams)),
        "seq_beta_kl_mean_selected_slots": float(tot_seq_slots / n_pilots),
        "seq_beta_kl_twin_waste_rate": float(tot_seq_twins / max(tot_seq_slots, 1)),
        "seq_beta_kl_twins_and_slots": [int(tot_seq_twins), int(tot_seq_slots)],
        "oneshot_examples": oneshot_lists[:4],
        "seq_examples": seq_lists[:4],
    }


def main() -> None:
    t0 = time.time()
    out: dict = {"fee_sweeps_with_bu": {}, "twin_audit_30pilots_leakfree": {}}

    # 1. Pillar 1 (2 primary tasks)
    df1 = pd.read_parquet(PROC_DIR / "pillar1_proteingym_human_dms.parquet")
    s1_all = [c for c in df1.columns if c.startswith("s1_")]
    s1_zmsa = [c for c in s1_all if ("msa" not in c.lower() and "site_indep" not in c.lower())]
    g1 = df1["UniProt_ID"].astype(str).to_numpy()
    mod_p1 = {
        "MSA": df1[PILLAR1_CHANNELS["MSA"]].to_numpy(dtype=np.float32),
        "PLM": df1[PILLAR1_CHANNELS["PLM"]].to_numpy(dtype=np.float32),
        "STRUCT3D": df1[PILLAR1_CHANNELS["STRUCT3D"]].to_numpy(dtype=np.float32),
        "FULL": df1[PILLAR1_ALL_S2].to_numpy(dtype=np.float32),
    }
    costs_p1 = {"MSA": 0.004, "PLM": 0.007, "STRUCT3D": 0.012, "FULL": 0.020}
    y1 = df1["y_severe15"].to_numpy(dtype=int)

    for key, X_use in [
        ("P1_DMS_Sev15_CPU", df1[s1_all].to_numpy(dtype=np.float32)),
        ("P1_DMS_Sev15_ZeroMSA", df1[s1_zmsa].to_numpy(dtype=np.float32)),
    ]:
        res = _run_nested_fee_sweep_with_bu(X_use, mod_p1, costs_p1, y1, g1, tau=0.15, n_splits=5, seed=201)
        out["fee_sweeps_with_bu"][key] = res
        print(f"[{key}] m_BE_Full={res['m_be_vs_full100']} m_BE_Only1x={res['m_be_vs_only_best_1x']} m_BE_OnlyDyn={res['m_be_vs_only_best_dyn']} m_BE_BU={res['m_be_vs_bu_best_single']}", flush=True)

    # 2. Pillar 2 (2 primary ACMG10 tasks)
    df2 = pd.read_parquet(PROC_DIR / "pillar2_proteingym_clinical.parquet")
    s1_p2 = [c for c in df2.columns if c.startswith("s1_")]
    X1_p2 = df2[s1_p2].to_numpy(dtype=np.float32)
    y2 = df2["y_pathogenic"].to_numpy(dtype=int)
    g2 = df2["protein"].astype(str).to_numpy()
    mod_p2_zn = {
        "MSA_GEN": df2[["GEMME", "EVE"]].to_numpy(dtype=np.float32),
        "PLM_HYB": df2[["ESM1b", "PoET", "TranceptEVE_L"]].to_numpy(dtype=np.float32),
        "FULL": df2[["GEMME", "EVE", "ESM1b", "PoET", "TranceptEVE_L"]].to_numpy(dtype=np.float32),
    }
    costs_p2_zn = {"MSA_GEN": 0.015, "PLM_HYB": 0.030, "FULL": 0.040}
    fast_cons = ["SIFT", "SIFT4G", "Provean", "LRT", "PolyPhen2 (HDIV)", "PolyPhen2 (HVAR)"]
    mod_p2_u = {
        "FAST_CONS": df2[fast_cons].to_numpy(dtype=np.float32),
        "MSA_GEN": df2[["GEMME", "EVE"]].to_numpy(dtype=np.float32),
        "PLM_HYB": df2[["ESM1b", "PoET", "TranceptEVE_L"]].to_numpy(dtype=np.float32),
        "FULL": df2[PILLAR2_UNSUPERVISED].to_numpy(dtype=np.float32),
    }
    costs_p2_u = {"FAST_CONS": 0.010, "MSA_GEN": 0.025, "PLM_HYB": 0.040, "FULL": 0.065}

    for key, m_d, c_d in [
        ("P2_ClinVar_0NaN_ACMG10", mod_p2_zn, costs_p2_zn),
        ("P2_ClinVar_Unsup_ACMG10", mod_p2_u, costs_p2_u),
    ]:
        res = _run_nested_fee_sweep_with_bu(X1_p2, m_d, c_d, y2, g2, tau=0.10, n_splits=5, seed=301, target_prior=0.10)
        out["fee_sweeps_with_bu"][key] = res
        print(f"[{key}] m_BE_Full={res['m_be_vs_full100']} m_BE_Only1x={res['m_be_vs_only_best_1x']} m_BE_OnlyDyn={res['m_be_vs_only_best_dyn']} m_BE_BU={res['m_be_vs_bu_best_single']}", flush=True)

    # 3. Pillar 3 (Detox Enzyme DMS spatial-block CV)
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
    g3a_blk = (df3a["gene_symbol"].astype(str) + "_" + (df3a["seq_pos"].fillna(0).astype(int) // 10).astype(str)).to_numpy()
    costs_3a = {"AF2_CTX": 0.008, "HOLO_3D": 0.020, "FULL": 0.025}
    res3 = _run_nested_fee_sweep_with_bu(X1_3a, mod_3a, costs_3a, y3a, g3a_blk, tau=0.20, n_splits=5, seed=401)
    out["fee_sweeps_with_bu"]["P3_Detox_DMS_SeqAF2Holo"] = res3
    print(f"[P3_Detox_DMS_SeqAF2Holo] m_BE_Full={res3['m_be_vs_full100']} m_BE_Only1x={res3['m_be_vs_only_best_1x']} m_BE_OnlyDyn={res3['m_be_vs_only_best_dyn']} m_BE_BU={res3['m_be_vs_bu_best_single']}", flush=True)

    # 4. Leak-free 30-pilot Stage-A twin audit
    twin_res = run_leakfree_30pilot_twin_audit()
    out["twin_audit_30pilots_leakfree"] = twin_res
    print("[Twin Audit 30p Leak-Free]", json.dumps(twin_res, indent=2), flush=True)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    (RES_V3 / "v110_fee_bu_and_twin_audit.json").write_text(json.dumps(out, indent=2))
    print(f"DONE v1.1.0 upgrade suite in {out['elapsed_sec']}s!")


if __name__ == "__main__":
    main()
