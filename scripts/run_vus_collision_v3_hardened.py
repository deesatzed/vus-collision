"""Hardened v0.3.0 VUS-Collision empirical suite addressing editorial findings F1-F10.

Key v0.3.0 upgrades:
- F1: Removes confounded N=267 Detox ClinVar triage & 1,002-VUS ledger from primary modeling;
  emits an explicit cautionary gene-imbalance audit JSON (GBA1=181P/3B, gene-only AUROC=0.9314,
  strict gene-grouped CV collapse, AlphaGenome AVI_COMPOSITE AlphaMissense provenance) and adds
  Leave-One-Gene-Out (LOGO) 3-fold gene CV for Pillar 3 (Detox MaveDB DMS, exact 20.0%/gene).
- F2: Computes exact break-even fee multipliers m_BE vs Full100 AND vs Only_best_100, explicit
  0.0x zero-fee differentials, and per-gene query rates (testing per-protein amortization).
- F3: Adds ACMG Likely Pathogenic threshold tau*=0.90 evaluation on Pillar 2 ClinVar (pi_0=0.10).
- F4: Adds single-modality Binary_VOI_BestSingle (SKIP vs best single modality only) on every task,
  decoupling asymmetric VOI-shaped selection on one modality from multi-modality mixing.
- F5: Computes corrected stratum-wise Net Benefit (low vs high MSA_Neff_L) across MM_VOI,
  BU_BestSingle, Only_MSA_100, Only_PLM_100, Only_STRUCT3D_100, and Full100 on Pillar 1.
- F6: Produces complete Missed-Escalation & True-Pathogenic-Fraction ledger across all 5 primary tasks.
- F10: Exact 5-task Holm family (408,666 analyzed variants, 0 unanalyzed rows counted in headline).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path("/Volumes/WS4TB/vus_collision")
PROC_DIR = ROOT / "data" / "processed"
RES_V3 = ROOT / "results_v3"
RES_V3.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts"))

from run_vus_collision_v2_nested import (
    _inner_oof_and_fit,
    evaluate_nested_multimodality,
)

from vus_collision.core_sfa import (
    cluster_ratio_bootstrap_diff,
    holm_adjust,
    unit_nb_contributions,
)
from vus_collision.ingest import (
    PILLAR1_ALL_S2,
    PILLAR1_CHANNELS,
    PILLAR2_UNSUPERVISED,
)


def _compute_break_even(fee_sweep: list[dict], comp_key: str) -> float | None:
    """Linear-interpolated break-even fee multiplier where MM_VOI crosses comparator."""
    for i in range(len(fee_sweep) - 1):
        d0 = fee_sweep[i]["nb_mm_voi"] - fee_sweep[i][comp_key]
        d1 = fee_sweep[i + 1]["nb_mm_voi"] - fee_sweep[i + 1][comp_key]
        if d0 >= 0 and i == 0:
            return 0.0
        if d0 <= 0 and d1 >= 0:
            frac = (-d0) / (d1 - d0) if (d1 - d0) != 0 else 0.0
            return float(fee_sweep[i]["mult"] + frac * (fee_sweep[i + 1]["mult"] - fee_sweep[i]["mult"]))
    return None


def _augment_task_v3(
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
    msa_neff: np.ndarray | None = None,
) -> dict:
    """Run v0.2.0 strictly nested evaluation + F2/F4/F5/F6 v0.3.0 diagnostics."""
    r = evaluate_nested_multimodality(
        X1, mod_X2, mod_costs, y, groups,
        tau=tau, n_splits=n_splits, seed=seed, min_child=min_child, target_prior=target_prior,
    )
    p1 = r.pop("_p1")
    mo = r.pop("_mod_oof")
    ch = r.pop("_mm_choice")
    acts = r.pop("_all_actions")

    # Target importance weights (matches evaluate_nested_multimodality exactly)
    pi_all = float(np.mean(y))
    if target_prior is not None and abs(target_prior - pi_all) > 1e-3:
        pt = float(target_prior)
        w_eval = np.where(y == 1, pt / pi_all, (1.0 - pt) / (1.0 - pi_all))
    else:
        w_eval = np.ones(len(y), dtype=np.float64)

    # Reconstruct MM_VOI probabilities and unit costs
    cvec = np.array([0.0] + [float(mod_costs[a]) for a in acts[1:]], dtype=np.float64)
    mm_p = np.empty(len(y), dtype=np.float64)
    mm_c = np.empty(len(y), dtype=np.float64)
    for j, a in enumerate(acts):
        mk = ch == j
        if np.any(mk):
            mm_p[mk] = p1[mk] if j == 0 else mo[a][mk]
            mm_c[mk] = cvec[j]

    # F6: Missed-escalation pathogenic-fraction ledger on skipped variants (vs Full100)
    skip_mk = ch == 0
    n_skip = int(np.sum(skip_mk))
    n2p_mk = skip_mk & (p1 < tau) & (mo["FULL"] >= tau)
    p2n_mk = skip_mk & (p1 >= tau) & (mo["FULL"] < tau)
    n_n2p = int(np.sum(n2p_mk))
    n_p2n = int(np.sum(p2n_mk))
    raw_pos_n2p = float(np.mean(y[n2p_mk])) if n_n2p > 0 else 0.0
    w_pos_n2p = float(np.sum(w_eval[n2p_mk & (y == 1)]) / np.sum(w_eval[n2p_mk])) if n_n2p > 0 else 0.0
    w_pos_p2n = float(np.sum(w_eval[p2n_mk & (y == 1)]) / np.sum(w_eval[p2n_mk])) if n_p2n > 0 else 0.0
    # Weighted expected missed true-positive escalations per 1,000 total variants
    w_missed_tp_per_1k = float(1000.0 * np.sum(w_eval[n2p_mk & (y == 1)]) / np.sum(w_eval))
    r["missed_escalation_ledger"] = {
        "n_skip": n_skip,
        "skip_pct": float(100.0 * n_skip / len(y)),
        "n_neg_to_pos": n_n2p,
        "neg_to_pos_rate_among_skip": float(n_n2p / max(n_skip, 1)),
        "n_pos_to_neg": n_p2n,
        "raw_y1_frac_among_neg_to_pos": raw_pos_n2p,
        "weighted_y1_frac_among_neg_to_pos": w_pos_n2p,
        "weighted_y1_frac_among_pos_to_neg": w_pos_p2n,
        "weighted_missed_tp_per_1k_all": w_missed_tp_per_1k,
    }

    # F2: Gene/cluster-level query rates (per-protein amortization audit) + exact break-even m_BE
    df_g = pd.DataFrame({"g": groups, "any_q": ch > 0})
    gene_any_q = df_g.groupby("g")["any_q"].any()
    r["per_cluster_query_audit"] = {
        "n_clusters": len(gene_any_q),
        "clusters_queried": int(gene_any_q.sum()),
        "clusters_100pct_skipped": int((~gene_any_q).sum()),
        "cluster_query_rate_pct": float(100.0 * gene_any_q.mean()),
    }
    best_m = r["contrasts"]["best_single_modality"]
    best_m_cost = float(mod_costs[best_m])
    # Augment fee_sweep with Only_best_100 at every multiplier so we get exact m_BE vs Only_best_100!
    u_best_0 = unit_nb_contributions(y, mo[best_m], tau, np.zeros(len(y)))
    nb_best_0 = float(np.sum(w_eval * u_best_0) / np.sum(w_eval))
    for row in r["fee_sweep"]:
        row["nb_only_best_100"] = float(nb_best_0 - 1000.0 * row["mult"] * best_m_cost)
    r["break_even"] = {
        "m_be_vs_full100": _compute_break_even(r["fee_sweep"], "nb_full100"),
        "m_be_vs_only_best_100": _compute_break_even(r["fee_sweep"], "nb_only_best_100"),
        "diff_0x_mm_vs_full100": float(r["fee_sweep"][0]["nb_mm_voi"] - r["fee_sweep"][0]["nb_full100"]),
    }

    # F4: Single-Modality Binary_VOI strictly on best single modality (SKIP vs best_m only)
    r_sgl = evaluate_nested_multimodality(
        X1, {"FULL": mod_X2[best_m]}, {"FULL": best_m_cost}, y, groups,
        tau=tau, n_splits=n_splits, seed=seed, min_child=min_child, target_prior=target_prior,
    )
    r["single_modality_voi_ablation"] = {
        "modality": best_m,
        "nb_binary_voi_single": float(r_sgl["policy_nb"]["MM_VOI"]),
        "nb_bu_single": float(r_sgl["policy_nb"]["BU_AllM"]),
        "nb_only_single_100": float(r_sgl["policy_nb"]["Full100"]),
        "skip_pct": float(100.0 * r_sgl["mm_action_shares"]["SKIP"]),
        "vs_bu_single": r_sgl["contrasts"]["MM_VOI_vs_BU_AllM"],
        "vs_only_single_100": r_sgl["contrasts"]["MM_VOI_vs_Full100"],
        "mm_voi_minus_binary_voi_single": float(r["policy_nb"]["MM_VOI"] - r_sgl["policy_nb"]["MM_VOI"]),
    }

    # F5: Corrected Stratum-Wise Net Benefit audit if msa_neff is provided (Pillar 1)
    if msa_neff is not None:
        med = float(np.nanmedian(msa_neff))
        u_mm = unit_nb_contributions(y, mm_p, tau, mm_c)
        u_s1 = unit_nb_contributions(y, p1, tau, np.zeros(len(y)))
        u_full = unit_nb_contributions(y, mo["FULL"], tau, np.full(len(y), float(mod_costs["FULL"])))
        u_mods = {
            m: unit_nb_contributions(y, mo[m], tau, np.full(len(y), float(mod_costs[m])))
            for m in mod_X2 if m != "FULL"
        }
        # Also compute BU_BestSingle unit NB contributions inside each stratum using r_sgl's BU policy
        p1_sgl = r_sgl["_p1"]
        p2_sgl = r_sgl["_mod_oof"]["FULL"]
        # Re-evaluate nested BU on best_m strictly for stratum comparison
        # (use r_sgl's BU_AllM query rate via inner-OOF — exact via direct recomputation on folds)
        gkf = GroupKFold(n_splits=n_splits)
        bu_sgl_p = np.zeros(len(y))
        bu_sgl_c = np.zeros(len(y))
        for tr, te in gkf.split(X1, y, groups):
            d_tr = np.abs(p1_sgl[tr] - tau)
            d_te = np.abs(p1_sgl[te] - tau)
            best_r_val, best_nb_val = 0.0, -1e9
            for rad in np.linspace(0.0, 0.50, 26):
                qm = d_tr <= rad
                u_t = unit_nb_contributions(y[tr], np.where(qm, p2_sgl[tr], p1_sgl[tr]), tau, np.where(qm, best_m_cost, 0.0))
                nb_t = float(np.mean(u_t))
                if nb_t > best_nb_val:
                    best_nb_val = nb_t
                    best_r_val = float(rad)
            q_te = d_te <= best_r_val
            bu_sgl_p[te] = np.where(q_te, p2_sgl[te], p1_sgl[te])
            bu_sgl_c[te] = np.where(q_te, best_m_cost, 0.0)
        u_bu_sgl = unit_nb_contributions(y, bu_sgl_p, tau, bu_sgl_c)

        reg = {}
        for rn, mk in [("low_msa_neff_l", msa_neff <= med), ("high_msa_neff_l", msa_neff > med)]:
            c_vs_bu = cluster_ratio_bootstrap_diff(u_mm[mk], u_bu_sgl[mk], groups[mk], n_boot=10000, seed=42)
            c_vs_best = cluster_ratio_bootstrap_diff(u_mm[mk], u_mods[best_m][mk], groups[mk], n_boot=10000, seed=42)
            reg[rn] = {
                "n": int(np.sum(mk)),
                "n_genes": len(np.unique(groups[mk])),
                "msa_neff_l_median": med,
                "action_shares": {a: float(np.mean(ch[mk] == j)) for j, a in enumerate(acts)},
                "nb_stage1": float(np.mean(u_s1[mk])),
                "nb_full100": float(np.mean(u_full[mk])),
                "nb_mm_voi": float(np.mean(u_mm[mk])),
                "nb_bu_best_single": float(np.mean(u_bu_sgl[mk])),
                "nb_only_modalities": {m: float(np.mean(u_mods[m][mk])) for m in u_mods},
                "auroc_modalities": {m: float(roc_auc_score(y[mk], mo[m][mk])) for m in u_mods},
                "mm_vs_bu_best_single": c_vs_bu,
                "mm_vs_only_best_single": c_vs_best,
            }
        r["regime_audit_msa_depth"] = reg

    return r


def run_f1_detox_clinvar_cautionary_audit() -> dict:
    """F1: Quantify exact gene-imbalance confounding on N=267 Detox Hard Missense ClinVar."""
    df3b = pd.read_parquet(PROC_DIR / "pillar3b_detox_clinvar_vus.parquet")
    miss_lab = df3b[
        df3b["label_group"].isin(["Pathogenic", "Benign"])
        & (df3b["s1_is_missense"] == 1)
        & df3b["s2_ag_avi_phred"].notna()
        & df3b["s2_ddg_stability"].notna()
    ].reset_index(drop=True)

    dense_ag_cols = ["s2_ag_avi_phred", "s2_ag_quantile", "s2_ag_raw"]
    dense_st_cols = ["s1_af2_plddt", "s1_rel_sasa", "s1_ca_dist", "s2_ddg_stability", "s2_cat_jaccard", "s2_cofactor_clash"]
    s1_miss_cols = [
        "s1_blosum62", "s1_grantham", "s1_d_hydro", "s1_abs_d_hydro",
        "s1_d_vol", "s1_abs_d_vol", "s1_d_charge", "s1_abs_d_charge",
        "s1_wt_hydro", "s1_wt_disorder_prop", "s1_pro_change", "s1_gly_change",
        "s1_cys_change", "s1_arom_change", "s1_rel_pos", "s1_term_dist",
    ]
    X1 = miss_lab[s1_miss_cols].to_numpy(dtype=np.float32)
    Xag = miss_lab[dense_ag_cols].to_numpy(dtype=np.float32)
    Xst = miss_lab[dense_st_cols].to_numpy(dtype=np.float32)
    y = miss_lab["y_pathogenic"].to_numpy(dtype=int)
    g_gene = miss_lab["gene_symbol"].astype(str).to_numpy()
    g_blk = (miss_lab["gene_symbol"].astype(str) + "_" + (miss_lab["seq_pos"].fillna(0).astype(int) // 25).astype(str)).to_numpy()

    # Gene-identity-only baseline under 25-aa block CV
    gkf_blk = GroupKFold(n_splits=5)
    p_gene_only = np.zeros(len(y))
    for tr, te in gkf_blk.split(X1, y, g_blk):
        gm = pd.Series(y[tr]).groupby(g_gene[tr]).mean().to_dict()
        glob = float(np.mean(y[tr]))
        p_gene_only[te] = [gm.get(gg, glob) for gg in g_gene[te]]

    # Strict gene-grouped 5-fold CV
    gkf_gene = GroupKFold(n_splits=5)
    p1_g, pag_g, pst_g, pfu_g = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    for fi, (tr, te) in enumerate(gkf_gene.split(X1, y, g_gene)):
        _, p1_g[te] = _inner_oof_and_fit(X1[tr], y[tr], g_gene[tr], X1[te], seed=501 + fi * 101, min_child=15)
        _, pag_g[te] = _inner_oof_and_fit(np.hstack([X1[tr], Xag[tr]]), y[tr], g_gene[tr], np.hstack([X1[te], Xag[te]]), seed=501 + fi * 101 + 13, min_child=15)
        _, pst_g[te] = _inner_oof_and_fit(np.hstack([X1[tr], Xst[tr]]), y[tr], g_gene[tr], np.hstack([X1[te], Xst[te]]), seed=501 + fi * 101 + 26, min_child=15)
        _, pfu_g[te] = _inner_oof_and_fit(np.hstack([X1[tr], Xag[tr], Xst[tr]]), y[tr], g_gene[tr], np.hstack([X1[te], Xag[te], Xst[te]]), seed=501 + fi * 101 + 39, min_child=15)

    gene_table = []
    within_gene_auc = {}
    for g, sub in miss_lab.groupby("gene_symbol"):
        np_g = int(sub["y_pathogenic"].sum())
        nb_g = int((sub["y_pathogenic"] == 0).sum())
        gene_table.append({"gene": str(g), "n": len(sub), "n_path": np_g, "n_ben": nb_g})
        if np_g >= 2 and nb_g >= 2:
            within_gene_auc[str(g)] = {
                "n": len(sub),
                "n_path": np_g,
                "n_ben": nb_g,
                "raw_avi_auroc": float(roc_auc_score(sub["y_pathogenic"], sub["s2_ag_avi_phred"])),
                "abs_ddg_auroc": float(roc_auc_score(sub["y_pathogenic"], sub["s2_ddg_stability"].abs())),
            }
    gene_table.sort(key=lambda d: d["n"], reverse=True)
    gene_mean_avi = miss_lab.groupby("gene_symbol")["s2_ag_avi_phred"].transform("mean")
    within_avi = miss_lab["s2_ag_avi_phred"] - gene_mean_avi

    return {
        "n_hard_missense": len(miss_lab),
        "n_genes": int(miss_lab["gene_symbol"].nunique()),
        "n_pathogenic": int(y.sum()),
        "n_benign": int((y == 0).sum()),
        "gba1_share_of_positives_pct": float(100.0 * miss_lab.loc[miss_lab["gene_symbol"] == "GBA1", "y_pathogenic"].sum() / y.sum()),
        "n_zero_positive_genes": int(sum(1 for r in gene_table if r["n_path"] == 0)),
        "gene_identity_only_block_cv_auroc": float(roc_auc_score(y, p_gene_only)),
        "gene_mean_avi_auroc": float(roc_auc_score(y, gene_mean_avi)),
        "within_gene_demeaned_avi_auroc": float(roc_auc_score(y, within_avi)),
        "strict_gene_grouped_cv_auroc": {
            "Stage1": float(roc_auc_score(y, p1_g)),
            "ALPHAGENOME": float(roc_auc_score(y, pag_g)),
            "STRUCT3D": float(roc_auc_score(y, pst_g)),
            "FULL": float(roc_auc_score(y, pfu_g)),
        },
        "within_gene_raw_auroc": within_gene_auc,
        "per_gene_counts": gene_table,
        "avi_composite_note": "AlphaGenome Atlas 2.0 AVI_COMPOSITE integrates AlphaMissense alongside regulatory/conservation tracks for coding missense variants.",
    }


def main() -> None:
    t0 = time.time()

    # 1. PILLAR 1: ProteinGym Human DMS (329,664 variants, 81 UniProt genes)
    df1 = pd.read_parquet(PROC_DIR / "pillar1_proteingym_human_dms.parquet")
    s1_all = [c for c in df1.columns if c.startswith("s1_")]
    s1_zmsa = [c for c in s1_all if ("msa" not in c.lower() and "site_indep" not in c.lower())]
    X1_full = df1[s1_all].to_numpy(dtype=np.float32)
    X1_zmsa = df1[s1_zmsa].to_numpy(dtype=np.float32)
    g1 = df1["UniProt_ID"].astype(str).to_numpy()
    neff1 = df1["MSA_Neff_L"].to_numpy(dtype=np.float64)
    mod_p1 = {
        "MSA": df1[PILLAR1_CHANNELS["MSA"]].to_numpy(dtype=np.float32),
        "PLM": df1[PILLAR1_CHANNELS["PLM"]].to_numpy(dtype=np.float32),
        "STRUCT3D": df1[PILLAR1_CHANNELS["STRUCT3D"]].to_numpy(dtype=np.float32),
        "FULL": df1[PILLAR1_ALL_S2].to_numpy(dtype=np.float32),
    }
    costs_p1 = {"MSA": 0.004, "PLM": 0.007, "STRUCT3D": 0.012, "FULL": 0.020}

    p1_tasks = {}
    for key, X_use, ycol, tau in [
        ("y_severe15_cpu_s1", X1_full, "y_severe15", 0.15),
        ("y_severe15_zero_msa_s1", X1_zmsa, "y_severe15", 0.15),
        ("y_lof_cpu_s1", X1_full, "y_lof", 0.25),
    ]:
        p1_tasks[key] = _augment_task_v3(
            X_use, mod_p1, costs_p1, df1[ycol].to_numpy(dtype=int), g1,
            tau=tau, n_splits=5, seed=201, msa_neff=neff1,
        )
        print(f"[V3 P1 {key}] MM={p1_tasks[key]['policy_nb']['MM_VOI']:.2f} "
              f"BU_Sgl={p1_tasks[key]['policy_nb']['BU_BestSingle']:.2f} "
              f"BinVOI_Sgl={p1_tasks[key]['single_modality_voi_ablation']['nb_binary_voi_single']:.2f} "
              f"m_BE_Full={p1_tasks[key]['break_even']['m_be_vs_full100']}")
    (RES_V3 / "pillar1_v3.json").write_text(json.dumps({"rows": len(df1), "genes": int(df1["UniProt_ID"].nunique()), "tasks": p1_tasks}, indent=2))

    # 2. PILLAR 2: ProteinGym Clinical (62,727 variants, 2,525 genes) + ACMG tau=0.90 + Supervision Audit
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

    p2_tracks = {}
    for tname, m_d, c_d, tau, tgt_pi in [
        ("zero_nan_unsup_acmg10_tau0.10", mod_p2_zn, costs_p2_zn, 0.10, 0.10),
        ("all_unsup_acmg10_tau0.10", mod_p2_u, costs_p2_u, 0.10, 0.10),
        ("zero_nan_unsup_acmg10_tau0.90", mod_p2_zn, costs_p2_zn, 0.90, 0.10),
        ("zero_nan_unsup_native_tau0.20", mod_p2_zn, costs_p2_zn, 0.20, None),
        ("all_unsup_native_tau0.20", mod_p2_u, costs_p2_u, 0.20, None),
    ]:
        p2_tracks[tname] = _augment_task_v3(X1_p2, m_d, c_d, y2, g2, tau=tau, n_splits=5, seed=301, target_prior=tgt_pi)
        print(f"[V3 P2 {tname}] MM={p2_tracks[tname]['policy_nb']['MM_VOI']:.2f} "
              f"BU_Sgl={p2_tracks[tname]['policy_nb']['BU_BestSingle']:.2f} "
              f"BinVOI_Sgl={p2_tracks[tname]['single_modality_voi_ablation']['nb_binary_voi_single']:.2f} "
              f"geneQ={p2_tracks[tname]['per_cluster_query_audit']['cluster_query_rate_pct']:.1f}%")

    # Carry forward exact indicator-free supervision inflation from v2 (identical seed & splits)
    p2_v2 = json.loads((ROOT / "results_v2/pillar2_nested.json").read_text())
    (RES_V3 / "pillar2_v3.json").write_text(json.dumps({
        "rows": len(df2),
        "genes": int(df2["protein"].nunique()),
        "supervision_inflation": p2_v2["supervision_inflation"],
        "tracks": p2_tracks,
    }, indent=2))

    # 3. PILLAR 3: DetoxEnz MaveDB DMS (16,275 variants, exact 20.0% per gene) — Block CV + LOGO Gene CV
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
    g3a_gene = df3a["gene_symbol"].astype(str).to_numpy()
    costs_3a = {"AF2_CTX": 0.008, "HOLO_3D": 0.020, "FULL": 0.025}

    p3_blk = _augment_task_v3(X1_3a, mod_3a, costs_3a, y3a, g3a_blk, tau=0.20, n_splits=5, seed=401)
    p3_logo = _augment_task_v3(X1_3a, mod_3a, costs_3a, y3a, g3a_gene, tau=0.20, n_splits=3, seed=401)
    f1_audit = run_f1_detox_clinvar_cautionary_audit()

    (RES_V3 / "pillar3_v3.json").write_text(json.dumps({
        "rows_dms": len(df3a),
        "genes_dms": int(df3a["gene_symbol"].nunique()),
        "pillar3_dms_block_cv": p3_blk,
        "pillar3_dms_logo_gene_cv": p3_logo,
        "f1_detox_clinvar_cautionary_audit": f1_audit,
    }, indent=2))

    # 4. MASTER 5-TASK HOLM-ADJUSTED TABLE (408,666 analyzed variants; 0 unanalyzed rows in headline)
    primary_5 = [
        ("P1_DMS_Sev15_CPU", p1_tasks["y_severe15_cpu_s1"]),
        ("P1_DMS_Sev15_ZeroMSA", p1_tasks["y_severe15_zero_msa_s1"]),
        ("P2_ClinVar_0NaN_ACMG10", p2_tracks["zero_nan_unsup_acmg10_tau0.10"]),
        ("P2_ClinVar_Unsup_ACMG10", p2_tracks["all_unsup_acmg10_tau0.10"]),
        ("P3_Detox_DMS_SeqAF2Holo", p3_blk),
    ]
    p_bus = holm_adjust([t["contrasts"]["MM_VOI_vs_BU_BestSingle"]["p_dh"] for _, t in primary_5])
    p_only = holm_adjust([t["contrasts"]["MM_VOI_vs_BestSingleMod"]["p_dh"] for _, t in primary_5])
    p_s1 = holm_adjust([t["contrasts"]["MM_VOI_vs_Stage1"]["p_dh"] for _, t in primary_5])
    p_full = holm_adjust([t["contrasts"]["MM_VOI_vs_Full100"]["p_dh"] for _, t in primary_5])
    p_bu = holm_adjust([t["contrasts"]["MM_VOI_vs_BU_AllM"]["p_dh"] for _, t in primary_5])

    master_rows = []
    for idx, (name, t) in enumerate(primary_5):
        bm = t["contrasts"]["best_single_modality"]
        master_rows.append({
            "task": name,
            "tau": t["tau"],
            "prev": round(t["prevalence"], 3),
            "best_single": bm,
            "S1": round(t["policy_nb"]["Stage1"], 2),
            "Only_Best": round(t["policy_nb"][f"Only_{bm}_100"], 2),
            "BU_Sgl": round(t["policy_nb"]["BU_BestSingle"], 2),
            "BinVOI_Sgl": round(t["single_modality_voi_ablation"]["nb_binary_voi_single"], 2),
            "MM_VOI": round(t["policy_nb"]["MM_VOI"], 2),
            "Full100": round(t["policy_nb"]["Full100"], 2),
            "BU_All": round(t["policy_nb"]["BU_AllM"], 2),
            "Save%": round(t["mm_cost_savings_pct"], 1),
            "m_BE_Full": round(t["break_even"]["m_be_vs_full100"], 2) if t["break_even"]["m_be_vs_full100"] is not None else None,
            "dBU_Sgl": round(t["contrasts"]["MM_VOI_vs_BU_BestSingle"]["diff"], 2),
            "pH_BU_Sgl": round(p_bus[idx], 4),
            "dOnly_Best": round(t["contrasts"]["MM_VOI_vs_BestSingleMod"]["diff"], 2),
            "pH_Only_Best": round(p_only[idx], 4),
            "dS1": round(t["contrasts"]["MM_VOI_vs_Stage1"]["diff"], 2),
            "pH_S1": round(p_s1[idx], 4),
            "dFull": round(t["contrasts"]["MM_VOI_vs_Full100"]["diff"], 2),
            "pH_Full": round(p_full[idx], 4),
            "dBU_All": round(t["contrasts"]["MM_VOI_vs_BU_AllM"]["diff"], 2),
            "pH_BU_All": round(p_bu[idx], 4),
        })

    (RES_V3 / "master_v3_summary.json").write_text(json.dumps({
        "total_analyzed_variants": 329664 + 62727 + 16275,
        "master_5task_nested": master_rows,
        "elapsed_sec": round(time.time() - t0, 1),
    }, indent=2))
    print(f"\nDONE V3 HARDENED SUITE in {time.time() - t0:.1f}s!")
    print(json.dumps(master_rows, indent=2))


if __name__ == "__main__":
    main()
