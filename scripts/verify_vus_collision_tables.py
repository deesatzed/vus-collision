"""Deterministic <1s checkpoint-to-table verifier for VUS-Collision v1.1.0."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/Volumes/WS4TB/vus_collision")
RES_V3 = ROOT / "results_v3"


def main() -> None:
    checks = 0
    sa = json.loads((RES_V3 / "stage_a_200pilots_v3.json").read_text())
    p1 = json.loads((RES_V3 / "pillar1_v3.json").read_text())
    p2 = json.loads((RES_V3 / "pillar2_v3.json").read_text())
    p3 = json.loads((RES_V3 / "pillar3_v3.json").read_text())
    ms = json.loads((RES_V3 / "master_v3_summary.json").read_text())

    # 1. Stage-A 200-pilot invariants (F7)
    assert sa["n_pilots"] == 200 and sa["n_sub"] == 64519 and sa["n_genes"] == 81
    assert sa["split_pilot_null_ci95"][1] < 0.05
    assert sa["cv4_pilot_null_ci95"][1] < 0.05
    assert sa["pilot_comparison"]["bc_offset"]["mean_gain_rmse"] < sa["pilot_comparison"]["no_offset"]["mean_gain_rmse"]
    assert sa["rmse_wilcoxon_bc_vs_no_offset"] < 1e-20
    assert sa["twin_audit"]["seq_beta_kl_twin_waste_rate"] < sa["twin_audit"]["oneshot_cmi_twin_waste_rate"]
    checks += 6

    # 2. Total analyzed variants = 408,666 (0 unanalyzed rows in headline, F10)
    assert p1["rows"] == 329_664 and p1["genes"] == 81
    assert p2["rows"] == 62_727 and p2["genes"] == 2525
    assert p3["rows_dms"] == 16_275 and p3["genes_dms"] == 3
    assert ms["total_analyzed_variants"] == 329_664 + 62_727 + 16_275 == 408_666
    checks += 4

    # 3. Master 5-task nested invariants & break-evens (F2)
    rows = ms["master_5task_nested"]
    assert len(rows) == 5
    for r in rows:
        assert r["dS1"] > 5.0 and r["pH_S1"] <= 0.005
        assert r["dFull"] > 5.0 and r["pH_Full"] <= 0.005
        assert r["dBU_All"] > 2.0 and r["pH_BU_All"] <= 0.005
        assert 0.0 < r["m_BE_Full"] < 0.60
        checks += 4

    # 4. ClinVar ACMG10 wins vs BU_BestSingle & Only_Best_100 + Single-Modality BinVOI decoupling (F4)
    for tk in ("zero_nan_unsup_acmg10_tau0.10", "all_unsup_acmg10_tau0.10"):
        tr = p2["tracks"][tk]
        assert tr["contrasts"]["MM_VOI_vs_BU_BestSingle"]["diff"] > 1.0
        assert tr["contrasts"]["MM_VOI_vs_BU_BestSingle"]["p_dh"] < 0.01
        assert tr["single_modality_voi_ablation"]["nb_binary_voi_single"] >= tr["policy_nb"]["MM_VOI"]
        assert tr["per_cluster_query_audit"]["cluster_query_rate_pct"] > 98.0
        assert tr["calibration"]["MM_VOI"]["ici"] < 0.01
        checks += 5

    # 5. ACMG Likely Pathogenic tau=0.90 boundary (F3)
    t90 = p2["tracks"]["zero_nan_unsup_acmg10_tau0.90"]
    assert t90["policy_nb"]["MM_VOI"] < 0.0 and t90["policy_nb"]["Full100"] < -30.0
    checks += 1

    # 6. Pillar 1 exact stratum additivity check (MM-VOI and Global BU_BestSingle)
    p1_ex = json.loads((RES_V3 / "p1_exact_global_bu_strata_v5.json").read_text())
    w_lo = p1_ex["low_msa"]["n"] / 329_664
    w_hi = p1_ex["high_msa"]["n"] / 329_664
    imp_bu = w_lo * p1_ex["low_msa"]["nb_global_bu_best_single"] + w_hi * p1_ex["high_msa"]["nb_global_bu_best_single"]
    imp_mm = w_lo * p1_ex["low_msa"]["nb_mm"] + w_hi * p1_ex["high_msa"]["nb_mm"]
    assert abs(imp_bu - p1["tasks"]["y_severe15_cpu_s1"]["policy_nb"]["BU_BestSingle"]) < 0.02
    assert abs(imp_mm - p1["tasks"]["y_severe15_cpu_s1"]["policy_nb"]["MM_VOI"]) < 0.02
    checks += 2

    # 7. Supervision circularity gap + Pillar 3 LOGO per-gene reconciliation + cautionary audit + withdrawn CSVs
    assert p2["supervision_inflation"]["auroc_supervision_gap"] > 0.03
    assert p3["pillar3_dms_logo_gene_cv"]["policy_nb"]["MM_VOI"] > p3["pillar3_dms_logo_gene_cv"]["policy_nb"]["Full100"]
    pg = json.loads((RES_V3 / "p3_logo_per_gene_v5.json").read_text())
    assert sum(pg[g]["n"] for g in pg) == 16_275
    imp_logo_mm = sum(pg[g]["n"] * pg[g]["MM_VOI"] for g in pg) / 16_275
    assert abs(imp_logo_mm - p3["pillar3_dms_logo_gene_cv"]["policy_nb"]["MM_VOI"]) < 0.05
    f1 = p3["f1_detox_clinvar_cautionary_audit"]
    assert f1["gene_identity_only_block_cv_auroc"] > 0.90
    assert f1["strict_gene_grouped_cv_auroc"]["ALPHAGENOME"] < 0.55
    assert not (ROOT / "results/detox_1134_vus_collision_ledger.csv").exists()
    assert not (ROOT / "results_v2/detox_missense_vus_acmg10_ledger.csv").exists()
    checks += 8

    # 8. v1.1.0 nested BU_BestSingle(m) fee sweep & 30-pilot leak-free twin audit invariants
    v110 = json.loads((RES_V3 / "v110_fee_bu_and_twin_audit.json").read_text())
    tw = v110["twin_audit_30pilots_leakfree"]
    assert tw["n_pilots"] == 30
    assert tw["seq_beta_kl_twin_waste_rate"] < tw["oneshot_cmi_twin_waste_rate"]
    assert tw["oneshot_cmi_twins_and_slots"] == [47, 90]
    assert tw["seq_beta_kl_twins_and_slots"] == [14, 51]
    checks += 4
    for r in rows:
        sw = v110["fee_sweeps_with_bu"][r["task"]]
        row_1x = next(x for x in sw["fee_sweep"] if abs(x["mult"] - 1.0) < 1e-9)
        assert abs(row_1x["nb_mm_voi"] - r["MM_VOI"]) < 0.02
        assert abs(row_1x["nb_bu_best_single"] - r["BU_Sgl"]) < 0.02
        checks += 2

    print(f"VERIFIED_OK: {checks}/{checks} hardened v1.1.0 invariants passed!")


if __name__ == "__main__":
    main()
