"""Deterministic <1s checkpoint-to-table verifier for VUS-Collision v0.2.0 (strictly nested CV)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path("/Volumes/WS4TB/vus_collision")
RES_V1 = ROOT / "results"
RES_V2 = ROOT / "results_v2"


def main() -> None:
    checks = 0
    b1 = json.loads((RES_V1 / "block1_stage_a_pilots.json").read_text())
    p1 = json.loads((RES_V2 / "pillar1_nested.json").read_text())
    p2 = json.loads((RES_V2 / "pillar2_nested.json").read_text())
    p3 = json.loads((RES_V2 / "pillar3_nested.json").read_text())
    ms = json.loads((RES_V2 / "master_v2_nested_summary.json").read_text())
    led = pd.read_csv(RES_V2 / "detox_missense_vus_acmg10_ledger.csv")

    # Stage-A pilot & split-pilot FWER invariants
    assert b1["n_pilots"] == 40
    assert b1["split_pilot_null_fwer"] <= 0.05
    assert b1["pilot_comparison"]["bc_offset"]["mean_gain_rmse"] < b1["pilot_comparison"]["no_offset"]["mean_gain_rmse"]
    assert b1["twin_audit"]["seq_beta_kl_twin_waste_rate"] < b1["twin_audit"]["oneshot_cmi_twin_waste_rate"]
    checks += 4

    # All 6 strictly nested tasks must beat Stage-1, Full100, and BU_AllM at Holm p <= 0.005
    rows = ms["master_6task_nested"]
    assert len(rows) == 6
    for r in rows:
        assert r["dS1"] > 5.0 and r["pH_S1"] <= 0.005, f"Stage1 fail on {r['task']}"
        assert r["dFull"] > 5.0 and r["pH_Full"] <= 0.005, f"Full100 fail on {r['task']}"
        assert r["dBU"] > 2.0 and r["pH_BU"] <= 0.005, f"BU_AllM fail on {r['task']}"
        assert r["Save%"] >= 50.0, f"Cost saving low on {r['task']}"
        checks += 4

    # Both 2,525-gene ClinVar ACMG10 tracks beat even BU_BestSingle with Holm p < 0.05 + tight weighted calibration!
    for tk in ("zero_nan_unsup_acmg10_tau0.10", "all_unsup_acmg10_tau0.10"):
        tr = p2["tracks"][tk]
        assert tr["contrasts"]["MM_VOI_vs_BU_BestSingle"]["diff"] > 1.0
        assert tr["contrasts"]["MM_VOI_vs_BU_BestSingle"]["p_dh"] < 0.01
        assert abs(tr["calibration"]["MM_VOI"]["citl"]) < 0.05
        assert tr["calibration"]["MM_VOI"]["ici"] < 0.01
        checks += 4

    # Zero-NaN ClinVar & Detox Hard Missense checks
    assert p1["rows"] == 329_664 and p1["genes"] == 81
    assert p2["rows"] == 62_727 and p2["genes"] == 2525
    assert p2["supervision_inflation"]["auroc_supervision_gap"] > 0.03
    assert len(led) == 1002 and int(led["gene_symbol"].nunique()) == 19
    assert p3["pillar3b_missense_vus_dual_threshold"]["tau_0.10"]["queried_flip_rate"] > 0.35
    checks += 5

    print(f"VERIFIED_OK: {checks}/{checks} strictly nested v0.2.0 invariants passed!")


if __name__ == "__main__":
    main()
