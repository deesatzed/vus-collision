"""Deterministic <1s checkpoint-to-table verifier for VUS-Collision."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path("/Volumes/WS4TB/vus_collision")
RES = ROOT / "results"


def main() -> None:
    checks = 0
    b1 = json.loads((RES / "block1_stage_a_pilots.json").read_text())
    b2 = json.loads((RES / "block2_pillar1_multimodality_voi.json").read_text())
    b3 = json.loads((RES / "block3_pillar2_clinical_supervision.json").read_text())
    b4 = json.loads((RES / "block4_pillar3_detox_atlas_vus.json").read_text())
    ms = json.loads((RES / "master_summary.json").read_text())
    led = pd.read_csv(RES / "detox_1134_vus_collision_ledger.csv")

    # Block 1 checks
    assert b1["n_pilots"] == 40
    assert b1["split_pilot_null_fwer"] <= 0.05
    assert b1["pilot_comparison"]["bc_offset"]["mean_gain_rmse"] < b1["pilot_comparison"]["no_offset"]["mean_gain_rmse"]
    assert b1["twin_audit"]["seq_beta_kl_twin_waste_rate"] < b1["twin_audit"]["oneshot_cmi_twin_waste_rate"]
    checks += 4

    # Block 2 checks
    assert b2["rows"] == 329_664 and b2["uniprot_genes"] == 81
    p1_sev = b2["tasks"]["y_severe15"]
    assert p1_sev["policy_nb"]["MM_VOI"] > p1_sev["policy_nb"]["Stage1"]
    assert p1_sev["policy_nb"]["MM_VOI"] > p1_sev["policy_nb"]["Full100"]
    assert p1_sev["policy_nb"]["MM_VOI"] > p1_sev["policy_nb"]["BU_AllM"]
    checks += 4

    # Block 3 checks
    assert b3["rows"] == 62_727 and b3["genes"] == 2525
    assert b3["supervision_inflation"]["auroc_supervision_gap"] > 0.03
    for tk in ("unsupervised_tau_0.10", "unsupervised_tau_0.20", "unsupervised_tau_0.50"):
        r = b3["tracks"][tk]
        assert r["policy_nb"]["MM_VOI"] > r["policy_nb"]["BU_AllM"]
        assert r["contrasts"]["MM_VOI_vs_BU_AllM"]["p_dh"] <= 0.001
        checks += 2
    checks += 2

    # Block 4 checks
    r3a = b4["pillar3a_dms_holo"]
    r3b = b4["pillar3b_clinvar_multiscale"]
    assert r3a["policy_nb"]["MM_VOI"] > r3a["policy_nb"]["BU_AllM"]
    assert r3b["policy_nb"]["MM_VOI"] > r3b["policy_nb"]["BU_BestSingle"]
    assert len(led) == 1134 and int(led["gene_symbol"].nunique()) == 19
    assert b4["pillar3b_live_vus_summary"]["queried_action_flip_rate"] > 3.0 * b4["pillar3b_live_vus_summary"]["skipped_action_flip_rate"]
    checks += 4

    # Cross-check master summary JSON against individual block JSONs
    rows = {r["task"]: r for r in ms["master_6task_holm_table"]}
    assert abs(rows["P1_DMS_Severe15"]["MM_VOI"] - round(p1_sev["policy_nb"]["MM_VOI"], 2)) < 1e-9
    assert abs(rows["P3A_Detox_DMS_Holo"]["MM_VOI"] - round(r3a["policy_nb"]["MM_VOI"], 2)) < 1e-9
    assert abs(rows["P3B_Detox_ClinVar"]["MM_VOI"] - round(r3b["policy_nb"]["MM_VOI"], 2)) < 1e-9
    checks += 3

    print(f"VERIFIED_OK: {checks}/{checks} deterministic checkpoint-to-table invariants passed!")


if __name__ == "__main__":
    main()
