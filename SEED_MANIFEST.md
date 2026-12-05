# SEED_MANIFEST (`vus_collision` `v0.5.0-draft`)

All stochastic procedures (200 Monte Carlo two-phase pilots, LightGBM subsampling, inner/outer nested splits, and $B=10{,}000$ cluster ratio bootstraps) are strictly seeded for deterministic reproducibility.

## Environment Lock
- **Python:** 3.13 (isolated `uv` environment at `.venv`)
- **Core Libraries:** `lightgbm==4.7.x`, `scikit-learn==1.9.x`, `scipy==1.18.x`, `duckdb==2.0.x`, `pandas`, `numpy`, `matplotlib`, `pytest==9.2.x`, `ruff==0.17.x`
- **Prespecified Protocol Lock:** `PLAN.md` (Git commit `3f9b7ba`, 2026-12-04); hardened code checkpoint `4d2b469`

## Deterministic Seed Table

| Component | Script / Function | Base Seed | Derived Seed Formula | Locked Output |
| :--- | :--- | :---: | :--- | :--- |
| Stage-A Subsample (`64,519` rows, $\le 900$/gene) | `scripts/run_stage_a_200pilots.py` | `202601` | `np.random.default_rng(202601)` | `results_v3/stage_a_200pilots_v3.json` |
| Stage-A 200 Two-Phase Pilots | `scripts/run_stage_a_200pilots.py` | `7000` | `7000 + rep` (`rep=0..199`) | `results_v3/stage_a_200pilots_v3.json` |
| Pillar 1 Nested CV (3 tasks + exact MSA-depth strata) | `scripts/run_vus_collision_v3_hardened.py` | `201` | Outer `seed + fold*101`, mod `+ j*13`, inner `+ k*7`, disp `seed + fold*31 + j` | `results_v3/pillar1_v3.json`, `results_v3/p1_exact_global_bu_strata_v5.json` |
| Pillar 2 Nested CV (5 tracks incl. $\tau^*=0.90$) | `scripts/run_vus_collision_v3_hardened.py` | `301` | Same strictly nested derivation | `results_v3/pillar2_v3.json` |
| Pillar 2 Supervision Audit | `scripts/run_vus_collision_v2_nested.py` | `370` / `380` | `370 + fold` (unsup), `380 + fold` (sup meta) | `results_v3/pillar2_v3.json` |
| Pillar 3 Clinically Relevant Enzyme DMS (96-Block & 3-Gene LOGO) | `scripts/run_vus_collision_v3_hardened.py` | `401` | Same strictly nested derivation | `results_v3/pillar3_v3.json`, `results_v3/p3_logo_per_gene_v5.json` |
| 18-Enzyme ClinVar Cautionary Audit (`N=267`) | `scripts/run_vus_collision_v3_hardened.py` | `501` | Strict gene-grouped 5-fold CV (`min_child=15`) | `results_v3/pillar3_v3.json` |
| Cluster Ratio Bootstrap ($B=10{,}000$) | `core_sfa.cluster_ratio_bootstrap_diff` | `42` | `np.random.default_rng(42)` | All contrast CIs & 5-task Holm $p$-values |
| Skipped Flip 95% Cluster UB | `core_sfa.skipped_action_flip_bounds` | `42` | `np.random.default_rng(42)` ($B=5{,}000$) | Table 5 |
