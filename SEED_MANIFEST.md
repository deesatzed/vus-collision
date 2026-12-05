# SEED_MANIFEST (`vus_collision` `v1.0.0`)

All stochastic procedures (200 Monte Carlo two-phase pilots, LightGBM subsampling, inner/outer nested splits, and cluster ratio bootstraps) are strictly seeded for deterministic reproducibility.

## Environment Lock
- **Python:** 3.13.13 (isolated `uv` environment; locked in `uv.lock` and `requirements-lock.txt`)
- **Core Libraries:** `lightgbm==4.7.0`, `scikit-learn==1.9.1`, `scipy==1.18.1`, `duckdb==2.0.1`, `pandas==3.1.2`, `numpy==2.5.5`, `matplotlib==3.11.2`, `pytest`, `ruff`
- **Prespecified Protocol Lock:** `PLAN.md` (Git commit `3f9b7ba`, 2026-12-04); computational checkpoint commit `4d2b469`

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
| Cluster Ratio Bootstrap ($B=10{,}000$) | `core_sfa.cluster_ratio_bootstrap_diff` | `seed + 1..6` / `42` | `np.random.default_rng(seed + 1..6)` for primary outer contrasts (`201`/`301`/`401`); `42` for MSA-stratum & ablation contrasts | All contrast CIs & 5-task Holm $p$-values |
| Skipped Flip 95% Cluster UB ($B=3{,}000$) | `core_sfa.skipped_action_flip_bounds` | `seed + 9` | `np.random.default_rng(seed + 9)` ($B=3{,}000$) | Table 5 (`pillar1_v3.json`, `pillar2_v3.json`, `pillar3_v3.json`) |
