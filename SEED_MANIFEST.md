# SEED_MANIFEST (`vus_collision` `v0.2.0-draft`)

All stochastic procedures (Monte Carlo two-phase pilots, LightGBM subsampling, inner/outer nested splits, and $B=10{,}000$ cluster ratio bootstraps) are strictly seeded for deterministic reproducibility.

## Environment Lock
- **Python:** 3.13 (isolated `uv` environment at `.venv`)
- **Core Libraries:** `lightgbm==4.7.x`, `scikit-learn==1.9.x`, `scipy==1.18.x`, `duckdb==2.0.x`, `pandas`, `numpy`, `matplotlib`, `pytest==9.2.x`, `ruff==0.17.x`
- **OS / Architecture:** macOS arm64 (Apple Silicon)

## Deterministic Seed Table

| Component | Script / Function | Base Seed | Derived Seed Formula | Locked Output |
| :--- | :--- | :---: | :--- | :--- |
| Stage-A 40 Two-Phase Pilots | `scripts/run_stage_a_pilots.py` | `42` | `seed + rep * 100` (`rep=0..39`) | `results/block1_stage_a_pilots.json` |
| Pillar 1 Nested CV (3 tasks) | `scripts/run_vus_collision_v2_nested.py` | `201` | Outer fold `seed + fold*101`, modality `+ j*13`, inner fold `+ k*7`, dispersion `seed + fold*31 + j` | `results_v2/pillar1_nested.json` |
| Pillar 2 Nested CV (4 tracks) | `scripts/run_vus_collision_v2_nested.py` | `301` | Same strictly nested derivation | `results_v2/pillar2_nested.json` |
| Pillar 2 Supervision Audit | `scripts/run_vus_collision_v2_nested.py` | `370` / `380` | `370 + fold` (unsup), `380 + fold` (sup meta) | `results_v2/pillar2_nested.json` |
| Pillar 3A Detox DMS Nested CV | `scripts/run_vus_collision_v2_nested.py` | `401` | Same strictly nested derivation | `results_v2/pillar3_nested.json` |
| Pillar 3B Hard Missense Nested CV | `scripts/run_vus_collision_v2_nested.py` | `501` | Same strictly nested derivation (`min_child=15`) | `results_v2/pillar3_nested.json` |
| Pillar 3B Live 1,002 VUS Ledger | `scripts/run_vus_collision_v2_nested.py` | `601..653` | `601` (S1), `611` (AG), `621` (3D), `631` (FULL), `650+j` (disp) | `results_v2/detox_missense_vus_acmg10_ledger.csv` |
| Cluster Ratio Bootstrap ($B=10{,}000$) | `core_sfa.cluster_ratio_bootstrap_diff` | `42` | Fixed `np.random.default_rng(42)` | All contrast CIs & Holm $p$-values |
| Skipped Flip 95\% Cluster UB | `core_sfa.skipped_action_flip_bounds` | `42` | Fixed `np.random.default_rng(42)` ($B=5{,}000$) | Table 5 (`calibration` & `skipped_bounds`) |
