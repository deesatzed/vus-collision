# VUS-Collision: Value-of-Information Variant Triage (`v0.5.0-draft`, Unsealed)

Standalone research repository for **Value-of-Information Variant Triage: Budgeted Two-Phase Channel Discovery and Selective Acquisition Across Human Deep Mutational Scans, ClinVar, and Clinically Relevant Enzymes** (code & checkpoint commit `4d2b469`; initial protocol `PLAN.md` commit `3f9b7ba`).

> **Status:** Unsealed Review Draft (`v0.5.0-draft`) ready for final pre-seal verification. Exploratory 18-enzyme ClinVar VUS ledgers have been permanently withdrawn (`WITHDRAWN_VUS_LEDGER_NOTE.md`). All results are retrospective and *in silico*; not cleared for clinical patient care.

## Author
- **Wayne A. Satz, MD** (`satzwa@temple.edu`, ORCID: `0000-0003-3090-3852`)
- Department of Emergency Medicine, Lewis Katz School of Medicine at Temple University, Philadelphia, PA 19140, USA

## Key Benchmark & Verification Summary (`v0.5.0-draft`)
- **408,666 Analyzed Missense Variants:** Pillar 1 ProteinGym DMS (`329,664` variants, 183 proteins), Pillar 2 ClinVar (`62,727` variants, 2,525 genes, exact `0%-NaN` complete-case and unsupervised cohorts), and Pillar 3 clinically relevant human enzyme DMS (`16,275` variants in `GBA1`, `TPMT`, and `VKORC1`, exact `20.0%` prevalence per gene).
- **Stage-A Two-Phase Channel Screening (200 Independent Pilots):** `BC-offset` reduces calibration RMSE by `24.9%` vs. `No-offset` (`1.56` vs. `2.07 × 10^-3`, Wilcoxon `p = 1.44e-34`) and matches `IPW` (`1.55 × 10^-3`, `p = 0.721`), with split-pilot null FWER `3/200 = 1.5%` (95% Clopper-Pearson CI `[0.31%, 4.32%]`) and 4-fold CV FWER `0/200 = 0.0%` (`[0.00%, 1.83%]`).
- **Stage-B Nested Value-of-Information Triage:** Single-modality bin-wise VOI (`BinVOI_BestSingle`) and multimodal VOI (`MM-VOI`) significantly outperform both global band rules (`BU_BestSingle`) and single-modality fixed acquisition (`Only_Best_100`) on both ClinVar curation-referral tracks (`+3.61` and `+1.53` Net Benefit/1,000, Holm-adjusted `p <= 0.0104`), with `70.0%–88.8%` compute savings and break-even fee multipliers `0.02x–0.45x`.
- **Exact Reconciled Sensitivity Analyses:** Exact additive MSA-depth stratification on Pillar 1 (`Global BU_BestSingle` = `75.94` shallow / `74.35` deep → `75.14` overall; `MM-VOI` = `74.59` / `74.86` → `74.72` overall), per-gene leave-one-gene-out sensitivity on Pillar 3 (`GBA1 -8.33`, `TPMT +5.63`, `VKORC1 -9.63`), ACMG Likely Pathogenic (`tau* = 0.90`) evaluation, missed-escalation pathogenic-fraction ledger, and cautionary gene-imbalance audit of the `N=267` 18-enzyme ClinVar cohort (`GBA1 = 181/204`, gene-identity-only AUROC `0.931`, strict gene-grouped CV `0.433`).
- **Automated Verification:** `51` programmatic table, stratum-additivity, and manifest invariants (`scripts/verify_vus_collision_tables.py`) plus unit tests (`pytest`).

## Quick Verification
```bash
cd /Volumes/WS4TB/vus_collision
.venv/bin/pytest -q
.venv/bin/ruff check src scripts tests
.venv/bin/python scripts/verify_vus_collision_tables.py
```

## Rebuilding the Unsealed Manuscript PDF
```bash
cd /Volumes/WS4TB/vus_collision/manuscript
tectonic -X compile main.tex --keep-logs
```
