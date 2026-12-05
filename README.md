# VUS-Collision: Value-of-Information Variant Triage (`v0.4.0-draft`, Unsealed)

Standalone research repository for **Value-of-Information Variant Triage: Budgeted Two-Phase Channel Discovery and Selective Acquisition Across Human Deep Mutational Scans, ClinVar, and Detoxification Enzymes** (code & checkpoint commit `1cffe3d`; initial protocol `PLAN.md` commit `3f9b7ba`).

> **Status:** Unsealed Review Draft (`v0.4.0-draft`) addressing all editorial findings (`F1–F10` and recheck items `R1–R6`) prior to preprint sealing. Exploratory detoxification ClinVar VUS ledgers have been permanently withdrawn (`WITHDRAWN_VUS_LEDGER_NOTE.md`). All results are retrospective and *in silico*; not cleared for clinical patient care.

## Author
- **Wayne A. Satz, MD** (`satzwa@temple.edu`, ORCID: `0000-0003-3090-3852`)
- Department of Emergency Medicine, Lewis Katz School of Medicine at Temple University, Philadelphia, PA 19140, USA

## Key `v0.3.0-draft` Hardening Milestones
- **F1:** Removed gene-imbalance-confounded `N=267` Detox ClinVar triage & `1,002`-VUS ledger from primary claims; added explicit cautionary gene-imbalance audit (`GBA1 = 181/204`, gene-identity-only AUROC `0.931`, strict gene-grouped CV collapse `0.433`) and Leave-One-Gene-Out 3-gene CV for Pillar 3 Detox MaveDB DMS (`16,275` variants, exact `20.0%` prevalence/gene).
- **F2:** Led with `BU_BestSingle` and `Only_Best_100`; added explicit `0.0x` zero-fee comparisons, exact break-even fee multipliers (`m_BE = 0.02x–0.45x`), and per-gene query rates (`99.0%–100.0%`).
- **F3:** Removed clinical reclassification/safety-refusal claims; defined $\tau^* = 0.10$ as functional-assay/curation referral; added ACMG Likely Pathogenic $\tau^* = 0.90$ evaluation (`MM-VOI = -1.95`, `Full100 = -39.67`).
- **F4 & F5:** Added single-modality `BinVOI_BestSingle` decoupling (`61.39` and `65.04` on ClinVar ACMG10) and Pillar 1 stratum-wise MSA-depth Net Benefit (`+4.30`, $p = 0.0058$ vs. `BU_BestSingle` inside shallow-MSA proteins).
- **F6 & F7:** Added Missed-Escalation Pathogenic-Fraction Ledger and scaled Stage-A to **200 independent pilots** (split-pilot FWER `3/200 = 1.5%`, 95% CP CI `[0.31%, 4.32%]`; 4-fold CV `0/200 = 0.0%`, `[0.00%, 1.83%]`; honest `BC-offset` vs. `IPW` RMSE tie, $p = 0.721$).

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
