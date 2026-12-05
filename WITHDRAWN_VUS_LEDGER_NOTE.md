# Notice of Withdrawn Exploratory VUS Ledgers (R6 / F1 Audit)

The exploratory detoxification ClinVar VUS ledger CSVs generated during early development (`results/detox_1134_vus_collision_ledger.csv` in `v0.1.0` and `results_v2/detox_missense_vus_acmg10_ledger.csv` in `v0.2.0`) have been **permanently removed** from this repository.

## Reason for Withdrawal
As documented in Section 4.5 and Appendix C of the manuscript (`results_v3/pillar3_v3.json`, `f1_detox_clinvar_cautionary_audit`), the `N = 267` hard-missense detoxification ClinVar training cohort exhibits severe gene-level label imbalance:
- *GBA1* accounts for `181/204` (`88.7%`) of all Pathogenic variants (`98.4%` Pathogenic, only 3 Benign).
- `11/18` genes contain zero Pathogenic variants (`100%` Benign).
- A gene-identity-only baseline achieves `AUROC = 0.931` under 25-aa residue-block CV, and strict gene-grouped 5-fold CV collapses (`AUROC = 0.433–0.473`).
- `AlphaGenome Atlas 2.0 AVI_COMPOSITE` integrates `AlphaMissense`, which used ClinVar variants during model selection / hyperparameter optimization.

Accordingly, no supervised detoxification ClinVar triage model or live VUS ledger is endorsed, distributed, or used in `v0.3.0+` / `v0.4.0-draft`.
