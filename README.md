# VUS-Collision: Collision-Zone Variant Triage (`v0.2.0-draft`, Unsealed)

Standalone research repository for **Collision-Zone Variant Triage: Budgeted Two-Phase Channel Discovery and Multi-Modality Value-of-Information Acquisition Across Human Deep Mutational Scans, ClinVar, and Detoxification Enzymes**.

> **Status:** Unsealed Review Draft (`v0.2.0-draft`) prepared for external peer review prior to preprint sealing. All results are retrospective and *in silico*; not cleared for clinical patient care.

## Author
- **Wayne A. Satz, MD** (`satzwa@temple.edu`, ORCID: `0000-0003-3090-3852`)
- Department of Emergency Medicine, Lewis Katz School of Medicine at Temple University, Philadelphia, PA 19140, USA

## Repository Structure
- `PLAN.md` — Pre-registered experimental protocol and evaluation plan.
- `src/vus_collision/`
  - `biochem.py` — Pure-sequence physicochemical feature extraction (BLOSUM62, Grantham, Kyte–Doolittle, volume, charge, 11-aa sequence windows).
  - `ingest.py` — Deterministic ingestion for Pillars 1, 2, 3A, and 3B (410,913 total variant rows).
  - `core_sfa.py` — Exact mode-aligned Beta proper score, Boltzmann KL gate, Neyman water-filling, Breslow–Cain offset boosting, coherent 7-point Gauss–Hermite Multi-Modality VOI, regularized Platt calibration, importance-weighted calibration metrics, $B=10{,}000$ cluster ratio bootstrap, Holm adjustment, and conservative skipped-variant flip upper bounds.
- `scripts/`
  - `run_stage_a_pilots.py` — 40-replication Stage-A two-phase pilot benchmark & collinear twin audit (`results/block1_stage_a_pilots.json`).
  - `run_vus_collision_v2_nested.py` — Hardened `v0.2.0` strictly nested gene/block-grouped CV benchmark suite (`results_v2/`).
  - `verify_vus_collision_tables.py` — Deterministic `<1s` verifier enforcing 41 checkpoint-to-table invariants.
  - `plot_vus_collision_figures.py` — Publication 300-DPI figure generator (`manuscript/figures/fig1`–`fig4`).
- `tests/test_core_sfa.py` — Unit tests for proper scoring, coherence, dispersion, calibration, and bootstrap routines.
- `manuscript/` — LaTeX source (`main.tex`), verified bibliography (`references.bib`), figures (`figures/`), and compiled unsealed review-draft PDF (`main.pdf`).
- `SEED_MANIFEST.md` — Complete seed and environment lock manifest.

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

## License & Provenance
Completely disjoint from companion Selective Feature Acquisition clinical preprints (zero overlapping cohorts). All upstream genomics datasets (ProteinGym v1.3, ClinVar, MaveDB, AlphaFold DB, gnomAD v4, AlphaGenome Atlas) are public and de-identified.
