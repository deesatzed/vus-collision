# Pre-Registered Protocol: `vus-collision` (v0.1.0)

**Working Title:** *Collision-Zone Variant Triage: Budgeted Two-Phase Channel Discovery and Multi-Modality Value-of-Information Acquisition Across Human Deep Mutational Scans, ClinVar, and Detoxification Enzymes*

**Author:** Wayne A. Satz, MD (Department of Emergency Medicine, Lewis Katz School of Medicine at Temple University; `satzwa@temple.edu`; ORCID `0000-0003-3090-3852`)

**Pre-Registration Lock Date:** `2026-12-04` (committed to Git prior to any model fitting or empirical result inspection)

---

## 1. Scientific Questions & Falsifiable Hypotheses

Building on our three-paper Selective Feature Acquisition (SFA) trilogy (`imboreceipt` v2.2.1, `collision-zone-ed` v2.3.1, `DecisionAwareAcquisition` v2.3.2), this study tests four pre-registered hypotheses in computational human genomics — a domain featuring **real marginal compute/assay Stage-2 costs**, **zero clinician-ordering confounding** (exhaustive experimental DMS counterfactuals), **dense multi-family collinearity**, and **biology-driven heteroscedasticity** (`MSA_Neff_L`, structural disorder `pLDDT`, and consequence class predict *which* Stage-2 modality alters posterior risk):

1. **H1 (Stage-A Breslow–Cain Offset Two-Phase Pilots & Twin Elimination):** Across `M = 20–24` multi-modality variant scoring channels containing collinear twins within evolutionary/MSA, protein language model (pLM), and 3D inverse-folding/structure families, a `15%` constrained Neyman pilot with unweighted Breslow–Cain log-odds offsets (`Prop. 4` of Paper 3) + mode-aligned Beta–KL sequential discovery + Holm step-down stopping (`alpha = 0.05`) will:
   - Achieve higher full-training-set top-channel concordance and lower estimation variance than unweighted downsampling or raw IPW;
   - Reduce duplicate-twin budget waste relative to one-shot Global-CMI and marginal permutation; and
   - Maintain empirical null family-wise error rate (`FWER <= 0.05`) under disjoint `50/50` split-pilot confirmation on synthetic and injected-null genomic controls.
2. **H2 (Real-World Pre-Purchase Identifiability — Multi-Modality VOI vs. Threshold Proximity):** Unlike our Paper 3 ED clinical tasks where single-panel VOI was indistinguishable from threshold-proximity querying (`-|p1 - tau*|`), in multi-modality variant triage where `X_base` encodes protein alignment depth (`MSA_Neff_L`), residue sequence context, and structural/consequence features, **Multi-Modality Selective VOI Routing** (choosing per variant among `{Skip, Modality_A [MSA], Modality_B [pLM], Modality_C [3D Structure], Full Panel}` using a calibrated mean-centered logit-dispersion model conditioned on `X_base`) will outperform both:
   - Zero Stage-2 acquisition (`Stage-1` baseline),
   - Universal full-panel acquisition (`Full 100%`) across realistic compute/assay cost schedules (with exact `0.0x–3.0x` break-even fee multipliers reported), and
   - Standalone threshold-proximity querying (`BU-Own` and `BU-All-M`) on gene-grouped held-out proteins whenever modality heteroscedasticity is present (testing directly whether VOI beats proximity or ties it — reported transparently either way!).
3. **H3 (Zero-Circularity DMS vs. ClinVar Clinical Transfer & Supervision Audit):** Contrasting exhaustive wet-lab DMS ground truth (`96` human assays, `329,664` mutations) against `2,525`-gene ClinVar (`62,727` variants) — and explicitly separating **strictly unsupervised channels** (`EVE`, `GEMME`, `ESM1b`, `PoET`, `TranceptEVE_L`, `SIFT`, `Provean`, `LRT`) from **supervised clinical meta-predictors** (`REVEL`, `ClinPred`, `MetaRNN`, `BayesDel`, `VARITY`) — will quantify supervision/circularity inflation, gene-transfer calibration (`CITL`, slope, `ICI`), and skipped-variant action-flip `95%` cluster upper bounds.
4. **H4 (Multi-Scale `DetoxEnz-Atlas` Physics + AlphaGenome Deployment & Live VUS Collision Ledger):** Across `19` human detoxification enzymes (`16,275` MaveDB DMS assays paired with 3D crystal holo-biophysics in `GBA1`, `TPMT`, `VKORC1`; plus `2,347` ClinVar variants with `AlphaGenome AVI` regulatory scores + 3D holo-biophysics + paralog homology flags), threshold-aware multi-modality routing will distinguish pathogenic vs. benign variants across coding and non-coding/splice strata and produce a calibrated **VUS Collision Ledger** across all `1,139` unresolved ClinVar VUS (quantifying which VUS sit in the actionable Collision Zone vs. which can be safely skipped).

---

## 2. Three Empirical Pillars (Zero Shared Leakage, 100% Public / Local Data)

| Pillar | Dataset & Provenance | Scale | Grouping Unit (Zero Leakage) | Stage-1 ($X_{\text{base}}$, Cost = 0) | Stage-2 Channels ($M$, Explicit Compute/Assay Cost Schedule) | Primary Thresholds $\tau^*$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Pillar 1** | **ProteinGym v1.3 Human DMS** (`DMS_ProteinGym_substitutions.zip` + `zero_shot_substitutions_scores.zip`) | `96` human assays (`~80+` unique UniProt proteins), `329,664` wet-lab substitutions | **`UniProt_ID`** (`R = 10` protein-grouped splits, `0%` protein overlap) | AA biochemistry (BLOSUM62, Grantham, hydropathy/volume/charge $\Delta$, Pro/Gly, relative pos, length), `MSA_N_eff`, `MSA_Neff_L`, `MSA_perc_cov`, assay type, fast `Site_Independent` / `ESM2_8M` | `M = 20–24` precomputed channels across **3 physical compute modalities**: (A) MSA/Evolutionary (`EVmutation`, `GEMME`, `EVE_ensemble`, `DeepSequence_ensemble`, `MSA_Transformer_ensemble`, `ESCOTT`), (B) Large pLM (`ESM1b`, `ESM1v_ensemble`, `ESM2_650M`, `ESM2_3B`, `ESM2_15B`, `ESMC-600M`, `xTrimoPGLM-10B-MLM`, `Progen3_3b`), (C) 3D Structure/Inverse-Folding (`ESM-IF1`, `ProteinMPNN`, `MIFST`, `SaProt_650M_AF2`, `ProSST-2048`, `S3F_MSA`, `ESM3`, `RSALOR`, `VenusREM`) + Hybrid (`PoET`, `TranceptEVE_L`) | Primary loss-of-function action thresholds $\tau^* \in \{0.15, 0.25\}$ (plus sensitivity sweep $\{0.10, 0.20, 0.30, 0.50\}$) |
| **Pillar 2** | **ProteinGym v1.3 Clinical Substitutions** (`clinical_ProteinGym_substitutions.zip` + `zero_shot_clinical_substitutions_scores.zip`) | `2,525` human disease genes, `62,727` curated ClinVar P/LP vs. B/LB missense variants | **`protein` (RefSeq/Gene)** (`R = 10` gene-grouped splits, `0%` gene overlap) | AA biochemistry (BLOSUM62, Grantham, charge/volume/hydropathy $\Delta$, Pro/Gly, relative pos, protein length, `MSA_len`, alignment source) | Two explicit tracks: **(2a) Unsupervised-Only (`M = 10`)**: `SIFT`, `SIFT4G`, `Provean`, `LRT`, `PolyPhen2 (HDIV/HVAR)`, `ESM1b`, `GEMME`, `EVE`, `PoET`, `TranceptEVE_L`; **(2b) Full Pool incl. Supervised Meta (`M = 24`)** to audit circularity & twin collinearity | ACMG-aligned thresholds $\tau^* \in \{0.10, 0.20, 0.50\}$ (clinical screening vs. diagnostic confirmation) |
| **Pillar 3** | **`DetoxEnz-Atlas v0.2`** (read-only parquet snapshot at `/Volumes/WS4TB/AF_Enz4Good/detox_enz_atlas/data/parquet_v02/`) | **3A:** `16,275` MaveDB DMS assays (`GBA1`, `TPMT`, `VKORC1`) matched to 3D holo-biophysics; **3B:** `2,347` ClinVar variants (`450` P/LP, `435` B/LB, **`1,139` live VUS**) across `19` detox enzymes | **Position-block / Gene-stratified** (3A: cross-gene & residue-block splits; 3B: gene/locus-grouped CV + out-of-sample scoring of `1,139` VUS) | `gnomAD` `af_global`, `af_popmax`, `nhomalt`, `consequence`, `region_class`, `in_paralog_homology_zone`, AA biochem, `af2_plddt`, `rel_solvent_access`, `structural_role`, gene constraint (`pLI`, `oe_mis`) | **Modality R (Regulatory Foundation):** `AlphaGenome AVI` (`avi_phred`, `quantile_score`, `Splicing`, `RNA-seq`, `DNASE-seq`, `Cactus` across Liver/Brain/Kidney/Blood/Muscle); **Modality S (3D Holo-Biophysics):** `ddg_stability`, `pocket_kabsch_rmsd_ang`, `catalytic_contact_jaccard`, `cofactor_or_substrate_clash`, `af2_plddt_local_delta` | $\tau^* \in \{0.10, 0.20\}$ (pathogenic screening / VUS escalation) |

---

## 3. Pre-Registered Statistical & Governance Standards

- **Zero Leakage:** All imputers, scalers, Platt/isotonic calibrators, Stage-A channel selectors, Stage-B dispersion models, and routing thresholds are fit strictly inside training/calibration folds (`UniProt_ID` / `gene`-grouped).
- **Cluster-Aware Inference:** All `95%` confidence intervals and two-sided Davison–Hinkley permutation/bootstrap `p`-values use `B = 10,000` **gene/protein-cluster bootstraps** (floor $p_{\text{DH}} \le 0.0002$), with **Holm step-down adjustment** across primary task families.
- **Explicit Pre-Registered Reference MCID:** $\Delta \text{NB}_{1000} \ge 1.0/1{,}000$ variants (pre-registered here — NOT post hoc!).
- **Honest Comparators:** Every Stage-B table leads with:
  1. `Stage-1` (zero Stage-2 cost),
  2. `Full 100%` (universal Stage-2 evaluation),
  3. `BU-Own` (standalone threshold-proximity $-|\hat{p}_1 - \tau^*|$ on Global-CMI panel, matched & calibrated $q$),
  4. `BU-All-M` (threshold-proximity with no panel screening),
  5. `Binary-VOI` (single-panel Centered VOI),
  6. `Multi-Modality-VOI` (per-variant modality selection across `{Skip, MSA, pLM, 3D, Full}` — the key methodological extension!).
- **Full Audit Suite:** `0.0x–3.0x` break-even cost-multiplier curves, flexible calibration (`CITL`, slope, `ICI`), skipped-variant action-flip `95%` cluster upper bounds, escalation-only vs. two-sided sensitivity exchange rates, and subgroup/regime heterogeneity audits (e.g., low- vs. high-MSA depth `MSA_Neff_L`, disordered vs. structured `pLDDT`, coding vs. splice/non-coding, paralog homology zone vs. unique sequence!).
- **Reproducibility & Hard-Gate Discipline:** Deterministic seeds (`SEED_MANIFEST.md`), `pytest` unit suite, `ruff` lint = 0, `<1s` checkpoint-to-table verifier script, and full two-pass `preprint-readiness-gate` + `preprint-blind-auditor` prior to any preprint or journal submission.
