"""Deterministic cohort ingestion for Pillars 1, 2, and 3 (zero leakage, read-only upstream)."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from vus_collision.biochem import extract_aa_biochem_features

ROOT = Path("/Volumes/WS4TB/vus_collision")
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
DETOX_V02 = Path("/Volumes/WS4TB/AF_Enz4Good/detox_enz_atlas/data/parquet_v02")

MUT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")

# Pre-registered Stage-2 multi-modality channels for Pillar 1 (ProteinGym Human DMS)
# Explicitly spans 3 physical compute modalities + intentional within-family collinear twins
PILLAR1_CHANNELS: dict[str, list[str]] = {
    "MSA": [
        "EVmutation",
        "GEMME",
        "EVE_ensemble",
        "DeepSequence_ensemble",
        "MSA_Transformer_ensemble",
        "ESCOTT",
    ],
    "PLM": [
        "ESM1b",
        "ESM1v_ensemble",
        "ESM2_650M",
        "ESM2_3B",
        "ESM2_15B",
        "ESMC-600M",
        "xTrimoPGLM-10B-MLM",
        "Progen3_3b",
    ],
    "STRUCT3D": [
        "ESM-IF1",
        "ProteinMPNN",
        "MIFST",
        "SaProt_650M_AF2",
        "ProSST-2048",
        "ProtSSN_ensemble",
        "S3F_MSA",
        "ESM3",
        "RSALOR",
        "VenusREM",
    ],
    "HYBRID": [
        "PoET",
        "TranceptEVE_L",
    ],
}

PILLAR1_ALL_S2 = [c for cols in PILLAR1_CHANNELS.values() for c in cols]

# Pillar 2 (ProteinGym Clinical) explicit track separation: unsupervised vs supervised meta
PILLAR2_UNSUPERVISED = [
    "SIFT",
    "SIFT4G",
    "Provean",
    "LRT",
    "PolyPhen2 (HDIV)",
    "PolyPhen2 (HVAR)",
    "ESM1b",
    "GEMME",
    "EVE",
    "PoET",
    "TranceptEVE_L",
]
PILLAR2_SUPERVISED_META = [
    "CADD",
    "DANN",
    "FATHMM",
    "LIST-S2",
    "MutationTaster",
    "MutationAssessor",
    "PrimateAI",
    "MutPred",
    "MPC",
    "DEOGEN2",
    "gMVP",
    "VARITY (R)",
    "VARITY (ER)",
    "BayesDel (addAF)",
    "BayesDel (noAF)",
    "REVEL",
    "VEST4",
    "MetaRNN",
    "ClinPred",
]


def _parse_single_mutant(mut_series: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    wt, pos, mut = [], [], []
    for s in mut_series.astype(str).tolist():
        m = MUT_RE.match(s.strip())
        if m:
            wt.append(m.group(1))
            pos.append(int(m.group(2)))
            mut.append(m.group(3))
        else:
            wt.append("")
            pos.append(np.nan)
            mut.append("")
    return pd.Series(wt), pd.Series(pos, dtype="float64"), pd.Series(mut)


def build_pillar1_human_dms() -> dict:
    """Build Pillar 1: 96 Human ProteinGym v1.3 DMS assays (329,664 single mutants)."""
    meta = pd.read_csv(RAW_DIR / "DMS_substitutions.csv")
    hum = meta[meta["taxon"] == "Human"].copy()

    keep_cols = ["mutant", "DMS_score", "DMS_score_bin", "Site_Independent", "ESM2_8M"] + PILLAR1_ALL_S2
    frames = []
    with zipfile.ZipFile(RAW_DIR / "zero_shot_substitutions_scores.zip") as z:
        for _, row in hum.iterrows():
            fn = row["DMS_filename"]
            df = pd.read_csv(z.open(fn), usecols=keep_cols)
            df = df[~df["mutant"].astype(str).str.contains(":")].copy()
            if df.empty:
                continue
            df["DMS_id"] = row["DMS_id"]
            df["UniProt_ID"] = row["UniProt_ID"]
            df["coarse_selection_type"] = row["coarse_selection_type"]
            df["seq_len"] = float(row["seq_len"])
            df["MSA_N_eff"] = float(row["MSA_N_eff"]) if pd.notna(row["MSA_N_eff"]) else np.nan
            df["MSA_Neff_L"] = float(row["MSA_Neff_L"]) if pd.notna(row["MSA_Neff_L"]) else np.nan
            df["MSA_perc_cov"] = float(row["MSA_perc_cov"]) if pd.notna(row["MSA_perc_cov"]) else np.nan
            df["MSA_num_seqs"] = float(row["MSA_num_seqs"]) if pd.notna(row["MSA_num_seqs"]) else np.nan
            df["target_seq"] = str(row["target_seq"])
            # Verified polarity: DMS_score_bin == 1 is WT-like/functional; y_lof == 1 is damaging
            df["y_lof"] = (1 - df["DMS_score_bin"].astype(int)).astype(np.int8)
            # Also compute severe loss-of-function indicator (bottom 15% of assay DMS_score)
            q15 = float(np.nanpercentile(df["DMS_score"].to_numpy(dtype=np.float64), 15.0))
            df["y_severe15"] = (df["DMS_score"].to_numpy(dtype=np.float64) <= q15).astype(np.int8)
            frames.append(df)

    full = pd.concat(frames, ignore_index=True)
    wt, pos, mut = _parse_single_mutant(full["mutant"])
    biochem = extract_aa_biochem_features(wt, mut, pos, full["seq_len"], full["target_seq"])

    full["wt_aa"] = wt.to_numpy()
    full["pos"] = pos.to_numpy(dtype=np.float32)
    full["mut_aa"] = mut.to_numpy()
    full = full.drop(columns=["target_seq"])

    # Stage-1 cheap context features
    full["s1_log_msa_neff"] = np.log1p(np.maximum(full["MSA_N_eff"].fillna(0.0), 0.0)).astype(np.float32)
    full["s1_msa_neff_l"] = full["MSA_Neff_L"].astype(np.float32)
    full["s1_msa_perc_cov"] = full["MSA_perc_cov"].astype(np.float32)
    full["s1_log_msa_seqs"] = np.log1p(np.maximum(full["MSA_num_seqs"].fillna(0.0), 0.0)).astype(np.float32)
    full["s1_site_indep"] = full["Site_Independent"].astype(np.float32)
    full["s1_esm2_8m"] = full["ESM2_8M"].astype(np.float32)
    for st in ["OrganismalFitness", "Stability", "Activity", "Expression", "Binding"]:
        full[f"s1_assay_{st.lower()}"] = (full["coarse_selection_type"] == st).astype(np.float32)

    # Cast Stage-2 numeric columns to float32 for speed & compact storage
    for col in PILLAR1_ALL_S2:
        full[col] = pd.to_numeric(full[col], errors="coerce").astype(np.float32)

    out_df = pd.concat([full, biochem], axis=1)
    out_path = PROC_DIR / "pillar1_proteingym_human_dms.parquet"
    out_df.to_parquet(out_path, index=False)
    return {
        "path": str(out_path),
        "rows": len(out_df),
        "assays": int(out_df["DMS_id"].nunique()),
        "uniprot_genes": int(out_df["UniProt_ID"].nunique()),
        "y_lof_rate": float(out_df["y_lof"].mean()),
        "y_severe15_rate": float(out_df["y_severe15"].mean()),
    }


def build_pillar2_clinical() -> dict:
    """Build Pillar 2: 2,525 Human Disease Genes, 62,727 Curated Clinical Missense Variants."""
    meta = pd.read_csv(RAW_DIR / "clinical_substitutions.csv")
    meta_map = meta.set_index("DMS_id").to_dict(orient="index")

    frames = []
    with zipfile.ZipFile(RAW_DIR / "zero_shot_clinical_substitutions_scores.zip") as z:
        for fn in sorted(z.namelist()):
            if not fn.endswith(".csv"):
                continue
            df = pd.read_csv(z.open(fn))
            if df.empty:
                continue
            pid = str(df["protein"].iloc[0])
            m = meta_map.get(pid, {})
            df["seq_len"] = float(m.get("file_length", np.nan))
            df["MSA_len"] = float(m.get("MSA_len", np.nan))
            df["alignment_source"] = str(m.get("alignment_source", "Unknown"))
            df["y_pathogenic"] = (df["DMS_bin_score"].astype(str) == "Pathogenic").astype(np.int8)
            keep = (
                ["protein", "mutant", "protein_sequence", "y_pathogenic", "seq_len", "MSA_len", "alignment_source"]
                + PILLAR2_UNSUPERVISED
                + PILLAR2_SUPERVISED_META
            )
            frames.append(df[[c for c in keep if c in df.columns]])

    full = pd.concat(frames, ignore_index=True)
    wt, pos, mut = _parse_single_mutant(full["mutant"])
    biochem = extract_aa_biochem_features(wt, mut, pos, full["seq_len"], full["protein_sequence"])
    full["wt_aa"] = wt.to_numpy()
    full["pos"] = pos.to_numpy(dtype=np.float32)
    full["mut_aa"] = mut.to_numpy()
    full = full.drop(columns=["protein_sequence"])
    full["s1_msa_cov_frac"] = np.where(
        full["seq_len"] > 0, np.clip(full["MSA_len"] / full["seq_len"], 0.0, 1.0), np.nan
    ).astype(np.float32)
    full["s1_align_invitae"] = (full["alignment_source"] == "Invitae").astype(np.float32)

    for col in PILLAR2_UNSUPERVISED + PILLAR2_SUPERVISED_META:
        if col in full.columns:
            full[col] = pd.to_numeric(full[col], errors="coerce").astype(np.float32)

    out_df = pd.concat([full, biochem], axis=1)
    out_path = PROC_DIR / "pillar2_proteingym_clinical.parquet"
    out_df.to_parquet(out_path, index=False)
    return {
        "path": str(out_path),
        "rows": len(out_df),
        "genes": int(out_df["protein"].nunique()),
        "y_pathogenic_rate": float(out_df["y_pathogenic"].mean()),
    }


def build_pillar3_detox_atlas() -> dict:
    """Build Pillar 3A (MaveDB DMS + 3D Holo-Biophysics) and 3B (19-Enzyme ClinVar + VUS)."""
    con = duckdb.connect()
    p = str(DETOX_V02)

    # Pillar 3A: MaveDB experimental DMS assays joined to 3D crystal holo-biophysics + residue map
    df_3a = con.execute(f"""
        WITH dms_agg AS (
            SELECT
                gene_symbol,
                mutation_str,
                ANY_VALUE(variant_id) AS variant_id,
                AVG(dms_activity_score) AS dms_activity_score,
                AVG(dms_abundance_score) AS dms_abundance_score
            FROM read_parquet('{p}/2_experimental_truth.parquet')
            WHERE source_db = 'MaveDB' AND mutation_str IS NOT NULL
            GROUP BY gene_symbol, mutation_str
        ),
        st_agg AS (
            SELECT
                gene_symbol,
                mutation_str,
                AVG(ddg_stability) AS s2_ddg_stability,
                AVG(pocket_kabsch_rmsd_ang) AS s2_pocket_rmsd,
                AVG(catalytic_contact_jaccard) AS s2_cat_jaccard,
                MAX(CAST(cofactor_or_substrate_clash AS DOUBLE)) AS s2_cofactor_clash,
                AVG(af2_plddt_local_delta) AS s2_plddt_local_delta
            FROM read_parquet('{p}/4_struct_variant_scores.parquet')
            WHERE model_backend = 'crystal_holo_biophysics'
            GROUP BY gene_symbol, mutation_str
        )
        SELECT
            d.gene_symbol,
            d.mutation_str,
            d.variant_id,
            d.dms_activity_score,
            d.dms_abundance_score,
            s.s2_ddg_stability,
            s.s2_pocket_rmsd,
            s.s2_cat_jaccard,
            s.s2_cofactor_clash,
            s.s2_plddt_local_delta,
            gc.pli AS s1_gene_pli,
            gc.oe_mis AS s1_gene_oe_mis,
            gc.oe_lof AS s1_gene_oe_lof
        FROM dms_agg d
        INNER JOIN st_agg s USING (gene_symbol, mutation_str)
        LEFT JOIN read_parquet('{p}/1_gene_constraints.parquet') gc USING (gene_symbol)
    """).fetchdf()

    wt, pos, mut = _parse_single_mutant(df_3a["mutation_str"])
    df_3a["wt_aa"] = wt.to_numpy()
    df_3a["seq_pos"] = pos.to_numpy()
    df_3a["mut_aa"] = mut.to_numpy()

    # Join residue-level Stage-1 structural context (af2_plddt, rel_solvent_access, structural_role)
    rmap = con.execute(f"""
        SELECT gene_symbol, CAST(seq_pos AS DOUBLE) AS seq_pos,
               AVG(af2_plddt) AS s1_af2_plddt,
               AVG(rel_solvent_access) AS s1_rel_sasa,
               AVG(ca_superposed_dist_ang) AS s1_ca_dist,
               MAX(CAST(in_cleaved_signal_or_transit AS DOUBLE)) AS s1_in_signal_peptide,
               ANY_VALUE(structural_role) AS structural_role,
               MAX(seq_pos) OVER (PARTITION BY gene_symbol) AS seq_len
        FROM read_parquet('{p}/0_residue_map.parquet')
        GROUP BY gene_symbol, seq_pos
    """).fetchdf()
    # Fix seq_len per gene properly
    gene_lens = con.execute(f"""
        SELECT gene_symbol, MAX(seq_pos) AS seq_len
        FROM read_parquet('{p}/0_residue_map.parquet')
        GROUP BY gene_symbol
    """).fetchdf()
    rmap = rmap.drop(columns=["seq_len"]).merge(gene_lens, on="gene_symbol", how="left")
    df_3a = df_3a.merge(rmap, on=["gene_symbol", "seq_pos"], how="left")

    biochem_3a = extract_aa_biochem_features(
        df_3a["wt_aa"], df_3a["mut_aa"], df_3a["seq_pos"], df_3a["seq_len"].fillna(400.0)
    )
    # Primary DMS phenotype per gene: GBA1 -> activity, TPMT -> abundance, VKORC1 -> abundance (or activity)
    df_3a["dms_primary_score"] = np.where(
        df_3a["dms_activity_score"].notna(),
        df_3a["dms_activity_score"],
        df_3a["dms_abundance_score"],
    )
    # Loss-of-function target: bottom 20% of empirical DMS distribution per gene (low score = damaging)
    y_lof = np.zeros(len(df_3a), dtype=np.int8)
    for idx in df_3a.groupby("gene_symbol").groups.values():
        vals = df_3a.loc[idx, "dms_primary_score"].to_numpy(dtype=np.float64)
        q20 = float(np.nanpercentile(vals, 20.0))
        y_lof[idx] = (vals <= q20).astype(np.int8)
    df_3a["y_dms_lof20"] = y_lof
    for role in ["catalytic_pocket", "core", "surface", "interface", "loop"]:
        df_3a[f"s1_role_{role}"] = (
            df_3a["structural_role"].fillna("").str.lower().str.contains(role.split("_")[0]).astype(np.float32)
        )
    df_3a = pd.concat([df_3a, biochem_3a], axis=1)
    out_3a = PROC_DIR / "pillar3a_detox_dms_struct.parquet"
    df_3a.to_parquet(out_3a, index=False)

    # Pillar 3B: All 19-enzyme ClinVar variants (definite P/LP, B/LB, and live VUS) with AlphaGenome + 3D Biophysics
    df_3b = con.execute(f"""
        WITH cv AS (
            SELECT
                variant_id,
                gene_symbol,
                ANY_VALUE(mutation_str) AS mutation_str,
                ANY_VALUE(clinvar_sig) AS clinvar_sig,
                MAX(review_stars) AS review_stars
            FROM read_parquet('{p}/2_experimental_truth.parquet')
            WHERE source_db = 'ClinVar' AND variant_id IS NOT NULL
            GROUP BY variant_id, gene_symbol
        ),
        ag_piv AS (
            SELECT
                variant_id,
                MAX(CASE WHEN scorer_or_track = 'AVI_COMPOSITE' THEN avi_phred END) AS s2_ag_avi_phred,
                MAX(CASE WHEN scorer_or_track = 'AVI_COMPOSITE' THEN quantile_score END) AS s2_ag_quantile,
                MAX(CASE WHEN scorer_or_track = 'AVI_COMPOSITE' THEN raw_score END) AS s2_ag_raw,
                MAX(CASE WHEN top_modality = 'Splicing' THEN avi_phred END) AS s2_ag_splicing_phred,
                MAX(CASE WHEN top_modality = 'Cactus' THEN avi_phred END) AS s2_ag_cactus_phred,
                MAX(CASE WHEN top_modality = 'RNA-seq' THEN ABS(raw_score) END) AS s2_ag_rnaseq_abs,
                MAX(CASE WHEN top_modality = 'DNASE-seq' THEN ABS(raw_score) END) AS s2_ag_dnase_abs,
                MAX(CASE WHEN scorer_or_track LIKE '%Liver%' THEN ABS(raw_score) END) AS s2_ag_liver_abs,
                MAX(CASE WHEN scorer_or_track LIKE '%Brain%' THEN ABS(raw_score) END) AS s2_ag_brain_abs,
                MAX(CASE WHEN scorer_or_track LIKE '%Kidney%' THEN ABS(raw_score) END) AS s2_ag_kidney_abs,
                COUNT(*) AS s2_ag_n_tracks
            FROM read_parquet('{p}/3_ag_variant_scores.parquet')
            GROUP BY variant_id
        ),
        st_vid AS (
            SELECT
                variant_id,
                AVG(ddg_stability) AS s2_ddg_stability,
                AVG(pocket_kabsch_rmsd_ang) AS s2_pocket_rmsd,
                AVG(catalytic_contact_jaccard) AS s2_cat_jaccard,
                MAX(CAST(cofactor_or_substrate_clash AS DOUBLE)) AS s2_cofactor_clash,
                AVG(af2_plddt_local_delta) AS s2_plddt_local_delta
            FROM read_parquet('{p}/4_struct_variant_scores.parquet')
            WHERE variant_id IS NOT NULL AND model_backend = 'crystal_holo_biophysics'
            GROUP BY variant_id
        ),
        v_all AS (
            SELECT * FROM read_parquet('{p}/1_variants.parquet')
            UNION ALL
            SELECT * FROM read_parquet('{p}/2_clinical_only_variants.parquet')
        ),
        v_dedup AS (
            SELECT
                variant_id,
                ANY_VALUE(gene_symbol) AS v_gene,
                MAX(af_global) AS s1_af_global,
                MAX(af_popmax) AS s1_af_popmax,
                MAX(CAST(nhomalt AS DOUBLE)) AS s1_nhomalt,
                MAX(CAST(in_paralog_homology_zone AS DOUBLE)) AS s1_in_paralog_zone,
                ANY_VALUE(consequence) AS consequence,
                ANY_VALUE(region_class) AS region_class,
                AVG(seq_pos) AS seq_pos,
                ANY_VALUE(wt_aa) AS wt_aa,
                ANY_VALUE(alt_aa) AS mut_aa
            FROM v_all
            GROUP BY variant_id
        )
        SELECT
            cv.variant_id,
            cv.gene_symbol,
            cv.mutation_str,
            cv.clinvar_sig,
            cv.review_stars,
            v.s1_af_global,
            v.s1_af_popmax,
            v.s1_nhomalt,
            v.s1_in_paralog_zone,
            v.consequence,
            v.region_class,
            v.seq_pos,
            v.wt_aa,
            v.mut_aa,
            gc.pli AS s1_gene_pli,
            gc.oe_mis AS s1_gene_oe_mis,
            gc.oe_lof AS s1_gene_oe_lof,
            ag.s2_ag_avi_phred,
            ag.s2_ag_quantile,
            ag.s2_ag_raw,
            ag.s2_ag_splicing_phred,
            ag.s2_ag_cactus_phred,
            ag.s2_ag_rnaseq_abs,
            ag.s2_ag_dnase_abs,
            ag.s2_ag_liver_abs,
            ag.s2_ag_brain_abs,
            ag.s2_ag_kidney_abs,
            st.s2_ddg_stability,
            st.s2_pocket_rmsd,
            st.s2_cat_jaccard,
            st.s2_cofactor_clash,
            st.s2_plddt_local_delta
        FROM cv
        LEFT JOIN v_dedup v USING (variant_id)
        LEFT JOIN read_parquet('{p}/1_gene_constraints.parquet') gc ON cv.gene_symbol = gc.gene_symbol
        LEFT JOIN ag_piv ag USING (variant_id)
        LEFT JOIN st_vid st USING (variant_id)
    """).fetchdf()

    df_3b = df_3b.merge(rmap, on=["gene_symbol", "seq_pos"], how="left")
    # Clean clinical label class
    sig = df_3b["clinvar_sig"].fillna("").str.lower()
    is_path = sig.str.contains("pathogenic") & ~sig.str.contains("conflicting")
    is_ben = sig.str.contains("benign") & ~sig.str.contains("conflicting")
    is_vus = sig.str.contains("uncertain")
    df_3b["label_group"] = np.select(
        [is_path, is_ben, is_vus], ["Pathogenic", "Benign", "VUS"], default="Other"
    )
    df_3b["y_pathogenic"] = np.where(is_path, 1.0, np.where(is_ben, 0.0, np.nan))
    df_3b["s1_log10_af_popmax"] = np.log10(df_3b["s1_af_popmax"].fillna(0.0) + 1e-7).astype(np.float32)
    df_3b["s1_af_absent"] = (df_3b["s1_af_global"].isna() | (df_3b["s1_af_global"] == 0)).astype(np.float32)
    cons = df_3b["consequence"].fillna("").str.lower()
    df_3b["s1_is_missense"] = cons.str.contains("missense").astype(np.float32)
    df_3b["s1_is_splice"] = cons.str.contains("splice").astype(np.float32)
    df_3b["s1_is_lof_cons"] = cons.str.contains("stop|frame|start_lost").astype(np.float32)
    df_3b["s1_is_synon"] = cons.str.contains("synonymous").astype(np.float32)

    biochem_3b = extract_aa_biochem_features(
        df_3b["wt_aa"], df_3b["mut_aa"], df_3b["seq_pos"], df_3b["seq_len"].fillna(400.0)
    )
    df_3b = pd.concat([df_3b, biochem_3b], axis=1)
    out_3b = PROC_DIR / "pillar3b_detox_clinvar_vus.parquet"
    df_3b.to_parquet(out_3b, index=False)

    return {
        "pillar3a": {
            "path": str(out_3a),
            "rows": len(df_3a),
            "genes": df_3a["gene_symbol"].value_counts().to_dict(),
            "y_dms_lof20_rate": float(df_3a["y_dms_lof20"].mean()),
        },
        "pillar3b": {
            "path": str(out_3b),
            "rows": len(df_3b),
            "genes": int(df_3b["gene_symbol"].nunique()),
            "label_counts": df_3b["label_group"].value_counts().to_dict(),
            "has_ag_frac": float(df_3b["s2_ag_avi_phred"].notna().mean()),
            "has_struct_frac": float(df_3b["s2_ddg_stability"].notna().mean()),
        },
    }


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "pillar1": build_pillar1_human_dms(),
        "pillar2": build_pillar2_clinical(),
        "pillar3": build_pillar3_detox_atlas(),
    }
    manifest_path = ROOT / "results" / "cohort_ingestion_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
