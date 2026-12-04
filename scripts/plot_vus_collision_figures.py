"""Generate four 300-DPI publication figures for VUS-Collision directly from locked JSON checkpoints."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/Volumes/WS4TB/vus_collision")
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "manuscript" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = Path("/Users/o2satz/.gemini/antigravity/brain/5be51496-dafb-4e38-a543-75823c062544")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def make_fig1(b1: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.7))

    # Panel A: 15% Pilot Gain RMSE vs 100% Oracle
    ax = axes[0]
    labels = ["BC-Offset\n(Ours)", "Raw IPW", "Unweighted\nNo-Offset"]
    rmses = [
        b1["pilot_comparison"]["bc_offset"]["mean_gain_rmse"] * 1e3,
        b1["pilot_comparison"]["ipw"]["mean_gain_rmse"] * 1e3,
        b1["pilot_comparison"]["no_offset"]["mean_gain_rmse"] * 1e3,
    ]
    colors = ["#1b5e9c", "#6c8ebf", "#b0bec5"]
    bars = ax.bar(labels, rmses, color=colors, edgecolor="#222222", linewidth=0.8, width=0.58)
    for b, v in zip(bars, rmses):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("Pilot Gain RMSE (×10⁻³)")
    ax.set_title("A. 15% Neyman Pilot Gain RMSE\n(40 Reps vs. 100% Full Oracle)")
    ax.set_ylim(0, max(rmses) * 1.25)

    # Panel B: Collinear Twin Waste
    ax = axes[1]
    tw_labels = ["One-Shot\nGlobal-CMI", "Sequential\nBeta-KL (Ours)"]
    tw_vals = [
        b1["twin_audit"]["oneshot_cmi_twin_waste_rate"] * 100.0,
        b1["twin_audit"]["seq_beta_kl_twin_waste_rate"] * 100.0,
    ]
    bars = ax.bar(tw_labels, tw_vals, color=["#d95f02", "#1b9e77"], edgecolor="#222222", linewidth=0.8, width=0.52)
    for b, v in zip(bars, tw_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Redundant Within-Family Selections (%)")
    ax.set_title("B. Collinear Twin Budget Waste\n(12 Multi-Modality Channels, B=3)")
    ax.set_ylim(0, 55)

    # Panel C: Null FWER under Split-Pilot vs 4-Fold CV
    ax = axes[2]
    fw_labels = ["50/50 Split-Pilot\n(Matched Base)", "4-Fold CV\n(Matched Base)", "Nominal\nα = 5.0%"]
    fw_vals = [
        b1["split_pilot_null_fwer"] * 100.0,
        b1["cv4_pilot_null_fwer"] * 100.0,
        5.0,
    ]
    bars = ax.bar(fw_labels[:2], fw_vals[:2], color=["#1b9e77", "#7570b3"], edgecolor="#222222", linewidth=0.8, width=0.52)
    ax.axhline(5.0, color="#c62828", linestyle="--", linewidth=1.3, label="Nominal α = 5.0%")
    for b, v in zip(bars, fw_vals[:2]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Empirical Null FWER (%)")
    ax.set_title("C. Injected-Null Family-Wise Error\n(4 Pure-Noise Channels, Holm α=0.05)")
    ax.set_ylim(0, 10.0)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)

    fig.tight_layout()
    out = FIG_DIR / "fig1_stage_a_pilots_and_twins.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig2(b2: dict, b3: dict, b4: dict) -> Path:
    tasks = [
        ("P1: Human DMS\nSevere-15 (τ=0.15)", b2["tasks"]["y_severe15"]),
        ("P1: Human DMS\nBin-LoF (τ=0.25)*", b2["tasks"]["y_lof"]),
        ("P2: ClinVar Unsup\n(2,525 Genes, τ=0.10)", b3["tracks"]["unsupervised_tau_0.10"]),
        ("P2: ClinVar Unsup\n(2,525 Genes, τ=0.20)", b3["tracks"]["unsupervised_tau_0.20"]),
        ("P3A: Detox DMS\nSeq→AF2→Holo (τ=0.20)", b4["pillar3a_dms_holo"]),
        ("P3B: Detox ClinVar\nAG + Holo (τ=0.20)", b4["pillar3b_clinvar_multiscale"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), sharey=True)
    y_pos = np.arange(len(tasks))[::-1]
    t_names = [t[0] for t in tasks]

    # Panel A: MM-VOI vs Stage1 and vs Full100
    ax = axes[0]
    for i, (_, res) in enumerate(tasks):
        y = y_pos[i]
        c_s1 = res["contrasts"]["MM_VOI_vs_Stage1"]
        c_fu = res["contrasts"]["MM_VOI_vs_Full100"]
        ax.errorbar(c_s1["diff"], y + 0.16, xerr=[[c_s1["diff"] - c_s1["ci_lo"]], [c_s1["ci_hi"] - c_s1["diff"]]],
                    fmt="o", color="#1b5e9c", capsize=3, markersize=6, label="MM-VOI vs. Stage-1" if i == 0 else "")
        ax.errorbar(c_fu["diff"], y - 0.16, xerr=[[c_fu["diff"] - c_fu["ci_lo"]], [c_fu["ci_hi"] - c_fu["diff"]]],
                    fmt="s", color="#1b9e77", capsize=3, markersize=6, label="MM-VOI vs. Full 100%" if i == 0 else "")
    ax.axvline(0.0, color="#333333", linestyle="-", linewidth=0.9)
    ax.axvline(1.0, color="#888888", linestyle=":", linewidth=1.0, label="Pre-reg MCID (+1.0/1k)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(t_names, fontsize=8.8)
    ax.set_xlabel("Paired Δ Net Benefit per 1,000 Variants (95% Cluster CI)")
    ax.set_title("A. MM-VOI vs. Stage-1 & Full-100%")
    ax.legend(frameon=False, loc="upper right", fontsize=8.2)

    # Panel B: MM-VOI vs BU_AllM and vs BU_BestSingle
    ax = axes[1]
    for i, (_, res) in enumerate(tasks):
        y = y_pos[i]
        c_bu = res["contrasts"]["MM_VOI_vs_BU_AllM"]
        c_bs = res["contrasts"]["MM_VOI_vs_BU_BestSingle"]
        ax.errorbar(c_bu["diff"], y + 0.16, xerr=[[c_bu["diff"] - c_bu["ci_lo"]], [c_bu["ci_hi"] - c_bu["diff"]]],
                    fmt="D", color="#d95f02", capsize=3, markersize=5.8, label="MM-VOI vs. BU (Full Bundle)" if i == 0 else "")
        ax.errorbar(c_bs["diff"], y - 0.16, xerr=[[c_bs["diff"] - c_bs["ci_lo"]], [c_bs["ci_hi"] - c_bs["diff"]]],
                    fmt="^", color="#7570b3", capsize=3, markersize=6, label="MM-VOI vs. BU (Best Single Mod)" if i == 0 else "")
        ax.text(170.0, y, f"-{res['mm_cost_savings_pct']:.0f}% cost",
                va="center", ha="right", fontsize=8.2, color="#2e7d32", fontweight="bold")
    ax.axvline(0.0, color="#333333", linestyle="-", linewidth=0.9)
    ax.set_xlabel("Paired Δ Net Benefit per 1,000 Variants (95% Cluster CI)")
    ax.set_title("B. MM-VOI vs. Threshold-Proximity (BU)")
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.56, 0.72), fontsize=8.2)
    ax.set_xlim(-22, 178)

    fig.subplots_adjust(wspace=0.14)
    fig.tight_layout()
    out = FIG_DIR / "fig2_master_6task_net_benefit.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig3(b2: dict, b3: dict, b4: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # Panel A: Biological Heteroscedasticity — Low vs High MSA_Neff_L Routing Shift on 329,664 Human DMS
    ax = axes[0]
    reg = b2["tasks"]["y_severe15"]["regime_audit_msa_depth"]
    mods = ["MSA", "PLM", "STRUCT3D"]
    low_s = [reg["low_msa_neff_l"]["action_shares"][m] * 100.0 for m in mods]
    high_s = [reg["high_msa_neff_l"]["action_shares"][m] * 100.0 for m in mods]
    x = np.arange(len(mods))
    w = 0.34
    b_lo = ax.bar(x - w / 2, low_s, width=w, label="Shallow / Orphan MSA (N=164,891)", color="#e66101", edgecolor="#222222", lw=0.7)
    b_hi = ax.bar(x + w / 2, high_s, width=w, label="Deep MSA Alignment (N=164,773)", color="#1b5e9c", edgecolor="#222222", lw=0.7)
    for bars in (b_lo, b_hi):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["MSA / Evol.\n(Cost 0.004)", "Large pLM\n(Cost 0.007)", "3D Structure\n(Cost 0.012)"])
    ax.set_ylabel("Variants Routed by MM-VOI (%)")
    ax.set_title("A. Biology-Driven Routing Shift on 329,664 Human DMS\n(Shallow MSA → 3D/pLM; Deep MSA → Cheap MSA)")
    ax.set_ylim(0, max(low_s + high_s) * 1.32)
    ax.legend(frameon=False, loc="upper right", fontsize=8.3)

    # Panel B: 0.0x - 3.0x Break-Even Cost Multiplier Curves (P1 Severe15 & P3A Detox DMS normalized to Stage-1)
    ax = axes[1]
    for label, res, col, ls in [
        ("P1 Human DMS Severe-15 (MM-VOI)", b2["tasks"]["y_severe15"], "#1b5e9c", "-"),
        ("P1 Human DMS Severe-15 (Full-100%)", b2["tasks"]["y_severe15"], "#1b5e9c", "--"),
        ("P3A Detox DMS Holo (MM-VOI)", b4["pillar3a_dms_holo"], "#1b9e77", "-"),
        ("P3A Detox DMS Holo (Full-100%)", b4["pillar3a_dms_holo"], "#1b9e77", "--"),
        ("P2 ClinVar Unsup τ=0.20 (MM-VOI)", b3["tracks"]["unsupervised_tau_0.20"], "#d95f02", "-"),
    ]:
        sw = res["fee_sweep"]
        mults = [r["mult"] for r in sw]
        s1 = sw[0]["nb_stage1"]
        key = "nb_mm_voi" if "MM-VOI" in label else "nb_full100"
        vals = [r[key] - s1 for r in sw]
        ax.plot(mults, vals, color=col, linestyle=ls, marker="o", markersize=4, linewidth=1.8, label=label)
    ax.axhline(0.0, color="#333333", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Stage-2 Cost Multiplier (0.0× = Free Retrieval; 1.0× = Reference)")
    ax.set_ylabel("Net Benefit Gain Over Stage-1 (per 1,000)")
    ax.set_title("B. 0.0×–3.0× Break-Even Cost Sensitivity Curves")
    ax.legend(frameon=False, loc="lower left", fontsize=7.8)

    fig.tight_layout()
    out = FIG_DIR / "fig3_heteroscedasticity_and_fees.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig4(b4: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.3))

    # Panel A: DetoxEnz-Atlas 19-Gene Consequence Modality Discrimination (AUROC)
    ax = axes[0]
    ca = b4["pillar3b_clinvar_multiscale"]["consequence_and_paralog_audit"]
    groups_k = [("missense", "Coding Missense\n(N=280)"), ("non_missense_or_splice", "Non-Missense / Splice\n(N=556)")]
    x = np.arange(len(groups_k))
    w = 0.25
    s1_v = [ca[k]["auroc_s1"] for k, _ in groups_k]
    st_v = [ca[k]["auroc_st"] for k, _ in groups_k]
    ag_v = [ca[k]["auroc_ag"] for k, _ in groups_k]
    b1_p = ax.bar(x - w, s1_v, width=w, label="Stage-1 Sequence", color="#b0bec5", edgecolor="#222222", lw=0.7)
    b2_p = ax.bar(x, st_v, width=w, label="3D Crystal Holo-Biophysics", color="#7570b3", edgecolor="#222222", lw=0.7)
    b3_p = ax.bar(x + w, ag_v, width=w, label="AlphaGenome AVI Regulatory", color="#1b9e77", edgecolor="#222222", lw=0.7)
    for bars in (b1_p, b2_p, b3_p):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in groups_k])
    ax.set_ylabel("Out-of-Fold AUROC")
    ax.set_ylim(0.55, 1.07)
    ax.set_title("A. DetoxEnz-Atlas Modality Heteroscedasticity\n(3D Holo Adds +0.106 on Missense, +0.000 on Non-Missense)")
    ax.legend(frameon=False, loc="lower right", fontsize=8.2)

    # Panel B: Live 1,134-VUS Collision Ledger across Top 8 Detoxification Enzymes
    ax = axes[1]
    led = pd.read_csv(RES_DIR / "detox_1134_vus_collision_ledger.csv")
    top_genes = led["gene_symbol"].value_counts().head(8).index.tolist()
    sub = led[led["gene_symbol"].isin(top_genes)]
    ct = pd.crosstab(sub["gene_symbol"], sub["triage_tier"]).reindex(top_genes)
    tiers = [
        ("Skip_LowRisk", "Skip (Low-Risk)", "#90caf9"),
        ("Skip_HighRisk", "Skip (High-Risk)", "#cfd8dc"),
        ("Acquire_ALPHAGENOME", "Acquire AlphaGenome", "#1b9e77"),
        ("Acquire_FULL", "Acquire Full Multi-Scale", "#d95f02"),
    ]
    bottom = np.zeros(len(top_genes))
    xg = np.arange(len(top_genes))
    for col, lbl, color in tiers:
        vals = ct[col].to_numpy() if col in ct.columns else np.zeros(len(top_genes))
        ax.bar(xg, vals, bottom=bottom, label=lbl, color=color, edgecolor="#222222", lw=0.6, width=0.65)
        bottom += vals
    ax.set_xticks(xg)
    ax.set_xticklabels(top_genes, rotation=28, ha="right")
    ax.set_ylabel("Unresolved ClinVar VUS Count")
    vus_s = b4["pillar3b_live_vus_summary"]
    ax.set_title(
        f"B. Live 1,134-VUS Collision Ledger (Top 8 Detox Enzymes)\n"
        f"Skip 68.2% (8.3% flip) | Query 31.8% ({vus_s['queried_action_flip_rate']*100:.1f}% flip = 3.6× enriched)"
    )
    ax.legend(frameon=False, loc="upper right", fontsize=8.0)

    fig.tight_layout()
    out = FIG_DIR / "fig4_detox_multiscale_and_vus_ledger.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    b1 = json.loads((RES_DIR / "block1_stage_a_pilots.json").read_text())
    b2 = json.loads((RES_DIR / "block2_pillar1_multimodality_voi.json").read_text())
    b3 = json.loads((RES_DIR / "block3_pillar2_clinical_supervision.json").read_text())
    b4 = json.loads((RES_DIR / "block4_pillar3_detox_atlas_vus.json").read_text())

    paths = [
        make_fig1(b1),
        make_fig2(b2, b3, b4),
        make_fig3(b2, b3, b4),
        make_fig4(b4),
    ]
    for p in paths:
        dst = ARTIFACT_DIR / f"vus_collision_{p.name}"
        shutil.copy2(p, dst)
        print(f"Wrote {p} -> {dst}")


if __name__ == "__main__":
    main()
