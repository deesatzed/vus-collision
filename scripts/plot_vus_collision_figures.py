"""Generate four 300-DPI publication figures for VUS-Collision v0.2.0 (strictly nested CV checkpoints)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/Volumes/WS4TB/vus_collision")
RES_V1 = ROOT / "results"
RES_V2 = ROOT / "results_v2"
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

    ax = axes[0]
    labels = ["BC-Offset\n(Ours)", "Raw IPW", "Unweighted\nNo-Offset"]
    rmses = [
        b1["pilot_comparison"]["bc_offset"]["mean_gain_rmse"] * 1e3,
        b1["pilot_comparison"]["ipw"]["mean_gain_rmse"] * 1e3,
        b1["pilot_comparison"]["no_offset"]["mean_gain_rmse"] * 1e3,
    ]
    bars = ax.bar(labels, rmses, color=["#1b5e9c", "#6c8ebf", "#b0bec5"], edgecolor="#222222", lw=0.8, width=0.58)
    for b, v in zip(bars, rmses):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("Pilot Gain RMSE (×10⁻³)")
    ax.set_title("A. 15% Neyman Pilot Gain RMSE\n(40 Reps vs. 100% Full Oracle)")
    ax.set_ylim(0, max(rmses) * 1.25)

    ax = axes[1]
    tw_vals = [
        b1["twin_audit"]["oneshot_cmi_twin_waste_rate"] * 100.0,
        b1["twin_audit"]["seq_beta_kl_twin_waste_rate"] * 100.0,
    ]
    bars = ax.bar(["One-Shot\nGlobal-CMI", "Sequential\nBeta-KL (Ours)"], tw_vals,
                  color=["#d95f02", "#1b9e77"], edgecolor="#222222", lw=0.8, width=0.52)
    for b, v in zip(bars, tw_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Redundant Within-Family Selections (%)")
    ax.set_title("B. Collinear Twin Budget Waste\n(12 Multi-Modality Channels, B=3)")
    ax.set_ylim(0, 55)

    ax = axes[2]
    fw_vals = [b1["split_pilot_null_fwer"] * 100.0, b1["cv4_pilot_null_fwer"] * 100.0]
    bars = ax.bar(["50/50 Split-Pilot\n(Matched Base)", "4-Fold CV\n(Matched Base)"], fw_vals,
                  color=["#1b9e77", "#7570b3"], edgecolor="#222222", lw=0.8, width=0.52)
    ax.axhline(5.0, color="#c62828", linestyle="--", lw=1.3, label="Nominal α = 5.0%")
    for b, v in zip(bars, fw_vals):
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


def make_fig2(p1: dict, p2: dict, p3: dict) -> Path:
    tasks = [
        ("P1: Human DMS Severe-15\n(CPU S1, 329k, τ=0.15)", p1["tasks"]["y_severe15_cpu_s1"]),
        ("P1: Human DMS Severe-15\n(Zero-MSA S1, τ=0.15)", p1["tasks"]["y_severe15_zero_msa_s1"]),
        ("P2: ClinVar 0% NaN Unsup\n(2,525 Genes, π₀=0.10)", p2["tracks"]["zero_nan_unsup_acmg10_tau0.10"]),
        ("P2: ClinVar All Unsup\n(2,525 Genes, π₀=0.10)", p2["tracks"]["all_unsup_acmg10_tau0.10"]),
        ("P3A: Detox DMS Holo\n(16k MaveDB, τ=0.20)", p3["pillar3a_dms_holo"]),
        ("P3B: Detox Hard Missense\n(0% NaN, π₀=0.10)", p3["pillar3b_hard_missense_acmg10"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7), sharey=True)
    y_pos = np.arange(len(tasks))[::-1]

    ax = axes[0]
    for i, (_, res) in enumerate(tasks):
        y = y_pos[i]
        c_s1 = res["contrasts"]["MM_VOI_vs_Stage1"]
        c_fu = res["contrasts"]["MM_VOI_vs_Full100"]
        ax.errorbar(c_s1["diff"], y + 0.16, xerr=[[c_s1["diff"] - c_s1["ci_lo"]], [c_s1["ci_hi"] - c_s1["diff"]]],
                    fmt="o", color="#1b5e9c", capsize=3, markersize=6, label="MM-VOI vs. Stage-1 (all p_Holm=0.0012)" if i == 0 else "")
        ax.errorbar(c_fu["diff"], y - 0.16, xerr=[[c_fu["diff"] - c_fu["ci_lo"]], [c_fu["ci_hi"] - c_fu["diff"]]],
                    fmt="s", color="#1b9e77", capsize=3, markersize=6, label="MM-VOI vs. Full 100% (all p_Holm=0.0012)" if i == 0 else "")
    ax.axvline(0.0, color="#333333", linestyle="-", lw=0.9)
    ax.axvline(1.0, color="#888888", linestyle=":", lw=1.0, label="Pre-reg MCID (+1.0/1k)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([t[0] for t in tasks], fontsize=8.6)
    ax.set_xlabel("Paired Δ Net Benefit per 1,000 Variants (95% Cluster CI)")
    ax.set_title("A. Strictly Nested MM-VOI vs. Stage-1 & Full-100%")
    ax.legend(frameon=False, loc="upper right", fontsize=7.9)
    ax.set_xlim(-4, 64)

    ax = axes[1]
    for i, (_, res) in enumerate(tasks):
        y = y_pos[i]
        c_bu = res["contrasts"]["MM_VOI_vs_BU_AllM"]
        c_bs = res["contrasts"]["MM_VOI_vs_BU_BestSingle"]
        ax.errorbar(c_bu["diff"], y + 0.16, xerr=[[c_bu["diff"] - c_bu["ci_lo"]], [c_bu["ci_hi"] - c_bu["diff"]]],
                    fmt="D", color="#d95f02", capsize=3, markersize=5.8, label="MM-VOI vs. BU Full Bundle (6/6 p_Holm=0.0012)" if i == 0 else "")
        ax.errorbar(c_bs["diff"], y - 0.16, xerr=[[c_bs["diff"] - c_bs["ci_lo"]], [c_bs["ci_hi"] - c_bs["diff"]]],
                    fmt="^", color="#7570b3", capsize=3, markersize=6, label="MM-VOI vs. BU Best Single Mod" if i == 0 else "")
        ax.text(39.0, y, f"-{res['mm_cost_savings_pct']:.0f}% cost",
                va="center", ha="right", fontsize=8.3, color="#2e7d32", fontweight="bold")
    ax.axvline(0.0, color="#333333", linestyle="-", lw=0.9)
    ax.set_xlabel("Paired Δ Net Benefit per 1,000 Variants (95% Cluster CI)")
    ax.set_title("B. Strictly Nested MM-VOI vs. Threshold-Proximity (BU)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, 0.99), fontsize=7.9)
    ax.set_xlim(-9, 43)

    fig.tight_layout()
    out = FIG_DIR / "fig2_master_6task_net_benefit.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig3(p1: dict, p2: dict, p3: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))

    ax = axes[0]
    reg = p1["tasks"]["y_severe15_cpu_s1"]["regime_audit_msa_depth"]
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
    ax.set_title("A. Biology-Driven Routing Shift on 329,664 Human DMS\n(Strictly Nested Out-of-Protein CV)")
    ax.set_ylim(0, max(low_s + high_s) * 1.32)
    ax.legend(frameon=False, loc="upper right", fontsize=8.3)

    ax = axes[1]
    for label, res, col, ls in [
        ("P1 Human DMS Severe-15 (MM-VOI)", p1["tasks"]["y_severe15_cpu_s1"], "#1b5e9c", "-"),
        ("P1 Human DMS Severe-15 (Full-100%)", p1["tasks"]["y_severe15_cpu_s1"], "#1b5e9c", "--"),
        ("P2 ClinVar 0% NaN ACMG10 (MM-VOI)", p2["tracks"]["zero_nan_unsup_acmg10_tau0.10"], "#d95f02", "-"),
        ("P2 ClinVar 0% NaN ACMG10 (Full-100%)", p2["tracks"]["zero_nan_unsup_acmg10_tau0.10"], "#d95f02", "--"),
        ("P3A Detox DMS Holo (MM-VOI)", p3["pillar3a_dms_holo"], "#1b9e77", "-"),
    ]:
        sw = res["fee_sweep"]
        mults = [r["mult"] for r in sw]
        s1 = sw[0]["nb_stage1"]
        key = "nb_mm_voi" if "MM-VOI" in label else "nb_full100"
        vals = [r[key] - s1 for r in sw]
        ax.plot(mults, vals, color=col, linestyle=ls, marker="o", markersize=4, lw=1.8, label=label)
    ax.axhline(0.0, color="#333333", linestyle=":", lw=1.0)
    ax.set_xlabel("Stage-2 Cost Multiplier (0.0× = Free Retrieval; 1.0× = Reference)")
    ax.set_ylabel("Net Benefit Gain Over Stage-1 (per 1,000)")
    ax.set_title("B. 0.0×–3.0× Break-Even Cost Sensitivity Curves")
    ax.legend(frameon=False, loc="lower left", fontsize=7.6)

    fig.tight_layout()
    out = FIG_DIR / "fig3_heteroscedasticity_and_fees.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig4(p2: dict, p3: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.3))

    # Panel A: ClinVar Supervision Inflation + Detox Hard Missense Calibration/Discrimination
    ax = axes[0]
    sup = p2["supervision_inflation"]
    r3b = p3["pillar3b_hard_missense_acmg10"]["calibration"]
    cats = ["P2 ClinVar\n(2,525 Genes)", "P3B Detox Hard Missense\n(0% NaN, 19 Enzymes)"]
    x = np.arange(len(cats))
    w = 0.25
    v_s1 = [p2["tracks"]["zero_nan_unsup_acmg10_tau0.10"]["calibration"]["Stage1"]["auroc"], r3b["Stage1"]["auroc"]]
    v_un = [sup["auroc_unsup"], r3b["Full100"]["auroc"]]
    v_mm = [p2["tracks"]["zero_nan_unsup_acmg10_tau0.10"]["calibration"]["MM_VOI"]["auroc"], r3b["MM_VOI"]["auroc"]]
    b1 = ax.bar(x - w, v_s1, width=w, label="Stage-1 Sequence Only", color="#b0bec5", edgecolor="#222222", lw=0.7)
    b2 = ax.bar(x, v_mm, width=w, label="MM-VOI Selective Routing", color="#1b9e77", edgecolor="#222222", lw=0.7)
    b3 = ax.bar(x + w, v_un, width=w, label="Full Multi-Scale (100% Cost)", color="#1b5e9c", edgecolor="#222222", lw=0.7)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.axhline(sup["auroc_sup_meta"], color="#d95f02", linestyle="--", lw=1.2,
               label=f"ClinVar Supervised Meta ({sup['auroc_sup_meta']:.3f}; +{sup['auroc_supervision_gap']:.3f} gap)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Out-of-Fold AUROC (Strictly Nested)")
    ax.set_ylim(0.55, 1.15)
    ax.set_title("A. Unsupervised Multi-Scale Lift & Supervision Gap")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.3)

    # Panel B: Live 1,002 Complete Detox Missense VUS Posterior Risk & Classification Flip Rate (ACMG pi_0=0.10)
    ax = axes[1]
    led = pd.read_csv(RES_V2 / "detox_missense_vus_acmg10_ledger.csv")
    top_genes = led["gene_symbol"].value_counts().head(8).index.tolist()
    sub = led[led["gene_symbol"].isin(top_genes)]
    g_stats = sub.groupby("gene_symbol").agg(
        n_vus=("variant_id", "count"),
        n_flip10=("flip_tau_0.10", "sum"),
        n_stay10=("flip_tau_0.10", lambda s: int((s == 0).sum())),
    ).reindex(top_genes)
    xg = np.arange(len(top_genes))
    ax.bar(xg, g_stats["n_stay10"], label="Unchanged at τ*=0.10", color="#cfd8dc", edgecolor="#222222", lw=0.7, width=0.65)
    ax.bar(xg, g_stats["n_flip10"], bottom=g_stats["n_stay10"], label="Classification Flipped by AlphaGenome/Holo",
           color="#1b9e77", edgecolor="#222222", lw=0.7, width=0.65)
    for i, (_, row) in enumerate(g_stats.iterrows()):
        pct = 100.0 * row["n_flip10"] / max(row["n_vus"], 1)
        ax.text(i, row["n_vus"] + 3, f"{pct:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1b5e9c")
    ax.set_xticks(xg)
    ax.set_xticklabels(top_genes, rotation=28, ha="right")
    ax.set_ylabel("Complete Live Missense VUS Count")
    ax.set_ylim(0, g_stats["n_vus"].max() * 1.18)
    dual = p3["pillar3b_missense_vus_dual_threshold"]
    ax.set_title(
        f"B. Live 1,002 Detox Missense VUS (ACMG π₀=0.10, τ*=0.10)\n"
        f"VOI Refuses Unsafe Skipping (0% Skip) → {dual['tau_0.10']['queried_flip_rate']*100:.1f}% Flipped"
    )
    ax.legend(frameon=False, loc="upper right", fontsize=8.0)

    fig.tight_layout()
    out = FIG_DIR / "fig4_detox_multiscale_and_vus_ledger.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    b1 = json.loads((RES_V1 / "block1_stage_a_pilots.json").read_text())
    p1 = json.loads((RES_V2 / "pillar1_nested.json").read_text())
    p2 = json.loads((RES_V2 / "pillar2_nested.json").read_text())
    p3 = json.loads((RES_V2 / "pillar3_nested.json").read_text())

    for p in [make_fig1(b1), make_fig2(p1, p2, p3), make_fig3(p1, p2, p3), make_fig4(p2, p3)]:
        dst = ARTIFACT_DIR / f"vus_collision_{p.name}"
        shutil.copy2(p, dst)
        print(f"Wrote {p} -> {dst}")


if __name__ == "__main__":
    main()
