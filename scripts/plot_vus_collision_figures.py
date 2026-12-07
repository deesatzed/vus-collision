"""Generate four publication-quality 300-DPI figures for VUS-Collision v1.1.0."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Volumes/WS4TB/vus_collision")
RES_V3 = ROOT / "results_v3"
FIG_DIR = ROOT / "manuscript" / "figures"
ART_DIR = Path("/Users/o2satz/.gemini/antigravity/brain/5be51496-dafb-4e38-a543-75823c062544")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 300,
})

C_NAVY = "#1B365D"
C_TEAL = "#008080"
C_AMBER = "#D97706"
C_CORAL = "#C0392B"
C_SLATE = "#64748B"
C_PURPLE = "#6D28D9"


def plot_fig1_stage_a() -> None:
    d = json.loads((RES_V3 / "stage_a_200pilots_v3.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.85), constrained_layout=True)

    # Panel A: 200-pilot Gain RMSE (showing BC-offset vs IPW tie vs Naive)
    ax = axes[0]
    labels = ["BC-Offset\n(Primary)", "HT-IPW\n(Tie, p=0.72)", "Unadjusted\nNaive Pilot"]
    vals = [
        d["pilot_comparison"]["bc_offset"]["mean_gain_rmse"] * 1e3,
        d["pilot_comparison"]["ipw"]["mean_gain_rmse"] * 1e3,
        d["pilot_comparison"]["no_offset"]["mean_gain_rmse"] * 1e3,
    ]
    sds = [
        d["pilot_comparison"]["bc_offset"]["sd_gain_rmse"] * 1e3,
        d["pilot_comparison"]["ipw"]["sd_gain_rmse"] * 1e3,
        d["pilot_comparison"]["no_offset"]["sd_gain_rmse"] * 1e3,
    ]
    bars = ax.bar(labels, vals, yerr=sds, capsize=4, color=[C_TEAL, C_NAVY, C_CORAL], width=0.55, edgecolor="white")
    ax.set_ylabel("Gain Estimation RMSE ($\\times 10^{-3}$)")
    ax.set_title("A. 200-Pilot Gain RMSE (15% Budget)")
    ax.set_ylim(0, max(vals) + max(sds) + 0.55)
    for b, v, s in zip(bars, vals, sds):
        ax.text(b.get_x() + b.get_width() / 2, v + s + 0.08, f"{v:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=8.8)
    ax.annotate("-24.9% vs Naive\n(p=1.4e-34; ties IPW)", xy=(0, vals[0] + sds[0] + 0.05), xytext=(0.75, 2.52),
                fontsize=8.0, color=C_TEAL, fontweight="bold", ha="center")

    # Panel B: Leak-free 30-pilot Collinear Twin Waste (v1.1.0)
    ax = axes[1]
    v110 = json.loads((RES_V3 / "v110_fee_bu_and_twin_audit.json").read_text())
    tw = v110["twin_audit_30pilots_leakfree"]
    tw_labels = ["One-Shot\nGlobal-CMI\n(47/90 slots)", "Sequential\nBeta-KL\n(14/51 slots)"]
    tw_vals = [
        tw["oneshot_cmi_twin_waste_rate"] * 100,
        tw["seq_beta_kl_twin_waste_rate"] * 100,
    ]
    sub_txt = [
        f"{tw['oneshot_cmi_twin_waste_rate']*100:.1f}%\n(3.00 slots/pilot)",
        f"{tw['seq_beta_kl_twin_waste_rate']*100:.1f}%\n({tw['seq_beta_kl_mean_selected_slots']:.2f} slots/pilot)",
    ]
    bars = ax.bar(tw_labels, tw_vals, color=[C_AMBER, C_TEAL], width=0.48, edgecolor="white")
    ax.set_ylabel("Same-Modality Twin Waste (%)")
    ax.set_title("B. Leak-Free Twin Waste (30 Pilots)")
    ax.set_ylim(0, 66)
    for b, v, st in zip(bars, tw_vals, sub_txt):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, st, ha="center", va="bottom", fontweight="bold", fontsize=8.3)

    # Panel C: 200-Pilot Null FWER with Exact Clopper-Pearson 95% CIs
    ax = axes[2]
    f_labels = ["50/50 Split-Pilot\n(3 / 200)", "4-Fold CV Pilot\n(0 / 200)"]
    f_vals = [d["split_pilot_null_fwer"] * 100, d["cv4_pilot_null_fwer"] * 100]
    lo = [
        (d["split_pilot_null_fwer"] - d["split_pilot_null_ci95"][0]) * 100,
        (d["cv4_pilot_null_fwer"] - d["cv4_pilot_null_ci95"][0]) * 100,
    ]
    hi = [
        (d["split_pilot_null_ci95"][1] - d["split_pilot_null_fwer"]) * 100,
        (d["cv4_pilot_null_ci95"][1] - d["cv4_pilot_null_fwer"]) * 100,
    ]
    bars = ax.bar(f_labels, f_vals, yerr=[lo, hi], capsize=5, color=[C_NAVY, C_TEAL], width=0.46, edgecolor="white")
    ax.axhline(5.0, color=C_CORAL, linestyle="--", linewidth=1.3, label="Nominal $\\alpha = 5.0\\%$")
    ax.set_ylabel("Empirical Null FWER (%)")
    ax.set_title("C. 200-Pilot Null FWER (95% CP CI)")
    ax.set_ylim(0, 7.8)
    ax.legend(loc="upper right", fontsize=8.3)
    for b, v, h in zip(bars, f_vals, hi):
        y_txt = max(v + h + 0.25, 5.25 if v > 0 else v + h + 0.25)
        ax.text(b.get_x() + b.get_width() / 2, y_txt, f"{v:.1f}%\n(UB {v+h:.1f}%)", ha="center", va="bottom", fontweight="bold", fontsize=8.4)

    out = FIG_DIR / "fig1_stage_a_pilots_and_twins.png"
    fig.savefig(out, dpi=300)
    shutil.copy2(out, ART_DIR / "vus_collision_fig1_stage_a_pilots_and_twins.png")
    plt.close(fig)


def plot_fig2_master_5task() -> None:
    ms = json.loads((RES_V3 / "master_v3_summary.json").read_text())["master_5task_nested"]
    p1 = json.loads((RES_V3 / "pillar1_v3.json").read_text())["tasks"]
    p2 = json.loads((RES_V3 / "pillar2_v3.json").read_text())["tracks"]
    p3 = json.loads((RES_V3 / "pillar3_v3.json").read_text())["pillar3_dms_block_cv"]

    task_objs = [
        p1["y_severe15_cpu_s1"],
        p1["y_severe15_zero_msa_s1"],
        p2["zero_nan_unsup_acmg10_tau0.10"],
        p2["all_unsup_acmg10_tau0.10"],
        p3,
    ]
    short_names = [
        "P1: DMS\n(CPU S1)",
        "P1: DMS\n(Zero-MSA)",
        "P2: ClinVar\n0%-NaN ACMG",
        "P2: ClinVar\nUnsup ACMG",
        "P3: Enzyme DMS\n(Seq->Holo)",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.4), constrained_layout=True)

    # Panel A: Grouped Net Benefit leading with strong comparators (BU_BestSingle, Only_Best, BinVOI_Sgl, MM_VOI)
    ax = axes[0]
    x = np.arange(len(ms))
    w = 0.16
    s1 = [r["S1"] for r in ms]
    only_b = [r["Only_Best"] for r in ms]
    bu_s = [r["BU_Sgl"] for r in ms]
    bv_s = [r["BinVOI_Sgl"] for r in ms]
    mm = [r["MM_VOI"] for r in ms]

    ax.bar(x - 2 * w, s1, w, label="Stage-1 Only", color="#94A3B8")
    ax.bar(x - 1 * w, only_b, w, label="Only Best Mod. 100%", color=C_AMBER)
    ax.bar(x + 0 * w, bu_s, w, label="BU_BestSingle", color=C_NAVY)
    ax.bar(x + 1 * w, bv_s, w, label="BinVOI_BestSingle", color=C_PURPLE)
    ax.bar(x + 2 * w, mm, w, label="MM-VOI", color=C_TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.3)
    ax.set_ylabel("Net Benefit (per 1,000 variants, 1.0x fee)")
    ax.set_title("A. Strictly Nested Net Benefit vs. Strong Comparators")
    ax.set_ylim(0, 108)
    ax.legend(ncol=3, loc="upper left", fontsize=7.8)

    # Panel B: Paired 95% Cluster-Bootstrap Differentials (MM-VOI vs BU_BestSingle & Only_Best_100)
    ax = axes[1]
    y_pos = np.arange(len(ms))[::-1]
    off = 0.16
    for i, (t_obj, r) in enumerate(zip(task_objs, ms)):
        c_bus = t_obj["contrasts"]["MM_VOI_vs_BU_BestSingle"]
        c_ob = t_obj["contrasts"]["MM_VOI_vs_BestSingleMod"]
        ax.errorbar(
            c_bus["diff"], y_pos[i] + off,
            xerr=[[c_bus["diff"] - c_bus["ci_lo"]], [c_bus["ci_hi"] - c_bus["diff"]]],
            fmt="o", color=C_TEAL, capsize=4, markersize=6,
            label="MM-VOI vs. BU_BestSingle" if i == 0 else None,
        )
        ax.errorbar(
            c_ob["diff"], y_pos[i] - off,
            xerr=[[c_ob["diff"] - c_ob["ci_lo"]], [c_ob["ci_hi"] - c_ob["diff"]]],
            fmt="s", color=C_NAVY, capsize=4, markersize=5.5,
            label="MM-VOI vs. Only_Best_100" if i == 0 else None,
        )
        star = "*" if r["pH_BU_Sgl"] < 0.05 else ""
        ax.text(max(c_bus["ci_hi"], c_ob["ci_hi"]) + 0.35, y_pos[i],
                f"{c_bus['diff']:+.2f}{star}", va="center", fontsize=8.4,
                fontweight="bold" if star else "normal", color=C_TEAL if star else "#334155")

    ax.axvline(0.0, color="#334155", linewidth=1.0, linestyle="--")
    ax.axvline(1.0, color=C_AMBER, linewidth=1.0, linestyle=":", label="MCID (+1.0)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_names, fontsize=8.3)
    ax.set_xlabel("$\\Delta$ Net Benefit per 1,000 variants (95% Cluster Bootstrap CI)")
    ax.set_title("B. Paired Contrast vs. BU_BestSingle & Only_Best_100")
    ax.set_xlim(-5.0, 8.2)
    ax.set_ylim(-0.6, 5.15)
    ax.legend(loc="upper center", ncol=2, fontsize=7.9)

    out = FIG_DIR / "fig2_master_6task_net_benefit.png"
    fig.savefig(out, dpi=300)
    shutil.copy2(out, ART_DIR / "vus_collision_fig2_master_6task_net_benefit.png")
    plt.close(fig)


def plot_fig3_mechanism_fees_circularity() -> None:
    p1_ex = json.loads((RES_V3 / "p1_exact_global_bu_strata_v5.json").read_text())
    r1_chk = json.loads((RES_V3 / "r1_r2_r4_recheck_v4.json").read_text())["r1_stratum_audit"]
    p2_all = json.loads((RES_V3 / "pillar2_v3.json").read_text())
    sup = p2_all["supervision_inflation"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.05), constrained_layout=True)

    # Panel A: Exact Additive Pillar 1 Post-Hoc MSA Strata (Global BU = 75.94 / 74.35 -> 75.14!)
    ax = axes[0]
    lo = p1_ex["low_msa"]
    hi = p1_ex["high_msa"]
    strata = ["Shallow MSA\n($N_{eff}/L \\leq 8.81$, 32 genes)", "Deep MSA\n($N_{eff}/L > 8.81$, 49 genes)"]
    x = np.arange(2)
    w = 0.16
    ax.bar(x - 1.5 * w, [lo["nb_only_struct3d"], hi["nb_only_msa"]], w, label="Stratum Best 100%", color=C_AMBER)
    ax.bar(x - 0.5 * w, [r1_chk["low_msa"]["nb_bu_strat"], r1_chk["high_msa"]["nb_bu_strat"]], w, label="Stratum-Tuned BU", color="#94A3B8")
    ax.bar(x + 0.5 * w, [lo["nb_global_bu_best_single"], hi["nb_global_bu_best_single"]], w, label="Global BU_BestSingle", color=C_NAVY)
    ax.bar(x + 1.5 * w, [lo["nb_mm"], hi["nb_mm"]], w, label="MM-VOI", color=C_TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels(strata, fontsize=8.3)
    ax.set_ylabel("Stratum Net Benefit (per 1,000)")
    ax.set_title("A. Pillar 1 Post-Hoc MSA Strata")
    ax.set_ylim(66, 82.0)
    ax.annotate("-1.35 vs Global BU\n(p = 0.243, ns)", xy=(0 + 1.5 * w, lo["nb_mm"] + 0.15), xytext=(0.05, 77.2),
                ha="center", fontsize=7.8, color="#334155",
                arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.9})
    ax.annotate("+0.51 vs Global BU\n(p = 0.555, ns)", xy=(1 + 1.5 * w, hi["nb_mm"] + 0.15), xytext=(1.05, 77.2),
                ha="center", fontsize=7.8, color="#334155",
                arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.9})
    ax.legend(loc="upper center", fontsize=7.4, ncol=2)

    # Panel B: F2 Fee Sweep with 0x, strictly nested BU_BestSingle(m) & Break-Even (P2 0%-NaN ACMG10)
    ax = axes[1]
    v110 = json.loads((RES_V3 / "v110_fee_bu_and_twin_audit.json").read_text())
    fs_v110 = v110["fee_sweeps_with_bu"]["P2_ClinVar_0NaN_ACMG10"]
    fs = fs_v110["fee_sweep"]
    mults = [r["mult"] for r in fs]
    ax.plot(mults, [r["nb_mm_voi"] for r in fs], "-o", color=C_TEAL, lw=2.1, markersize=4.5, label="MM-VOI")
    ax.plot(mults, [r["nb_bu_best_single"] for r in fs], "-^", color=C_PURPLE, lw=1.7, markersize=4.2, label="BU_BestSingle(m)")
    ax.plot(mults, [r["nb_only_best_1x"] for r in fs], "--s", color=C_NAVY, lw=1.5, markersize=3.8, label="Only MSA_GEN 100%")
    ax.plot(mults, [r["nb_full100"] for r in fs], "-.d", color=C_CORAL, lw=1.5, markersize=3.8, label="Full 100%")
    m_be = fs_v110["m_be_vs_full100"]
    ax.axvline(m_be, color="#475569", linestyle=":", lw=1.1)
    ax.annotate(f"$m_{{BE}}$={m_be:.2f}x vs Full\n(beats BU at $\\geq$0.75x)", xy=(m_be, 71.0), xytext=(1.78, 12.0),
                fontsize=7.6, color="#334155", fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.9})
    ax.set_xlabel("Modeled Per-Variant Fee Multiplier")
    ax.set_ylabel("Net Benefit (per 1,000, ACMG $\\pi_0$=0.10)")
    ax.set_title("B. P2 0%-NaN Fee Sweep & Break-Even")
    ax.legend(loc="lower left", fontsize=7.4)

    # Panel C: Supervision Circularity Audit on ClinVar
    ax = axes[2]
    m_labels = ["Unsupervised\n(11 Models)", "Supervised Meta\n(19 Models)"]
    auroc_vals = [sup["auroc_unsup"], sup["auroc_sup_meta"]]
    auprc_vals = [sup["auprc_unsup"], sup["auprc_sup_meta"]]
    x2 = np.arange(2)
    b1 = ax.bar(x2 - 0.17, auroc_vals, 0.32, label="AUROC", color=C_NAVY)
    b2 = ax.bar(x2 + 0.17, auprc_vals, 0.32, label="AUPRC", color=C_TEAL)
    ax.set_xticks(x2)
    ax.set_xticklabels(m_labels, fontsize=8.8)
    ax.set_ylim(0.90, 1.012)
    ax.set_ylabel("5-Fold Gene-Grouped Score")
    ax.set_title("C. ClinVar Supervision Inflation")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.002, f"{h:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.annotate(f"+{sup['auroc_supervision_gap']:.4f} AUROC\ncircularity gap", xy=(1 - 0.17, auroc_vals[1]),
                xytext=(0.72, 0.996), ha="center", fontsize=8.1, fontweight="bold", color=C_CORAL)
    ax.legend(loc="upper left", fontsize=8.2)

    out = FIG_DIR / "fig3_heteroscedasticity_and_fees.png"
    fig.savefig(out, dpi=300)
    shutil.copy2(out, ART_DIR / "vus_collision_fig3_heteroscedasticity_and_fees.png")
    plt.close(fig)


def plot_fig4_detox_and_f1_audit() -> None:
    p3 = json.loads((RES_V3 / "pillar3_v3.json").read_text())
    blk = p3["pillar3_dms_block_cv"]
    logo = p3["pillar3_dms_logo_gene_cv"]
    f1 = p3["f1_detox_clinvar_cautionary_audit"]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.1), constrained_layout=True)

    # Panel A: Pillar 3 Detox MaveDB DMS (Block CV vs Leave-One-Gene-Out CV)
    ax = axes[0]
    pols = ["Stage-1", "Full 100%", "BU_AllM", "Only AF2", "BU_Sgl", "BinVOI_Sgl", "MM-VOI"]
    blk_v = [
        blk["policy_nb"]["Stage1"], blk["policy_nb"]["Full100"], blk["policy_nb"]["BU_AllM"],
        blk["policy_nb"]["Only_AF2_CTX_100"], blk["policy_nb"]["BU_BestSingle"],
        blk["single_modality_voi_ablation"]["nb_binary_voi_single"], blk["policy_nb"]["MM_VOI"],
    ]
    logo_v = [
        logo["policy_nb"]["Stage1"], logo["policy_nb"]["Full100"], logo["policy_nb"]["BU_AllM"],
        logo["policy_nb"]["Only_AF2_CTX_100"], logo["policy_nb"]["BU_BestSingle"],
        logo["single_modality_voi_ablation"]["nb_binary_voi_single"], logo["policy_nb"]["MM_VOI"],
    ]
    x = np.arange(len(pols))
    w = 0.36
    ax.bar(x - w / 2, blk_v, w, label="96-Block Spatial CV (exact 20%/gene)", color=C_TEAL)
    ax.bar(x + w / 2, logo_v, w, label="Leave-One-Gene-Out (3-gene CV)", color=C_NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels(pols, fontsize=8.2, rotation=15, ha="right")
    ax.set_ylabel("Net Benefit (per 1,000 variants, $\\tau^*=0.20$)")
    ax.set_title("A. Pillar 3: Clinically Relevant Enzyme DMS (16,275 Variants)")
    ax.set_ylim(0, 108)
    ax.legend(loc="upper left", fontsize=8.1)
    for i in (5, 6):
        ax.text(x[i] - w / 2, blk_v[i] + 1.5, f"{blk_v[i]:.1f}", ha="center", fontsize=7.8, fontweight="bold", color=C_TEAL)
        ax.text(x[i] + w / 2, logo_v[i] + 1.5, f"{logo_v[i]:.1f}", ha="center", fontsize=7.8, fontweight="bold", color=C_NAVY)

    # Panel B: F1 Methodological Cautionary Audit (Why N=267 Detox ClinVar Cannot Support Supervised VUS Triage)
    ax = axes[1]
    a_labels = [
        "Gene-Identity\nOnly (Block CV)",
        "Gene-Mean\nAVI Only",
        "Within-Gene\nDemeaned AVI",
        "Strict Gene CV\n(Stage1+AG)",
        "Strict Gene CV\n(FULL)",
    ]
    a_vals = [
        f1["gene_identity_only_block_cv_auroc"],
        f1["gene_mean_avi_auroc"],
        f1["within_gene_demeaned_avi_auroc"],
        f1["strict_gene_grouped_cv_auroc"]["ALPHAGENOME"],
        f1["strict_gene_grouped_cv_auroc"]["FULL"],
    ]
    cols = [C_CORAL, C_CORAL, C_AMBER, C_SLATE, C_SLATE]
    bars = ax.bar(a_labels, a_vals, color=cols, width=0.52, edgecolor="white")
    ax.axhline(0.50, color="#334155", linestyle="--", linewidth=1.0)
    ax.text(3.0, 0.525, "Chance (0.50)", ha="center", va="bottom", fontsize=8.0, color="#334155")
    ax.set_ylabel("Out-of-Fold / Univariate AUROC")
    ax.set_title("B. Cautionary Audit: N=267 Enzyme ClinVar Confounding")
    ax.set_ylim(0, 1.08)
    ax.set_xticks(range(len(a_labels)))
    ax.set_xticklabels(a_labels, fontsize=8.0)
    for b, v in zip(bars, a_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=8.4)
    ax.annotate("GBA1 = 181/204 (88.7%) Positives;\n11/18 genes have 0 Positives ->\nBlock CV leaks gene identity!",
                xy=(0, 0.931), xytext=(2.8, 0.87), ha="center", fontsize=8.0, fontweight="bold",
                color=C_CORAL, bbox={"boxstyle": "round,pad=0.35", "fc": "#FEF2F2", "ec": C_CORAL, "lw": 0.9})

    out = FIG_DIR / "fig4_detox_multiscale_and_vus_ledger.png"
    fig.savefig(out, dpi=300)
    shutil.copy2(out, ART_DIR / "vus_collision_fig4_detox_multiscale_and_vus_ledger.png")
    plt.close(fig)


def main() -> None:
    plot_fig1_stage_a()
    plot_fig2_master_5task()
    plot_fig3_mechanism_fees_circularity()
    plot_fig4_detox_and_f1_audit()
    print("Generated all 4 v1.1.0 300-DPI figures successfully!")


if __name__ == "__main__":
    main()
