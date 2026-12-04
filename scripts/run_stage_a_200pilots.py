"""Stage-A 200-pilot two-phase discovery benchmark (F7 precision hardening).

Uses clean macOS-safe `spawn` workers (zero fork/OpenMP deadlock or thread SIGBUS) loading a
deterministic cache of the 64,519-row gene-balanced human DMS cohort (<=900 variants/UniProt
across all 81 human genes, seed 202601). Reports exact Clopper-Pearson 95% CIs for null FWER,
BC-offset vs IPW vs unadjusted RMSE comparisons, and paired Wilcoxon tests.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import beta as beta_dist
from scipy.stats import kendalltau, wilcoxon

ROOT = Path("/Volumes/WS4TB/vus_collision")
PROC_DIR = ROOT / "data" / "processed"
RES_V3 = ROOT / "results_v3"
RES_V3.mkdir(parents=True, exist_ok=True)
CACHE_PATH = RES_V3 / "_stage_a_cache.npz"
META_PATH = RES_V3 / "_stage_a_meta.json"
sys.path.insert(0, str(ROOT / "scripts"))

from run_vus_collision_suite import _fit_stage1_oof

from vus_collision.core_sfa import (
    beta_proper_score,
    clip_prob,
    fit_offset_gbdt,
    holm_adjust,
    one_sided_normal_pvalue,
    sample_two_phase_pilot,
    two_phase_mean_se,
)

_W: dict = {}


def _clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def _init_worker(cache_path: str, meta_path: str) -> None:
    d = np.load(cache_path, allow_pickle=False)
    m = json.loads(Path(meta_path).read_text())
    _W["X1"] = d["X1"]
    _W["y"] = d["y"]
    _W["p1"] = d["p1"]
    _W["l1"] = d["l1"]
    _W["groups"] = d["groups"]
    _W["X2"] = d["X2"]
    _W["cand_names"] = m["cand_names"]
    _W["real_cands"] = m["real_cands"]
    _W["null_cands"] = m["null_cands"]
    _W["oracle_vec"] = np.array(m["oracle_vec"], dtype=np.float64)
    _W["oracle_top1"] = m["oracle_top1"]
    _W["oracle_top3"] = set(m["oracle_top3"])


def _run_one_pilot(rep: int) -> dict:
    X1 = _W["X1"]
    y = _W["y"]
    p1 = _W["p1"]
    l1 = _W["l1"]
    groups = _W["groups"]
    X2 = _W["X2"]
    cand_idx = {c: i for i, c in enumerate(_W["cand_names"])}
    real_cands = _W["real_cands"]
    null_cands = _W["null_cands"]
    oracle_vec = _W["oracle_vec"]
    oracle_top1 = _W["oracle_top1"]
    oracle_top3 = _W["oracle_top3"]
    tau = 0.15
    kappa = 20.0
    methods = ["bc_offset", "ipw", "no_offset"]

    prng = np.random.default_rng(7000 + rep)
    p_idx, ht_w, bc_off, full_strata = sample_two_phase_pilot(
        y, p1, tau=tau, kappa=kappa, rho=0.15, rng=prng, n_bins=8, min_per_stratum=8
    )
    fit_mask = np.zeros(len(p_idx), dtype=bool)
    p_strata = full_strata[p_idx]
    for h in np.unique(p_strata):
        h_pos = np.where(p_strata == h)[0]
        half = len(h_pos) // 2
        fit_mask[prng.choice(h_pos, size=max(half, 1), replace=False)] = True
    idx_fit = p_idx[fit_mask]
    idx_eval = p_idx[~fit_mask]
    w_fit = ht_w[fit_mask]
    bc_fit = bc_off[fit_mask]

    out = {"rep": rep, "methods": {}}
    s_base_eval_map = {}
    for m in methods:
        if m == "bc_offset":
            b0 = fit_offset_gbdt(X1[idx_fit], y[idx_fit], l1[idx_fit] + bc_fit, seed=rep, n_estimators=40, num_leaves=15, n_jobs=1)
        elif m == "ipw":
            b0 = fit_offset_gbdt(X1[idx_fit], y[idx_fit], l1[idx_fit], sample_weight=w_fit, seed=rep, n_estimators=40, num_leaves=15, n_jobs=1)
        else:
            b0 = fit_offset_gbdt(X1[idx_fit], y[idx_fit], l1[idx_fit], seed=rep, n_estimators=40, num_leaves=15, n_jobs=1)
        p0_ev = expit(l1[idx_eval] + b0.predict(X1[idx_eval], raw_score=True))
        s_base_eval_map[m] = beta_proper_score(y[idx_eval], p0_ev, tau, kappa)

        est_gains = {}
        for c in real_cands:
            ci = cand_idx[c]
            Xc = np.hstack([X1, X2[:, ci : ci + 1]])
            if m == "bc_offset":
                b = fit_offset_gbdt(Xc[idx_fit], y[idx_fit], l1[idx_fit] + bc_fit, seed=rep, n_estimators=40, num_leaves=15, n_jobs=1)
            elif m == "ipw":
                b = fit_offset_gbdt(Xc[idx_fit], y[idx_fit], l1[idx_fit], sample_weight=w_fit, seed=rep, n_estimators=40, num_leaves=15, n_jobs=1)
            else:
                b = fit_offset_gbdt(Xc[idx_fit], y[idx_fit], l1[idx_fit], seed=rep, n_estimators=40, num_leaves=15, n_jobs=1)
            p_ev = expit(l1[idx_eval] + b.predict(Xc[idx_eval], raw_score=True))
            psi_ev = beta_proper_score(y[idx_eval], p_ev, tau, kappa) - s_base_eval_map[m]
            g_hat, _ = two_phase_mean_se(psi_ev, full_strata[idx_eval], full_strata, groups[idx_eval])
            est_gains[c] = g_hat

        est_rank = sorted(real_cands, key=lambda c: est_gains[c], reverse=True)
        est_vec = np.array([est_gains[c] for c in real_cands])
        out["methods"][m] = {
            "top1": int(est_rank[0] == oracle_top1),
            "top3": int(est_rank[0] in oracle_top3),
            "ktau": float(kendalltau(oracle_vec, est_vec).statistic),
            "rmse": float(np.sqrt(np.mean((est_vec - oracle_vec) ** 2))),
        }

    # Split-pilot null FWER
    null_pvals = []
    for nc in null_cands:
        ci = cand_idx[nc]
        Xc = np.hstack([X1, X2[:, ci : ci + 1]])
        b = fit_offset_gbdt(Xc[idx_fit], y[idx_fit], l1[idx_fit] + bc_fit, seed=rep + 500, n_estimators=40, num_leaves=15, n_jobs=1)
        p_ev = expit(l1[idx_eval] + b.predict(Xc[idx_eval], raw_score=True))
        psi_ev = beta_proper_score(y[idx_eval], p_ev, tau, kappa) - s_base_eval_map["bc_offset"]
        g_hat, se = two_phase_mean_se(psi_ev, full_strata[idx_eval], full_strata, groups[idx_eval])
        null_pvals.append(one_sided_normal_pvalue(g_hat, se))
    out["split_null_fp"] = int(min(holm_adjust(null_pvals)) < 0.05)

    # 4-fold cross-fitted null FWER
    folds = prng.integers(0, 4, size=len(p_idx))
    p0_cv = np.zeros(len(p_idx), dtype=np.float64)
    for f in range(4):
        tr_m, va_m = folds != f, folds == f
        b0 = fit_offset_gbdt(X1[p_idx[tr_m]], y[p_idx[tr_m]], l1[p_idx[tr_m]] + bc_off[tr_m], seed=rep + f, n_estimators=40, num_leaves=15, n_jobs=1)
        p0_cv[va_m] = expit(l1[p_idx[va_m]] + b0.predict(X1[p_idx[va_m]], raw_score=True))
    s0_cv = beta_proper_score(y[p_idx], p0_cv, tau, kappa)
    cv_pvals = []
    for nc in null_cands:
        ci = cand_idx[nc]
        Xc = np.hstack([X1, X2[:, ci : ci + 1]])
        p_cv = np.zeros(len(p_idx), dtype=np.float64)
        for f in range(4):
            tr_m, va_m = folds != f, folds == f
            b = fit_offset_gbdt(Xc[p_idx[tr_m]], y[p_idx[tr_m]], l1[p_idx[tr_m]] + bc_off[tr_m], seed=rep + f, n_estimators=40, num_leaves=15, n_jobs=1)
            p_cv[va_m] = expit(l1[p_idx[va_m]] + b.predict(Xc[p_idx[va_m]], raw_score=True))
        psi_cv = beta_proper_score(y[p_idx], p_cv, tau, kappa) - s0_cv
        g_hat, se = two_phase_mean_se(psi_cv, full_strata[p_idx], full_strata, groups[p_idx])
        cv_pvals.append(one_sided_normal_pvalue(g_hat, se))
    out["cv4_null_fp"] = int(min(holm_adjust(cv_pvals)) < 0.05)
    return out


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(PROC_DIR / "pillar1_proteingym_human_dms.parquet")
    s1_cols = [c for c in df.columns if c.startswith("s1_")]
    rng = np.random.default_rng(202601)
    keep_idx = []
    for _, grp in df.groupby("UniProt_ID", sort=True):
        if len(grp) > 900:
            keep_idx.append(rng.choice(grp.index.to_numpy(), size=900, replace=False))
        else:
            keep_idx.append(grp.index.to_numpy())
    sub = df.loc[np.sort(np.concatenate(keep_idx))].reset_index(drop=True)

    X1 = sub[s1_cols].to_numpy(dtype=np.float32)
    y = sub["y_severe15"].to_numpy(dtype=int)
    groups = pd.factorize(sub["UniProt_ID"].astype(str))[0].astype(np.int32)
    p1, _, _ = _fit_stage1_oof(X1, y, groups, n_splits=5, seed=11)
    l1 = logit(clip_prob(p1))

    b1_prev = json.loads((ROOT / "results/block1_stage_a_pilots.json").read_text())
    oracle_gains = b1_prev["oracle_gains"]
    real_cands = [c for c in oracle_gains if not c.startswith("NULL_")]
    null_cands = [c for c in oracle_gains if c.startswith("NULL_")]
    cand_names = real_cands + null_cands
    oracle_rank = sorted(real_cands, key=lambda c: oracle_gains[c], reverse=True)
    oracle_vec = [float(oracle_gains[c]) for c in real_cands]

    X2_cols = [sub[[c]].to_numpy(dtype=np.float32) for c in real_cands]
    for _ in null_cands:
        X2_cols.append(rng.normal(0.0, 1.0, size=(len(sub), 1)).astype(np.float32))
    X2 = np.hstack(X2_cols)

    np.savez(CACHE_PATH, X1=X1, y=y, p1=p1, l1=l1, groups=groups, X2=X2)
    META_PATH.write_text(json.dumps({
        "cand_names": cand_names,
        "real_cands": real_cands,
        "null_cands": null_cands,
        "oracle_vec": oracle_vec,
        "oracle_top1": oracle_rank[0],
        "oracle_top3": oracle_rank[:3],
    }))

    n_pilots = 200
    rows = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=4, mp_context=ctx, initializer=_init_worker, initargs=(str(CACHE_PATH), str(META_PATH))
    ) as ex:
        for i, res in enumerate(ex.map(_run_one_pilot, range(n_pilots)), start=1):
            rows.append(res)
            if i % 40 == 0:
                print(f"  completed {i}/{n_pilots} pilots ({time.time() - t0:.1f}s)", flush=True)

    CACHE_PATH.unlink(missing_ok=True)
    META_PATH.unlink(missing_ok=True)

    methods = ["bc_offset", "ipw", "no_offset"]
    comp = {}
    rmses = {m: np.array([r["methods"][m]["rmse"] for r in rows]) for m in methods}
    for m in methods:
        comp[m] = {
            "top1_concordance": float(np.mean([r["methods"][m]["top1"] for r in rows])),
            "top3_concordance": float(np.mean([r["methods"][m]["top3"] for r in rows])),
            "mean_kendall_tau": float(np.mean([r["methods"][m]["ktau"] for r in rows])),
            "mean_gain_rmse": float(np.mean(rmses[m])),
            "sd_gain_rmse": float(np.std(rmses[m], ddof=1)),
        }

    split_fp = int(sum(r["split_null_fp"] for r in rows))
    cv4_fp = int(sum(r["cv4_null_fp"] for r in rows))
    split_lo, split_hi = _clopper_pearson_ci(split_fp, n_pilots)
    cv4_lo, cv4_hi = _clopper_pearson_ci(cv4_fp, n_pilots)
    p_bc_vs_no = float(wilcoxon(rmses["bc_offset"], rmses["no_offset"]).pvalue)
    p_bc_vs_ipw = float(wilcoxon(rmses["bc_offset"], rmses["ipw"]).pvalue)

    out = {
        "n_sub": len(sub),
        "subsample_rule": "Deterministic gene-balanced cap <=900 variants per UniProt gene across all 81 human genes (seed 202601)",
        "n_genes": int(sub["UniProt_ID"].nunique()),
        "n_pilots": n_pilots,
        "oracle_top1": oracle_rank[0],
        "oracle_top3": oracle_rank[:3],
        "oracle_gains": oracle_gains,
        "pilot_comparison": comp,
        "rmse_wilcoxon_bc_vs_no_offset": p_bc_vs_no,
        "rmse_wilcoxon_bc_vs_ipw": p_bc_vs_ipw,
        "split_pilot_null_fp": split_fp,
        "split_pilot_null_fwer": float(split_fp / n_pilots),
        "split_pilot_null_ci95": [split_lo, split_hi],
        "cv4_pilot_null_fp": cv4_fp,
        "cv4_pilot_null_fwer": float(cv4_fp / n_pilots),
        "cv4_pilot_null_ci95": [cv4_lo, cv4_hi],
        "twin_audit": b1_prev["twin_audit"],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (RES_V3 / "stage_a_200pilots_v3.json").write_text(json.dumps(out, indent=2))
    print(f"DONE Stage-A 200 pilots in {out['elapsed_sec']}s!")
    print(json.dumps({k: v for k, v in out.items() if k != "oracle_gains"}, indent=2))


if __name__ == "__main__":
    main()
