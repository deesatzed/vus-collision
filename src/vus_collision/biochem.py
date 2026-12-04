"""Zero-cost Stage-1 amino-acid biochemistry and local sequence-context features."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Kyte-Doolittle hydropathy index
HYDROPATHY = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5,
    "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

# Residue molecular volume (Zamyatnin, A^3)
VOLUME = {
    "G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1,
    "P": 112.7, "N": 114.1, "T": 116.1, "E": 138.4, "V": 140.0,
    "Q": 143.8, "H": 153.2, "M": 162.9, "I": 166.7, "L": 166.7,
    "K": 168.6, "R": 173.4, "F": 189.9, "Y": 193.6, "W": 227.8,
}

# Net charge at physiological pH 7.4
CHARGE = {
    "D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1,
    "A": 0.0, "C": 0.0, "F": 0.0, "G": 0.0, "I": 0.0,
    "L": 0.0, "M": 0.0, "N": 0.0, "P": 0.0, "Q": 0.0,
    "S": 0.0, "T": 0.0, "V": 0.0, "W": 0.0, "Y": 0.0,
}

# Grantham composition, polarity, volume (Grantham 1974, Science 185:862-864)
GRANTHAM_C = {
    "S": 1.42, "R": 0.65, "L": 0.00, "P": 0.39, "T": 0.71,
    "A": 0.00, "V": 0.00, "G": 0.74, "I": 0.00, "F": 0.00,
    "Y": 0.20, "C": 2.75, "H": 0.58, "Q": 0.89, "N": 1.33,
    "K": 0.33, "D": 1.38, "E": 0.92, "M": 0.00, "W": 0.13,
}
GRANTHAM_P = {
    "S": 9.2, "R": 10.5, "L": 4.9, "P": 8.0, "T": 8.6,
    "A": 8.1, "V": 5.9, "G": 9.0, "I": 5.2, "F": 5.2,
    "Y": 6.2, "C": 5.5, "H": 10.4, "Q": 10.5, "N": 11.6,
    "K": 11.3, "D": 13.0, "E": 12.3, "M": 5.7, "W": 5.4,
}
GRANTHAM_V = {
    "S": 32, "R": 124, "L": 111, "P": 32.5, "T": 61,
    "A": 31, "V": 84, "G": 3, "I": 111, "F": 132,
    "Y": 136, "C": 55, "H": 96, "Q": 85, "N": 56,
    "K": 119, "D": 54, "E": 83, "M": 105, "W": 170,
}

# TOP-IDP intrinsic disorder propensity (Campen et al. 2008)
DISORDER_PROP = {
    "W": -0.884, "F": -0.697, "Y": -0.510, "I": -0.486, "M": -0.397,
    "L": -0.326, "V": -0.121, "N": 0.007, "C": 0.020, "T": 0.059,
    "A": 0.060, "G": 0.166, "R": 0.180, "D": 0.192, "H": 0.303,
    "Q": 0.318, "K": 0.586, "S": 0.341, "E": 0.736, "P": 0.987,
}

# Standard BLOSUM62 order and symmetric matrix (Henikoff & Henikoff 1992)
AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_ROWS = [
    [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0],
    [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3],
    [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3],
    [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3],
    [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1],
    [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2],
    [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2],
    [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3],
    [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3],
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3],
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1],
    [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2],
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1],
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1],
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2],
    [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2],
    [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0],
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3],
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1],
    [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4],
]
BLOSUM62 = {
    (AA_ORDER[i], AA_ORDER[j]): float(_BLOSUM62_ROWS[i][j])
    for i in range(20) for j in range(20)
}
AROMATIC = {"F", "W", "Y"}


def grantham_distance(wt: str, mut: str) -> float:
    if wt not in GRANTHAM_C or mut not in GRANTHAM_C:
        return np.nan
    dc = GRANTHAM_C[wt] - GRANTHAM_C[mut]
    dp = GRANTHAM_P[wt] - GRANTHAM_P[mut]
    dv = GRANTHAM_V[wt] - GRANTHAM_V[mut]
    return float(np.sqrt(1.833 * dc * dc + 0.1018 * dp * dp + 0.000399 * dv * dv) * 50.723)


def extract_aa_biochem_features(
    wt_arr: pd.Series,
    mut_arr: pd.Series,
    pos_arr: pd.Series,
    seq_len_arr: pd.Series,
    target_seq_arr: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute fast, zero-cost Stage-1 amino-acid and local sequence-window features."""
    n = len(wt_arr)
    blosum = np.empty(n, dtype=np.float32)
    grantham = np.empty(n, dtype=np.float32)
    d_hydro = np.empty(n, dtype=np.float32)
    d_vol = np.empty(n, dtype=np.float32)
    d_chg = np.empty(n, dtype=np.float32)
    abs_d_chg = np.empty(n, dtype=np.float32)
    wt_hydro = np.empty(n, dtype=np.float32)
    wt_dis = np.empty(n, dtype=np.float32)
    pro_chg = np.empty(n, dtype=np.float32)
    gly_chg = np.empty(n, dtype=np.float32)
    cys_chg = np.empty(n, dtype=np.float32)
    arom_chg = np.empty(n, dtype=np.float32)

    wt_list = wt_arr.fillna("").astype(str).tolist()
    mut_list = mut_arr.fillna("").astype(str).tolist()
    for i, (w, m) in enumerate(zip(wt_list, mut_list)):
        blosum[i] = BLOSUM62.get((w, m), np.nan)
        grantham[i] = grantham_distance(w, m)
        wh = HYDROPATHY.get(w, np.nan)
        mh = HYDROPATHY.get(m, np.nan)
        wt_hydro[i] = wh
        d_hydro[i] = mh - wh
        d_vol[i] = VOLUME.get(m, np.nan) - VOLUME.get(w, np.nan)
        dc = CHARGE.get(m, np.nan) - CHARGE.get(w, np.nan)
        d_chg[i] = dc
        abs_d_chg[i] = abs(dc) if not np.isnan(dc) else np.nan
        wt_dis[i] = DISORDER_PROP.get(w, np.nan)
        pro_chg[i] = 1.0 if (w == "P") != (m == "P") else 0.0
        gly_chg[i] = 1.0 if (w == "G") != (m == "G") else 0.0
        cys_chg[i] = 1.0 if (w == "C") != (m == "C") else 0.0
        arom_chg[i] = 1.0 if (w in AROMATIC) != (m in AROMATIC) else 0.0

    pos = pd.to_numeric(pos_arr, errors="coerce").to_numpy(dtype=np.float64)
    slen = pd.to_numeric(seq_len_arr, errors="coerce").to_numpy(dtype=np.float64)
    rel_pos = np.where(slen > 0, np.clip(pos / slen, 0.0, 1.0), np.nan)
    term_dist = np.where(slen > 0, np.minimum(rel_pos, 1.0 - rel_pos), np.nan)

    out = pd.DataFrame({
        "s1_blosum62": blosum,
        "s1_grantham": grantham,
        "s1_d_hydro": d_hydro,
        "s1_abs_d_hydro": np.abs(d_hydro),
        "s1_d_vol": d_vol,
        "s1_abs_d_vol": np.abs(d_vol),
        "s1_d_charge": d_chg,
        "s1_abs_d_charge": abs_d_chg,
        "s1_wt_hydro": wt_hydro,
        "s1_wt_disorder_prop": wt_dis,
        "s1_pro_change": pro_chg,
        "s1_gly_change": gly_chg,
        "s1_cys_change": cys_chg,
        "s1_arom_change": arom_chg,
        "s1_rel_pos": rel_pos.astype(np.float32),
        "s1_term_dist": term_dist.astype(np.float32),
        "s1_log_seq_len": np.log1p(np.maximum(slen, 0.0)).astype(np.float32),
    })

    if target_seq_arr is not None:
        win_hydro = np.full(n, np.nan, dtype=np.float32)
        win_dis = np.full(n, np.nan, dtype=np.float32)
        win_chg = np.full(n, np.nan, dtype=np.float32)
        # Cache per unique sequence for speed
        seq_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        seqs = target_seq_arr.fillna("").astype(str).tolist()
        for i, (seq, p) in enumerate(zip(seqs, pos)):
            if not seq or np.isnan(p):
                continue
            if seq not in seq_cache:
                len(seq)
                h_a = np.array([HYDROPATHY.get(ch, 0.0) for ch in seq], dtype=np.float32)
                d_a = np.array([DISORDER_PROP.get(ch, 0.0) for ch in seq], dtype=np.float32)
                c_a = np.array([abs(CHARGE.get(ch, 0.0)) for ch in seq], dtype=np.float32)
                # 11-residue centered moving average via cumsum
                k = 5
                pad_h = np.pad(h_a, k, mode="edge")
                pad_d = np.pad(d_a, k, mode="edge")
                pad_c = np.pad(c_a, k, mode="edge")
                win = 2 * k + 1
                cs_h = np.concatenate([[0.0], np.cumsum(pad_h)])
                cs_d = np.concatenate([[0.0], np.cumsum(pad_d)])
                cs_c = np.concatenate([[0.0], np.cumsum(pad_c)])
                seq_cache[seq] = (
                    ((cs_h[win:] - cs_h[:-win]) / win).astype(np.float32),
                    ((cs_d[win:] - cs_d[:-win]) / win).astype(np.float32),
                    ((cs_c[win:] - cs_c[:-win]) / win).astype(np.float32),
                )
            idx = int(p) - 1
            mh_a, md_a, mc_a = seq_cache[seq]
            if 0 <= idx < len(mh_a):
                win_hydro[i] = mh_a[idx]
                win_dis[i] = md_a[idx]
                win_chg[i] = mc_a[idx]
        out["s1_win11_hydro"] = win_hydro
        out["s1_win11_disorder"] = win_dis
        out["s1_win11_abs_charge"] = win_chg

    return out
