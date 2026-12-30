#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 9: repeat the single-cell proliferation control with gene sets that
have zero/low overlap with the regeneration proliferation-late programme.

This resolves an ambiguity in stage6: its prolif score used 9 genes overlapping
the late programme, so a residual tumour>adjacent difference cannot be called
stage-specific. Deterministic; no random sampling or seed required.
"""
import json, pathlib, warnings
import numpy as np, pandas as pd, h5py
from scipy import sparse, stats
import statsmodels.api as sm
warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
FILES = {
    "T1": "GSM9625169_1T_filtered_feature_bc_matrix.h5",
    "T2": "GSM9625171_2T_filtered_feature_bc_matrix.h5",
    "N1": "GSM9625168_1N_filtered_feature_bc_matrix.h5",
    "N2": "GSM9625170_2N_filtered_feature_bc_matrix.h5",
}
MARK = {
    "hepatocyte": ["ALB", "APOA1", "APOA2", "APOB", "TTR", "FGA", "FGB", "HP", "SERPINA1", "CYP2E1", "ASGR1"],
    "myeloid": ["PTPRC", "LYZ", "CD68", "CD163", "FCGR3A", "CSF1R", "AIF1", "TYROBP"],
    "Tcell": ["PTPRC", "CD3D", "CD3E", "CD2", "IL7R", "CD8A", "CD4"],
    "Bcell": ["PTPRC", "CD79A", "MS4A1", "CD19", "IGHM"],
    "endothelial": ["PECAM1", "VWF", "CDH5", "KDR", "FLT1", "EMCN"],
    "fibroblast": ["COL1A1", "COL1A2", "ACTA2", "PDGFRB", "DCN", "LUM", "THY1"],
}
SETS = {
    "independent_7": ["BUB1", "CCNB1", "CENPF", "MCM2", "MCM3", "PCNA", "TYMS"],
    "independent_alt": ["CDKN3", "KIF11", "KIF23", "AURKA", "PLK1", "CENPA", "UBE2C", "HMMR", "ASPM", "DLGAP5"],
    "overlap_16_reference": ["MKI67", "PCNA", "TOP2A", "CCNB1", "CCNB2", "CCNA2", "CDK1", "CDC20",
                             "BIRC5", "MCM2", "MCM3", "MCM5", "CENPF", "BUB1", "RRM2", "TYMS"],
}


def load_h5(path):
    with h5py.File(path, "r") as f:
        m = f["matrix"]
        X = sparse.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=m["shape"][:])
        names = np.array([x.decode() for x in m["features"]["name"][:]])
    return X, names


def mean_score(Xl, names, genes):
    idx = [int(np.where(names == g)[0][0]) for g in genes if g in set(names)]
    if not idx:
        return np.zeros(Xl.shape[1])
    return Xl[idx, :].mean(axis=0) - Xl.mean()


def welch(t, n, col):
    a = t[col].to_numpy(dtype=float)
    b = n[col].to_numpy(dtype=float)
    if len(a) < 5 or len(b) < 5:
        return {"p": float("nan"), "delta": float("nan"), "cohen_d": float("nan")}
    _, p = stats.ttest_ind(a, b, equal_var=False)
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0)
    d = (a.mean() - b.mean()) / sd if sd > 0 else float("nan")
    return {"p": float(p), "delta": float(a.mean() - b.mean()), "cohen_d": float(d)}


def main():
    late_genes = [str(g).upper() for g in pd.read_csv(
        RES / "stage2_v2_program_proliferation_late.csv", index_col=0).index]
    late_set = set(late_genes)
    overlap = {k: [g for g in v if g in late_set] for k, v in SETS.items()}

    rows = []
    for lab, fn in FILES.items():
        X, names = load_h5(RAW / fn)
        tot = np.asarray(X.sum(axis=0)).ravel() + 1
        Xl = np.log1p(X.toarray().astype(float) / tot * 1e4)
        scores = {ct: mean_score(Xl, names, gl) for ct, gl in MARK.items()}
        S = pd.DataFrame(scores)
        ct = S.idxmax(axis=1).to_numpy()
        srt = np.sort(S.to_numpy(), axis=1)
        conf = (srt[:, -1] > 0.15) & ((srt[:, -1] - srt[:, -2]) > 0.05)
        ct = np.where(conf, ct, "unassigned")
        S["ct"] = ct
        S["sample"] = lab
        S["grp"] = lab[0]
        S["late"] = mean_score(Xl, names, late_genes)
        for k, v in SETS.items():
            S[k] = mean_score(Xl, names, v)
        rows.append(S)
        print(lab, "cells", X.shape[1], "types", dict(pd.Series(ct).value_counts()))
        del X, Xl
    D = pd.concat(rows, ignore_index=True)
    D.to_csv(RES / "stage9_independent_prolif_scores.csv", index=False, encoding="utf-8")

    records = []
    for celltype in ["all", "hepatocyte", "myeloid", "Tcell", "fibroblast", "endothelial", "unassigned"]:
        sub = D if celltype == "all" else D[D.ct == celltype]
        t, n = sub[sub.grp == "T"], sub[sub.grp == "N"]
        if len(t) < 50 or len(n) < 50:
            continue
        raw = welch(t, n, "late")
        rec = {"celltype": celltype, "n_T": int(len(t)), "n_N": int(len(n)), "raw_late": raw}
        for k in SETS:
            Zc = (sub[["late", k]] - sub[["late", k]].mean()) / sub[["late", k]].std(ddof=0)
            fit = sm.OLS(Zc["late"].to_numpy(), sm.add_constant(Zc[[k]].to_numpy())).fit()
            resid = fit.resid
            rho = float(stats.spearmanr(sub["late"].to_numpy(), sub[k].to_numpy()).statistic)
            rt = pd.Series(resid, index=sub.index).loc[t.index]
            rn = pd.Series(resid, index=sub.index).loc[n.index]
            frame = pd.DataFrame({"resid": pd.concat([rt, rn]).to_numpy(),
                                  "grp": ["T"] * len(rt) + ["N"] * len(rn)})
            pp = welch(frame[frame.grp == "T"], frame[frame.grp == "N"], "resid")
            rec[k] = {"rho": round(rho, 3), "r2": round(float(fit.rsquared), 3),
                      "residual_TvsN": pp}
        records.append(rec)
        print(celltype, "n", len(t), len(n), "raw_p", raw["p"],
              {k: (rec[k]["residual_TvsN"]["p"], rec[k]["rho"]) for k in SETS})

    out = {
        "data": "GSE326201 (2 tumour, 2 adjacent) H5 matrices",
        "programme": "stage2_v2 proliferation_late (mouse symbols upper-cased; only genes present in H5 used)",
        "overlap_with_late_programme": overlap,
        "interpretation": "independent_7 has zero overlap; p>=0.05 after residualisation means the T>N late-programme difference is explained by that independent proliferation score",
        "records": records,
    }
    (RES / "stage9_independent_prolif_scrna.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.json_normalize(records, sep=".").to_csv(
        RES / "stage9_independent_prolif_scrna.csv", index=False, encoding="utf-8")
    print("\nWrote stage9_independent_prolif_scrna.json/.csv")
    print("overlap:", json.dumps(overlap, ensure_ascii=False))


if __name__ == "__main__":
    main()
