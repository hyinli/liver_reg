#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage11 sensitivity: two alternative malignant-hepatocyte definitions."""
import json, pathlib
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats

RES = pathlib.Path(__file__).resolve().parents[1] / "results"
THR_Q95 = 0.25540465116500854
THR_3SD = 0.28413617610931396
MAL_CLUSTER = "3"


def welch(a, b, col):
    x, y = a[col].to_numpy(float), b[col].to_numpy(float)
    _, p = stats.ttest_ind(x, y, equal_var=False)
    sd = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    return {"p": float(p), "delta": float(x.mean()-y.mean()),
            "cohen_d": float((x.mean()-y.mean())/sd) if sd > 0 else None}


def residual(T, N, ctl="full_cc_score"):
    x = np.r_[T.late_score.to_numpy(float), N.late_score.to_numpy(float)]
    v = np.r_[T[ctl].to_numpy(float), N[ctl].to_numpy(float)]
    xz = (x - x.mean()) / (x.std(ddof=0) + 1e-9)
    vz = (v - v.mean()) / (v.std(ddof=0) + 1e-9)
    fit = sm.OLS(xz, sm.add_constant(vz)).fit()
    r = pd.Series(fit.resid, index=np.r_[T.index, N.index])
    f = pd.DataFrame({"resid": r.to_numpy(), "grp": ["T"]*len(T)+["N"]*len(N)})
    return {"r2": round(float(fit.rsquared), 3),
            "residual_TvsN": welch(f[f.grp=="T"], f[f.grp=="N"], "resid")}


def main():
    d = pd.read_csv(RES / "stage11_hepatocyte_cells.csv")
    d["leiden"] = d["leiden"].astype(str)
    out = {}
    # A: q95 threshold + same malignant Leiden cluster
    T = d[(d.grp=="T") & d.leiden.eq(MAL_CLUSTER) & (d.cnv_score>THR_Q95)]
    N = d[(d.grp=="N") & (d.cnv_score<=THR_Q95) & (~d.leiden.eq(MAL_CLUSTER))]
    out["cluster_q95"] = {"threshold": THR_Q95, "n_malignant": len(T), "n_adjacent": len(N),
        "raw_late": welch(T, N, "late_score"),
        "residual_tests": {c: residual(T, N, c) for c in
                           ["full_cc_score", "g2m_score", "e2f_score", "sparse7_score"]}}
    # B: cell-level CNV threshold without cluster restriction
    for name, thr in [("cell_q95", THR_Q95), ("cell_mean3sd", THR_3SD)]:
        T = d[(d.grp=="T") & (d.cnv_score>thr)]
        N = d[(d.grp=="N") & (d.cnv_score<=thr)]
        out[name] = {"threshold": thr, "n_malignant": len(T), "n_adjacent": len(N),
            "malignant_by_sample": T.groupby("sample").size().astype(int).to_dict(),
            "raw_late": welch(T, N, "late_score"),
            "residual_full_cc": residual(T, N, "full_cc_score")}
    (RES / "stage11_sensitivity_q95.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
