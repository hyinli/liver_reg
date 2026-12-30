#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 10: other-cancer control with TCGA-CHOL (cholangiocarcinoma).

Question: is the regenerated proliferation-late programme and its survival
association specific to HCC, or shared by another liver cancer? Uses the same
mouse PH programmes, 1:1 ortholog mapping, and Xena HiSeqV2 scale as stage3.
Deterministic; no random sampling.
"""
import json, pathlib, urllib.request, warnings, datetime
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm
warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
COHORTS = {
    "LIHC": ("lihc_tcga", RAW / "TCGA_LIHC_HiSeqV2.gz"),
    "CHOL": ("chol_tcga", RAW / "TCGA_CHOL_HiSeqV2.gz"),
}
INDEP7 = ["BUB1", "CCNB1", "CENPF", "MCM2", "MCM3", "PCNA", "TYMS"]


def ortholog_map():
    d = pd.read_csv(RAW / "MGI_HOM_MouseHumanSequence.rpt", sep="\t")
    d = d[d["Common Organism Name"].isin(["mouse, laboratory", "human"])]
    piv = d.pivot_table(index="DB Class Key", columns="Common Organism Name",
                        values="Symbol", aggfunc="first").dropna()
    cnt = d.groupby("DB Class Key")["Common Organism Name"].value_counts().unstack(fill_value=0)
    strict = cnt[(cnt.get("mouse, laboratory", 0) == 1) & (cnt.get("human", 0) == 1)].index
    piv = piv.loc[piv.index.intersection(strict)]
    return dict(zip(piv["mouse, laboratory"], piv["human"]))


def clinical_time(study):
    url = f"https://www.cbioportal.org/api/studies/{study}/clinical-data?clinicalDataType=PATIENT"
    req = urllib.request.Request(url, headers={"User-Agent": "wb-stage10/1.0"})
    raw = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
    pvt = pd.DataFrame(json.loads(raw)).pivot_table(
        index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
    ann = pvt[["OS_MONTHS"]].copy()
    ann["time"] = pd.to_numeric(ann["OS_MONTHS"], errors="coerce")
    return ann[["time"]]


def score_cohort(name, study, path, m2h, progs):
    E = pd.read_csv(path, sep="\t", index_col=0)
    E.index = E.index.astype(str).str.upper()
    tumor = [c for c in E.columns if len(c.split("-")) >= 4 and c.split("-")[3] == "01"]
    E = E[tumor]
    Z = E.sub(E.mean(axis=1), axis=0).div(E.std(axis=1) + 1e-9, axis=0)
    R = E.rank(axis=0, pct=True)
    out = {}
    present = {}
    for pname, gl in progs.items():
        g = sorted(set(x for x in gl if x in E.index))
        present[pname] = len(g)
        out[f"{pname}_z"] = Z.loc[g].mean(axis=0)
        out[f"{pname}_rank"] = R.loc[g].mean(axis=0)
        out[f"{pname}_raw"] = E.loc[g].mean(axis=0)
    out["diff_z"] = out["proliferation_late_z"] - out["priming_z"]
    out["diff_rank"] = out["proliferation_late_rank"] - out["priming_rank"]
    out["diff_raw"] = out["proliferation_late_raw"] - out["priming_raw"]
    g7 = [g for g in INDEP7 if g in E.index]
    out["indep7_z"] = Z.loc[g7].mean(axis=0)
    # residual of late programme after independent proliferation
    fit = sm.OLS(out["proliferation_late_z"].to_numpy(),
                 sm.add_constant(out["indep7_z"].to_numpy())).fit()
    out["late_resid_indep7"] = pd.Series(fit.resid, index=E.columns)
    S = pd.DataFrame(out)
    S.insert(0, "sample", S.index)
    S.insert(0, "cohort", name)
    S["patient"] = ["-".join(c.split("-")[:3]) for c in S.index]
    S = S.join(clinical_time(study), on="patient")
    return S, present, float(fit.rsquared)


def surv_p(frame, metric):
    M = frame.dropna(subset=["time"]).copy()
    if len(M) < 10:
        return {"n": len(M), "p": float("nan")}
    v = M[metric].to_numpy(dtype=float)
    t = M["time"].to_numpy(dtype=float)
    hi = v > np.median(v)
    if hi.sum() < 3 or (~hi).sum() < 3:
        return {"n": len(M), "p": float("nan")}
    _, p = stats.ttest_ind(t[hi], t[~hi], equal_var=False)
    return {"n": len(M), "p": float(p),
            "mean_high": float(t[hi].mean()), "mean_low": float(t[~hi].mean())}


def compare(a, b, metric):
    x = a[metric].to_numpy(dtype=float)
    y = b[metric].to_numpy(dtype=float)
    _, p = stats.ttest_ind(x, y, equal_var=False)
    sd = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2.0)
    return {"LIHC_mean": float(x.mean()), "CHOL_mean": float(y.mean()),
            "delta": float(x.mean() - y.mean()),
            "cohen_d": float((x.mean() - y.mean()) / sd) if sd > 0 else None,
            "p": float(p)}


def main():
    m2h = ortholog_map()
    progs = {}
    for s in ["priming", "proliferation_late"]:
        p = pd.read_csv(RES / f"stage2_v2_program_{s}.csv", index_col=0)
        progs[s] = sorted(set(g for g in (m2h.get(x) for x in p.index) if g))
    results, frames, present, r2 = {}, {}, {}, {}
    for name, (study, path) in COHORTS.items():
        S, present[name], r2[name] = score_cohort(name, study, path, m2h, progs)
        frames[name] = S
        results[name] = {
            "n_tumor": int(len(S)),
            "genes_present": present[name],
            "indep7_r2": r2[name],
            "survival": {m: surv_p(S, m) for m in
                         ["proliferation_late_z", "priming_z", "diff_z", "late_resid_indep7"]},
        }
        print(name, "n", len(S), "genes", present[name], "r2", r2[name])
        print(json.dumps(results[name]["survival"], ensure_ascii=False))
    allS = pd.concat(frames.values(), ignore_index=True)
    allS.to_csv(RES / "stage10_other_cancer_scores.csv", index=False, encoding="utf-8")
    comp = {m: compare(frames["LIHC"], frames["CHOL"], m) for m in
            ["proliferation_late_raw", "priming_raw", "diff_raw", "indep7_z"]}
    out = {
        "run_date": datetime.date.today().isoformat(),
        "question": "HCC specificity of regeneration late programme vs TCGA-CHOL",
        "data": "Xena TCGA LIHC/CHOL HiSeqV2; cBioPortal OS_MONTHS; tumour samples only (barcode -01)",
        "indep7": INDEP7,
        "cohorts": results,
        "LIHC_vs_CHOL": comp,
        "interpretation": "If CHOL shows comparable late-programme level and/or survival association, the signal is not HCC-specific",
    }
    (RES / "stage10_other_cancer_control.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nLIHC vs CHOL:", json.dumps(comp, ensure_ascii=False))
    print("Wrote stage10_other_cancer_scores.csv / stage10_other_cancer_control.json")


if __name__ == "__main__":
    main()
