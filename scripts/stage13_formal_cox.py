#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage13: formal Cox survival models replacing the median-split t-test proxy.

Inputs are the stage12 tumour-only expression scores and cached cBioPortal
patient-level clinical data. Continuous variables are z-scores from stage12;
AGE is scaled per 10 years. OS_MONTHS==0 is clipped to 0.1 month for fitting.
Deterministic; no random seed required.
"""
import json, pathlib, warnings, datetime
import numpy as np, pandas as pd
from scipy import stats
from lifelines import CoxPHFitter
warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
CLIN = {"LIHC": "cbio_lihc_tcga_clinical.txt", "CHOL": "cbio_chol_tcga_clinical.txt"}


def stage_num(x):
    if pd.isna(x):
        return np.nan
    s = str(x)
    if "IV" in s:
        return 4.0
    if "III" in s:
        return 3.0
    if "II" in s:
        return 2.0
    if "I" in s:
        return 1.0
    return np.nan


def grade_num(x):
    if pd.isna(x):
        return np.nan
    s = str(x)
    return float(s[1]) if len(s) > 1 and s[1].isdigit() else np.nan


def clinical(study):
    raw = (RAW / CLIN[study]).read_text(encoding="utf-8")
    pvt = pd.DataFrame(json.loads(raw)).pivot_table(
        index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
    d = pvt[["OS_MONTHS", "OS_STATUS", "AGE", "SEX", "AJCC_PATHOLOGIC_TUMOR_STAGE", "GRADE"]].copy()
    d["time"] = pd.to_numeric(d["OS_MONTHS"], errors="coerce").clip(lower=0.1)
    d["event"] = d["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    d["age10"] = pd.to_numeric(d["AGE"], errors="coerce") / 10.0
    d["male"] = d["SEX"].astype(str).eq("Male").astype(float)
    d["stage"] = pvt["AJCC_PATHOLOGIC_TUMOR_STAGE"].map(stage_num)
    d["grade"] = pvt["GRADE"].map(grade_num)
    return d[["time", "event", "age10", "male", "stage", "grade"]]


def fit_one(df, cols, name, cohort):
    sub = df[["time", "event"] + cols].dropna().copy()
    if len(sub) < 10 or sub.event.sum() < 5:
        return None
    cph = CoxPHFitter()
    cph.fit(sub, duration_col="time", event_col="event")
    s = cph.summary
    recs = []
    for term in cols:
        recs.append({"cohort": cohort, "model": name, "term": term,
                     "hr": float(s.loc[term, "exp(coef)"]),
                     "ci_low": float(s.loc[term, "exp(coef) lower 95%"]),
                     "ci_high": float(s.loc[term, "exp(coef) upper 95%"]),
                     "p": float(s.loc[term, "p"]),
                     "n": int(len(sub)), "events": int(sub.event.sum()),
                     "concordance": float(cph.concordance_index_)})
    return recs, sub


def main():
    scores = pd.read_csv(RES / "stage12_bulk_full_cellcycle_scores.csv")
    rows, models = [], {}
    for cohort in ["LIHC", "CHOL"]:
        S = scores[scores.cohort == cohort].drop(columns=["time"], errors="ignore").copy()
        C = clinical(cohort)
        M = S.join(C, on="patient")
        # residual of late programme after complete cell cycle, fitted within cohort
        x = M["full_cc_z"].to_numpy(float)
        y = M["late_z"].to_numpy(float)
        sl, ic = np.polyfit(x, y, 1)
        M["late_resid_fullcc"] = y - (sl*x + ic)
        specs = [
            ("late_univar", ["late_z"]),
            ("fullcc_univar", ["full_cc_z"]),
            ("late_plus_fullcc", ["late_z", "full_cc_z"]),
            ("late_resid", ["late_resid_fullcc"]),
            ("late_adj_basic", ["late_z", "age10", "male", "stage", "grade"]),
            ("late_resid_adj_basic", ["late_resid_fullcc", "age10", "male", "stage", "grade"]),
        ]
        models[cohort] = {}
        for name, cols in specs:
            out = fit_one(M, cols, name, cohort)
            if out is None:
                continue
            recs, sub = out
            rows.extend(recs)
            models[cohort][name] = {
                "n": int(len(sub)), "events": int(sub.event.sum()),
                "concordance": float(recs[0]["concordance"]),
                "terms": {r["term"]: {"hr": r["hr"], "ci": [r["ci_low"], r["ci_high"]], "p": r["p"]} for r in recs}}
        print(cohort, "done", {k: v["n"] for k, v in models[cohort].items()})
    R = pd.DataFrame(rows)
    R.to_csv(RES / "stage13_cox_models.csv", index=False, encoding="utf-8")
    summary = {"run_date": datetime.date.today().isoformat(),
               "method": "CoxPH via lifelines; OS_MONTHS clipped at 0.1; age per 10 years; stage/grade ordinal",
               "models": models}
    (RES / "stage13_cox_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(R[["cohort", "model", "term", "hr", "p", "n", "events"]].to_string(index=False))


if __name__ == "__main__":
    main()
