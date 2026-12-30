#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage12: bulk full cell-cycle residual control (TCGA-LIHC and TCGA-CHOL).

Uses complete MSigDB HALLMARK G2M+E2F programmes (from stage11) to residualise
the regeneration proliferation-late programme, then re-tests OS association.
Same tumour-only, within-cohort z-score pipeline for both cohorts.
Deterministic; no random seed required.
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
CONTROLS = {
    "full_cc": "full_cc_z",
    "g2m": "g2m_z",
    "e2f": "e2f_z",
    "sparse7": "sparse7_z",
    "indep_alt": "indep_alt_z",
    "overlap16": "overlap16_z",
}
SPARSE7 = ["BUB1", "CCNB1", "CENPF", "MCM2", "MCM3", "PCNA", "TYMS"]
INDEP_ALT = ["CDKN3", "KIF11", "KIF23", "AURKA", "PLK1", "CENPA", "UBE2C", "HMMR", "ASPM", "DLGAP5"]
OVERLAP16 = ["MKI67", "PCNA", "TOP2A", "CCNB1", "CCNB2", "CCNA2", "CDK1", "CDC20",
             "BIRC5", "MCM2", "MCM3", "MCM5", "CENPF", "BUB1", "RRM2", "TYMS"]


def ortholog_map():
    d = pd.read_csv(RAW / "MGI_HOM_MouseHumanSequence.rpt", sep="\t")
    d = d[d["Common Organism Name"].isin(["mouse, laboratory", "human"])]
    piv = d.pivot_table(index="DB Class Key", columns="Common Organism Name", values="Symbol", aggfunc="first").dropna()
    cnt = d.groupby("DB Class Key")["Common Organism Name"].value_counts().unstack(fill_value=0)
    strict = cnt[(cnt.get("mouse, laboratory", 0) == 1) & (cnt.get("human", 0) == 1)].index
    piv = piv.loc[piv.index.intersection(strict)]
    return dict(zip(piv["mouse, laboratory"], piv["human"]))


def clinical_time(study, cache_name):
    cache = RAW / cache_name
    if cache.exists():
        raw = cache.read_text(encoding="utf-8")
    else:
        url = f"https://www.cbioportal.org/api/studies/{study}/clinical-data?clinicalDataType=PATIENT"
        req = urllib.request.Request(url, headers={"User-Agent": "wb-stage12/1.0"})
        raw = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
        cache.write_text(raw, encoding="utf-8")
    pvt = pd.DataFrame(json.loads(raw)).pivot_table(
        index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
    ann = pvt[["OS_MONTHS"]].copy()
    ann["time"] = pd.to_numeric(ann["OS_MONTHS"], errors="coerce")
    return ann[["time"]]


def surv(frame, metric):
    M = frame.dropna(subset=["time"]).copy()
    if len(M) < 10:
        return {"n": len(M), "p": float("nan")}
    v = M[metric].to_numpy(float)
    t = M["time"].to_numpy(float)
    hi = v > np.median(v)
    if hi.sum() < 3 or (~hi).sum() < 3:
        return {"n": len(M), "p": float("nan")}
    _, p = stats.ttest_ind(t[hi], t[~hi], equal_var=False)
    return {"n": len(M), "p": float(p),
            "mean_high": float(t[hi].mean()), "mean_low": float(t[~hi].mean())}


def residual(M, ycol, xcol):
    y = M[ycol].to_numpy(float)
    x = M[xcol].to_numpy(float)
    fit = sm.OLS(y, sm.add_constant(x)).fit()
    res = pd.Series(fit.resid, index=M.index)
    return {"rho": round(float(stats.spearmanr(y, x).statistic), 3),
            "r2": round(float(fit.rsquared), 3),
            "residual_survival": surv(M.assign(_resid=res), "_resid")}


def score_cohort(name, study, path, m2h, progs, gsets):
    E = pd.read_csv(path, sep="\t", index_col=0)
    E.index = E.index.astype(str).str.upper()
    tumor = [c for c in E.columns if len(c.split("-")) >= 4 and c.split("-")[3] == "01"]
    E = E[tumor]
    Z = E.sub(E.mean(axis=1), axis=0).div(E.std(axis=1) + 1e-9, axis=0)
    R = E.rank(axis=0, pct=True)
    full = sorted(set(gsets["HALLMARK_G2M_CHECKPOINT"]) | set(gsets["HALLMARK_E2F_TARGETS"]))
    sets = {
        "late": sorted(set(g for g in (m2h.get(x) for x in progs["proliferation_late"]) if g)),
        "priming": sorted(set(g for g in (m2h.get(x) for x in progs["priming"]) if g)),
        "full_cc": full,
        "g2m": sorted(set(gsets["HALLMARK_G2M_CHECKPOINT"])),
        "e2f": sorted(set(gsets["HALLMARK_E2F_TARGETS"])),
        "sparse7": SPARSE7, "indep_alt": INDEP_ALT, "overlap16": OVERLAP16,
    }
    present = {k: len([g for g in v if g in E.index]) for k, v in sets.items()}
    S = pd.DataFrame(index=E.columns)
    for k, v in sets.items():
        g = [x for x in v if x in E.index]
        S[f"{k}_z"] = Z.loc[g].mean(axis=0)
        S[f"{k}_rank"] = R.loc[g].mean(axis=0)
    S["diff_z"] = S["late_z"] - S["priming_z"]
    S["diff_rank"] = S["late_rank"] - S["priming_rank"]
    S.insert(0, "sample", S.index)
    S.insert(0, "cohort", name)
    S["patient"] = ["-".join(c.split("-")[:3]) for c in S.index]
    S = S.join(clinical_time(study, f"cbio_{study}_clinical.txt"), on="patient")
    return S, present


def main():
    m2h = ortholog_map()
    progs = {}
    for s in ["priming", "proliferation_late"]:
        p = pd.read_csv(RES / f"stage2_v2_program_{s}.csv", index_col=0)
        progs[s] = p.index
    gsets = json.loads((RES / "stage11_cellcycle_genesets.json").read_text(encoding="utf-8"))["genes"]
    frames, out = {}, {"run_date": datetime.date.today().isoformat(),
        "data": "Xena TCGA-LIHC/CHOL HiSeqV2, tumour-only; cBioPortal OS_MONTHS",
        "cellcycle_source": "MSigDB HALLMARK_G2M_CHECKPOINT + HALLMARK_E2F_TARGETS (stage11 cache)",
        "survival_method": "median-split OS months t-test proxy, not multivariable Cox",
        "cohorts": {}}
    for name, (study, path) in COHORTS.items():
        S, present = score_cohort(name, study, path, m2h, progs, gsets)
        frames[name] = S
        coh = {"n_tumor": int(len(S)), "n_with_OS": int(S.time.notna().sum()), "genes_present": present,
               "raw_survival": {m: surv(S, m) for m in ["late_z", "diff_z", "full_cc_z", "g2m_z", "e2f_z", "sparse7_z"]},
               "residual_late_z": {}, "residual_diff_z": {}}
        for cname, col in CONTROLS.items():
            coh["residual_late_z"][cname] = residual(S, "late_z", col)
        coh["residual_diff_z"]["full_cc"] = residual(S, "diff_z", "full_cc_z")
        out["cohorts"][name] = coh
        print(name, "n", len(S), "OS", coh["n_with_OS"], "present", present)
        print("raw", json.dumps(coh["raw_survival"], ensure_ascii=False))
        print("late residual full_cc", json.dumps(coh["residual_late_z"]["full_cc"], ensure_ascii=False))
    allS = pd.concat(frames.values(), ignore_index=True)
    allS.to_csv(RES / "stage12_bulk_full_cellcycle_scores.csv", index=False, encoding="utf-8")
    (RES / "stage12_bulk_full_cellcycle.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote stage12_bulk_full_cellcycle_scores.csv / stage12_bulk_full_cellcycle.json")


if __name__ == "__main__":
    main()
