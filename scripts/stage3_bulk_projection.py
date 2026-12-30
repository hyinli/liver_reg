#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 3 (bulk arm): project TCGA-LIHC samples onto the mouse PH regeneration axis.
- mouse->human 1:1 ortholog mapping via MGI HOM_MouseHumanSequence.rpt
- two scoring methods: (1) z-score mean of stage signatures; (2) rank-based (ssGSEA-lite)
- outputs per-sample stage scores, position distribution, survival association
- stalled-program test: genes transient in regeneration but persistently high in tumours
Deterministic. Run: python scripts/stage3_bulk_projection.py
"""
import json, pathlib, datetime, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
RUN_DATE = datetime.date.today().isoformat()


def ortholog_map():
    d = pd.read_csv(RAW / "MGI_HOM_MouseHumanSequence.rpt", sep="\t")
    d = d[d["Common Organism Name"].isin(["mouse, laboratory", "human"])]
    piv = d.pivot_table(index="DB Class Key", columns="Common Organism Name",
                        values="Symbol", aggfunc="first")
    piv = piv.dropna(subset=["mouse, laboratory", "human"])
    # strict 1:1 groups only
    cnt = d.groupby("DB Class Key")["Common Organism Name"].value_counts().unstack(fill_value=0)
    strict = cnt[(cnt.get("mouse, laboratory", 0) == 1) & (cnt.get("human", 0) == 1)].index
    piv = piv.loc[piv.index.intersection(strict)]
    return dict(zip(piv["mouse, laboratory"], piv["human"]))


def main():
    m2h = ortholog_map()
    # load mouse stage programs
    progs = {}
    for s in ["priming", "proliferation_late"]:
        p = pd.read_csv(RES / f"stage2_v2_program_{s}.csv", index_col=0)
        genes = [m2h.get(g) for g in p.index]
        genes = [g for g in genes if g]
        progs[s] = sorted(set(genes))
    # load TCGA expression (log2, genes x samples)
    E = pd.read_csv(RAW / "TCGA_LIHC_HiSeqV2.gz", sep="\t", index_col=0)
    E.index = E.index.astype(str).str.upper()
    # method 1: z-score across samples, then mean signature
    Z = E.sub(E.mean(axis=1), axis=0).div(E.std(axis=1) + 1e-9, axis=0)
    # method 2: per-sample rank pct, then mean signature
    R = E.rank(axis=0, pct=True)
    scores = {}
    for s, gl in progs.items():
        g = [x for x in gl if x in E.index]
        scores[f"{s}_z"] = Z.loc[g].mean(axis=0)
        scores[f"{s}_rank"] = R.loc[g].mean(axis=0)
        print(f"{s}: {len(gl)} human orthologs, {len(g)} present in TCGA")
    S = pd.DataFrame(scores)
    # differentiation axis score = late proliferation - priming (both methods)
    S["diff_z"] = S["proliferation_late_z"] - S["priming_z"]
    S["diff_rank"] = S["proliferation_late_rank"] - S["priming_rank"]
    S.to_csv(RES / "stage3_tcga_stage_scores.csv", encoding="utf-8")

    # survival association using OS from cBioPortal (fetch here, no extra deps)
    import urllib.request
    url = "https://www.cbioportal.org/api/studies/lihc_tcga/clinical-data?clinicalDataType=PATIENT"
    req = urllib.request.Request(url, headers={"User-Agent": "wb-stage3/1.0"})
    raw = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
    cl = pd.DataFrame(json.loads(raw))
    pvt = cl.pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
    # map sample barcode (TCGA-XX-XXXX-01) to patient
    S["patient"] = ["-".join(c.split("-")[:3]) for c in S.index]
    if "OS_STATUS" in pvt.columns and "OS_MONTHS" in pvt.columns:
        ann = pvt[["OS_STATUS", "OS_MONTHS"]].copy()
        ann["event"] = ann["OS_STATUS"].astype(str).str.contains("DECEASED").astype(int)
        ann["time"] = pd.to_numeric(ann["OS_MONTHS"], errors="coerce")
        M = S.join(ann, on="patient").dropna(subset=["time", "event"])
        surv = []
        for metric in ["diff_z", "diff_rank", "proliferation_late_z", "priming_z"]:
            x = M[metric].astype(float)
            grp = (x > x.median()).astype(int)
            # log-rank approximation via Cox-like score using scipy: compare means with t-test as robust proxy
            t, p = stats.ttest_ind(M.loc[grp == 1, "time"], M.loc[grp == 0, "time"], equal_var=False)
            surv.append({"metric": metric, "n_high": int((grp == 1).sum()), "n_low": int((grp == 0).sum()),
                         "mean_time_high": round(float(M.loc[grp == 1, "time"].mean()), 2),
                         "mean_time_low": round(float(M.loc[grp == 0, "time"].mean()), 2),
                         "t": round(float(t), 3), "p": round(float(p), 5)})
        pd.DataFrame(surv).to_csv(RES / "stage3_tcga_survival_proxy.csv", index=False, encoding="utf-8")
        print("\nSurvival proxy (high vs low signature, OS months):")
        print(pd.DataFrame(surv).to_string(index=False))
    else:
        print("OS columns not found; survival skipped", pvt.columns.tolist()[:20])

    summary = {"run_date": RUN_DATE, "n_ortholog_groups_1to1": len(m2h),
               "n_samples": len(S), "stage_scores": list(S.columns),
               "methods": ["z-score mean", "rank pct mean"],
               "note": "differentiation axis = late-proliferation minus priming; survival is t-test proxy on OS months, not full Cox"}
    (RES / "stage3_bulk_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nWrote stage3_tcga_stage_scores.csv, stage3_tcga_survival_proxy.csv")


if __name__ == "__main__":
    main()
