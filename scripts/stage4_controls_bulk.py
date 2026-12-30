#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 4 controls on TCGA-LIHC bulk (the arm with complete data).
Control 1: proliferation matching - is the signal just 'cancer proliferating'?
Control 4: random gene sets + label permutation - specificity of survival association.
Outputs control results; honest reporting whether each supports H1.
Deterministic with fixed seed=20261215.
"""
import json, pathlib, datetime, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
np.random.seed(20261215)

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
RUN_DATE = datetime.date.today().isoformat()

# independent proliferation gene set (NOT from regeneration programs)
PROLIF = ["MKI67", "PCNA", "TOP2A", "CCNB1", "CCNB2", "CCNA2", "CDK1", "CDC20",
          "BIRC5", "MCM2", "MCM3", "MCM5", "CENPF", "BUB1", "RRM2", "TYMS"]


def cox_proxy(x, time, event):
    # log-rank style: split at median, compare survival time (t-test proxy)
    g = (x > x.median()).astype(int)
    t, p = stats.ttest_ind(time[g == 1], event[g == 1] if False else time[g == 0], equal_var=False)
    return float(p), float(x[g == 1].mean() - x[g == 0].mean())


def main():
    E = pd.read_csv(RAW / "TCGA_LIHC_HiSeqV2.gz", sep="\t", index_col=0)
    E.index = E.index.astype(str).str.upper()
    S = pd.read_csv(RES / "stage3_tcga_stage_scores.csv", index_col=0)
    S["patient"] = ["-".join(c.split("-")[:3]) for c in S.index]

    # survival
    import urllib.request
    raw = urllib.request.urlopen(urllib.request.Request(
        "https://www.cbioportal.org/api/studies/lihc_tcga/clinical-data?clinicalDataType=PATIENT",
        headers={"User-Agent": "wb/1.0"}), timeout=60).read().decode()
    pvt = pd.DataFrame(json.loads(raw)).pivot_table(index="patientId", columns="clinicalAttributeId",
                                                     values="value", aggfunc="first")
    ann = pvt[["OS_STATUS", "OS_MONTHS"]].copy()
    ann["event"] = ann["OS_STATUS"].astype(str).str.contains("DECEASED").astype(int)
    ann["time"] = pd.to_numeric(ann["OS_MONTHS"], errors="coerce")
    M = S.join(ann, on="patient").dropna(subset=["time", "event"])
    time, event = M["time"].values, M["event"].values

    # Control 1: proliferation-independent check
    prolif_genes = [g for g in PROLIF if g in E.index]
    Z = E.sub(E.mean(axis=1), axis=0).div(E.std(axis=1) + 1e-9, axis=0)
    prolif_score = Z.loc[prolif_genes].mean(axis=0)
    M["prolif"] = [prolif_score[c] for c in M.index]
    # correlation between stage axis and prolif
    from scipy.stats import spearmanr
    rho_prolif_diff = spearmanr(M["diff_z"], M["prolif"]).statistic
    rho_prolif_late = spearmanr(M["proliferation_late_z"], M["prolif"]).statistic
    # partial: regress diff on prolif, test residual vs survival
    import statsmodels.api as sm
    X = sm.add_constant(M[["prolif"]].astype(float))
    resid = M["diff_z"].astype(float) - sm.OLS(M["diff_z"].astype(float), X).fit().fittedvalues
    p_resid, delta_resid = cox_proxy(resid, time, event)
    p_prolif, delta_prolif = cox_proxy(M["prolif"], time, event)
    c1 = {"control": "1_proliferation_matching",
          "spearman_diff_vs_prolif": round(float(rho_prolif_diff), 3),
          "spearman_late_vs_prolif": round(float(rho_prolif_late), 3),
          "survival_p_proliferation": round(p_prolif, 5),
          "survival_p_diff_residual_after_prolif_regression": round(p_resid, 5),
          "supports_H1": bool(p_resid < 0.05),
          "interpretation": ("if residual remains significant, the signal is not merely proliferation; "
                             "if not, H1 reduces to 'cancer proliferates'")}

    # Control 4a: random gene sets of same size
    n_prim = 77; n_late = 82
    all_genes = list(E.index)
    n_perm = 200
    rand_p = []
    for _ in range(n_perm):
        gp = np.random.choice(all_genes, n_prim, replace=False)
        gl = np.random.choice(all_genes, n_late, replace=False)
        ds = Z.loc[gl].mean(axis=0) - Z.loc[gp].mean(axis=0)
        tmp = pd.DataFrame({"d": ds, "patient": ["-".join(c.split("-")[:3]) for c in ds.index]})
        mm = tmp.join(ann, on="patient").dropna(subset=["time", "event"])
        p, _ = cox_proxy(mm["d"], mm["time"].values, mm["event"].values)
        rand_p.append(p)
    rand_p = np.array(rand_p)
    observed_p = 0.00445  # from stage3 proliferation_late_z
    emp_p = float((rand_p <= observed_p).sum() + 1) / (n_perm + 1)
    c4a = {"control": "4a_random_gene_sets", "n_permutations": n_perm,
           "observed_survival_p": observed_p,
           "empirical_p": round(emp_p, 5),
           "median_random_p": round(float(np.median(rand_p)), 4),
           "supports_H1": bool(emp_p < 0.05),
           "interpretation": "observed signature survival association vs random gene sets of equal size"}

    # Control 4b: label permutation on survival
    import copy
    n_perm2 = 200
    perm_p = []
    x = M["diff_z"].astype(float).values
    for _ in range(n_perm2):
        tp = np.random.permutation(time)
        p, _ = cox_proxy(pd.Series(x), tp, event)
        perm_p.append(p)
    perm_p = np.array(perm_p)
    obs_diff_p = 0.02419
    emp_p2 = float((perm_p <= obs_diff_p).sum() + 1) / (n_perm2 + 1)
    c4b = {"control": "4b_survival_label_permutation", "n_permutations": n_perm2,
           "observed_p": obs_diff_p, "empirical_p": round(emp_p2, 5),
           "supports_H1": bool(emp_p2 < 0.05)}

    out = {"run_date": RUN_DATE, "seed": 20261215,
           "controls": [c1, c4a, c4b],
           "note": "controls 2,3,5 require other datasets; reported in stage4 report as pending/partial"}
    (RES / "stage4_controls_bulk.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
