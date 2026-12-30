#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage14: independent HCC scRNA cohort (GSE125449) validation.

The cohort contains HCC and iCCA tumour specimens but no non-tumour hepatocyte
population. Therefore this is a partial independent validation: it tests whether
the regeneration proliferation-late programme in malignant HCC cells is
independent of the complete MSigDB G2M+E2F programme, and compares HCC malignant
cells with iCCA malignant cells and with non-malignant HPC-like cells.

Deterministic; no random sampling. All score definitions match stage11 where
possible. PMID: 31588021.
"""
import gzip
import json
import pathlib
import re
import sys
import warnings
import datetime
import numpy as np
import pandas as pd
from scipy import io as sio, sparse, stats
import statsmodels.api as sm

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
FILES = {
    1: {
        "matrix": "GSE125449_Set1_matrix.mtx.gz",
        "genes": "GSE125449_Set1_genes.tsv.gz",
        "barcodes": "GSE125449_Set1_barcodes.tsv.gz",
        "samples": "GSE125449_Set1_samples.txt.gz",
        "meta": "GSE125449-GPL18573_series_matrix.txt.gz",
    },
    2: {
        "matrix": "GSE125449_Set2_matrix.mtx.gz",
        "genes": "GSE125449_Set2_genes.tsv.gz",
        "barcodes": "GSE125449_Set2_barcodes.tsv.gz",
        "samples": "GSE125449_Set2_samples.txt.gz",
        "meta": "GSE125449-GPL20301_series_matrix.txt.gz",
    },
}


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def sample_cancer_map():
    out = {}
    for setno, f in FILES.items():
        txt = gzip.open(RAW / f["meta"], "rt", encoding="utf-8", errors="replace").read()
        lines = txt.splitlines()
        titles = [x.strip('"') for x in next(l for l in lines if l.startswith("!Sample_title")).split("\t")[1:]]
        chars = [x.strip('"') for x in next(l for l in lines if l.startswith("!Sample_characteristics_ch1") and "cancer type" in l).split("\t")[1:]]
        for title, c in zip(titles, chars):
            if "Hepatocellular carcinoma" in c:
                out[title] = "HCC"
            elif "Intrahepatic cholangiocarcinoma" in c:
                out[title] = "ICC"
            else:
                out[title] = "UNKNOWN"
        log(f"set{setno}: {len(titles)} samples mapped from GEO series matrix")
    return out


def read_symbols(setno):
    f = FILES[setno]
    d = pd.read_csv(RAW / f["genes"], sep="\t", header=None,
                    names=["ensembl", "symbol"], dtype=str, compression="gzip")
    return d["symbol"].fillna("").astype(str).to_numpy()


def ortholog_map():
    d = pd.read_csv(RAW / "MGI_HOM_MouseHumanSequence.rpt", sep="\t")
    d = d[d["Common Organism Name"].isin(["mouse, laboratory", "human"])]
    piv = d.pivot_table(index="DB Class Key", columns="Common Organism Name",
                        values="Symbol", aggfunc="first").dropna()
    cnt = d.groupby("DB Class Key")["Common Organism Name"].value_counts().unstack(fill_value=0)
    strict = cnt[(cnt.get("mouse, laboratory", 0) == 1) & (cnt.get("human", 0) == 1)].index
    piv = piv.loc[piv.index.intersection(strict)]
    return dict(zip(piv["mouse, laboratory"], piv["human"]))


def signatures(common):
    js = json.loads((RES / "stage11_cellcycle_genesets.json").read_text(encoding="utf-8"))["genes"]
    g2m, e2f = set(js["HALLMARK_G2M_CHECKPOINT"]), set(js["HALLMARK_E2F_TARGETS"])
    full = g2m | e2f
    m2h = ortholog_map()
    late_mouse = pd.read_csv(RES / "stage2_v2_program_proliferation_late.csv", index_col=0).index
    prime_mouse = pd.read_csv(RES / "stage2_v2_program_priming.csv", index_col=0).index
    late = set(m2h.get(str(x)) for x in late_mouse)
    prime = set(m2h.get(str(x)) for x in prime_mouse)
    late.discard(None)
    prime.discard(None)
    sparse7 = {"BUB1", "CCNB1", "CENPF", "MCM2", "MCM3", "PCNA", "TYMS"}
    sigs = {
        "late_human": sorted(late),
        "priming_human": sorted(prime),
        "full_cc": sorted(full),
        "g2m": sorted(g2m),
        "e2f": sorted(e2f),
        "sparse7": sorted(sparse7),
    }
    present = {k: sorted(set(v) & set(common)) for k, v in sigs.items()}
    log("signature sizes (present): " + json.dumps({k: len(v) for k, v in present.items()}))
    log("full_cc overlap late: " + str(len(set(present["full_cc"]) & set(present["late_human"]))))
    return present


def load_set(setno, common, cmap):
    f = FILES[setno]
    with gzip.open(RAW / f["matrix"], "rb") as fh:
        X = sio.mmread(fh).tocsc()
    genes = read_symbols(setno)
    if X.shape[0] != len(genes):
        raise RuntimeError(f"set{setno}: gene/matrix row mismatch")
    totals = np.asarray(X.sum(axis=0)).ravel()

    u, inv = np.unique(genes, return_inverse=True)
    if len(u) < len(genes):
        agg = sparse.csr_matrix(
            (np.ones(len(genes), dtype=np.float32), (inv, np.arange(len(genes)))),
            shape=(len(u), len(genes)),
        )
        X = agg @ X
        log(f"set{setno}: aggregated {len(genes)-len(u)} duplicated gene symbols")
    cidx = pd.Index(u).get_indexer(common)
    if (cidx < 0).any():
        raise RuntimeError(f"set{setno}: missing common genes")

    barcodes = pd.read_csv(RAW / f["barcodes"], sep="\t", header=None, dtype=str)[0].to_numpy()
    ann = pd.read_csv(RAW / f["samples"], sep="\t", dtype=str)
    if not np.array_equal(barcodes, ann["Cell Barcode"].to_numpy()):
        ann = ann.set_index("Cell Barcode").loc[barcodes].reset_index()
    keep = ann["Type"].isin(["Malignant cell", "HPC-like"]).to_numpy()
    Xc = X[cidx, :][:, keep].toarray().astype(np.float32)
    Xc = np.log1p(Xc / np.maximum(totals[keep], 1.0)[None, :] * 1e4).T
    obs = ann.loc[keep, ["Sample", "Cell Barcode", "Type"]].copy()
    obs.columns = ["sample", "barcode", "celltype"]
    obs["set"] = setno
    obs["cancer"] = obs["sample"].map(cmap).fillna("UNKNOWN")
    obs["group"] = np.where(
        obs["celltype"].eq("Malignant cell"), obs["cancer"] + "_MAL", obs["cancer"] + "_HPC"
    )
    p = obs["sample"].str.extract(r"P(\d+)", expand=False)
    obs["patient"] = p.astype(float).astype("Int64")
    obs["patient_id"] = obs["cancer"] + "_P" + obs["patient"].astype(str)
    log(f"set{setno}: selected {len(obs)} cells; groups=" + json.dumps(obs["group"].value_counts().to_dict()))
    return obs, Xc


def score(X, common, genes, name):
    idx = pd.Index(common).get_indexer(genes)
    idx = idx[idx >= 0]
    if len(idx) == 0:
        return np.zeros(X.shape[0], dtype=float)
    return (X[:, idx].mean(axis=1) - X.mean(axis=1)).astype(float)


def welch(a, b, col):
    x, y = a[col].to_numpy(float), b[col].to_numpy(float)
    if len(x) < 5 or len(y) < 5:
        return {"p": None, "delta": None, "cohen_d": None, "n1": len(x), "n2": len(y)}
    _, p = stats.ttest_ind(x, y, equal_var=False)
    sd = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    return {
        "p": float(p),
        "delta": float(x.mean() - y.mean()),
        "cohen_d": float((x.mean() - y.mean()) / sd) if sd > 0 else None,
        "n1": len(x), "n2": len(y),
    }


def patient_welch(df, g1, g2, col):
    g = df.groupby(["group", "patient_id"], observed=True)[col].mean().reset_index()
    a, b = g[g["group"] == g1], g[g["group"] == g2]
    if len(a) < 3 or len(b) < 3:
        return {"p": None, "delta": None, "cohen_d": None, "n1_patients": len(a), "n2_patients": len(b)}
    x, y = a[col].to_numpy(float), b[col].to_numpy(float)
    _, p = stats.ttest_ind(x, y, equal_var=False)
    sd = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    return {
        "p": float(p), "delta": float(x.mean() - y.mean()),
        "cohen_d": float((x.mean() - y.mean()) / sd) if sd > 0 else None,
        "n1_patients": len(a), "n2_patients": len(b),
    }


def paired_patient(df, g1, g2, col):
    g = df.groupby(["group", "patient_id"], observed=True)[col].mean().reset_index()
    w = g.pivot(index="patient_id", columns="group", values=col)
    if g1 not in w or g2 not in w:
        return {"p": None, "mean_delta": None, "cohen_dz": None, "n_pairs": 0}
    w = w[[g1, g2]].dropna()
    d = (w[g1] - w[g2]).to_numpy(float)
    if len(d) < 5:
        return {"p": None, "mean_delta": None, "cohen_dz": None, "n_pairs": len(d)}
    _, p = stats.ttest_1samp(d, 0)
    return {
        "p": float(p), "mean_delta": float(d.mean()),
        "cohen_dz": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else None,
        "n_pairs": len(d),
    }


def residual_analysis(df, ctrl, late_col="late_human_score"):
    sub = df[[late_col, ctrl, "group", "patient_id"]].dropna().copy()
    x = sub[ctrl].to_numpy(float)
    y = sub[late_col].to_numpy(float)
    xz = (x - x.mean()) / (x.std(ddof=0) + 1e-9)
    yz = (y - y.mean()) / (y.std(ddof=0) + 1e-9)
    fit = sm.OLS(yz, sm.add_constant(xz)).fit()
    sub["resid"] = fit.resid.astype(float)
    return {
        "rho": float(stats.spearmanr(x, y).statistic),
        "r2": float(fit.rsquared),
        "residual_variance_ratio": float(1 - fit.rsquared),
        "cell_HCC_MAL_vs_ICC_MAL": welch(sub[sub.group == "HCC_MAL"], sub[sub.group == "ICC_MAL"], "resid"),
        "patient_HCC_MAL_vs_ICC_MAL": patient_welch(sub, "HCC_MAL", "ICC_MAL", "resid"),
        "cell_HCC_MAL_vs_HCC_HPC": welch(sub[sub.group == "HCC_MAL"], sub[sub.group == "HCC_HPC"], "resid"),
        "patient_HCC_MAL_vs_HCC_HPC": patient_welch(sub, "HCC_MAL", "HCC_HPC", "resid"),
        "paired_patient_HCC_MAL_vs_HCC_HPC": paired_patient(sub, "HCC_MAL", "HCC_HPC", "resid"),
    }


def main():
    log(f"python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__}")
    cmap = sample_cancer_map()
    s1, s2 = read_symbols(1), read_symbols(2)
    common = sorted(set(s1) & set(s2))
    log(f"common gene symbols across sets: {len(common)}")
    sigs = signatures(common)
    obs1, X1 = load_set(1, common, cmap)
    obs2, X2 = load_set(2, common, cmap)
    obs = pd.concat([obs1, obs2], ignore_index=True)
    X = np.vstack([X1, X2])
    for key, genes in sigs.items():
        obs[key + "_score"] = score(X, common, genes, key)
    obs["late_prime_diff_score"] = obs["late_human_score"] - obs["priming_human_score"]

    hcc = obs[obs.group == "HCC_MAL"]
    hcc_x = hcc["full_cc_score"].to_numpy(float)
    hcc_y = hcc["late_human_score"].to_numpy(float)
    hcc_rho = float(stats.spearmanr(hcc_x, hcc_y).statistic)
    hcc_fit = sm.OLS((hcc_y - hcc_y.mean()) / (hcc_y.std(ddof=0) + 1e-9),
                     sm.add_constant((hcc_x - hcc_x.mean()) / (hcc_x.std(ddof=0) + 1e-9))).fit()

    raw = {
        "cell_HCC_MAL_vs_ICC_MAL": welch(obs[obs.group == "HCC_MAL"], obs[obs.group == "ICC_MAL"], "late_human_score"),
        "patient_HCC_MAL_vs_ICC_MAL": patient_welch(obs, "HCC_MAL", "ICC_MAL", "late_human_score"),
        "cell_HCC_MAL_vs_HCC_HPC": welch(obs[obs.group == "HCC_MAL"], obs[obs.group == "HCC_HPC"], "late_human_score"),
        "patient_HCC_MAL_vs_HCC_HPC": patient_welch(obs, "HCC_MAL", "HCC_HPC", "late_human_score"),
        "fullcc_cell_HCC_MAL_vs_ICC_MAL": welch(obs[obs.group == "HCC_MAL"], obs[obs.group == "ICC_MAL"], "full_cc_score"),
        "fullcc_patient_HCC_MAL_vs_ICC_MAL": patient_welch(obs, "HCC_MAL", "ICC_MAL", "full_cc_score"),
        "patient_paired_HCC_MAL_vs_HCC_HPC": paired_patient(obs, "HCC_MAL", "HCC_HPC", "late_human_score"),
    }
    residual = {
        "full_cc": residual_analysis(obs, "full_cc_score"),
        "g2m": residual_analysis(obs, "g2m_score"),
        "e2f": residual_analysis(obs, "e2f_score"),
        "sparse7": residual_analysis(obs, "sparse7_score"),
        "priming": residual_analysis(obs, "priming_human_score"),
    }
    counts = obs.groupby(["group", "patient_id"], observed=True).size().reset_index(name="n_cells")
    counts.to_csv(RES / "stage14_gse125449_sample_counts.csv", index=False, encoding="utf-8")
    obs.to_csv(RES / "stage14_gse125449_cells.csv", index=False, encoding="utf-8")

    out = {
        "run_date": datetime.date.today().isoformat(),
        "dataset": "GSE125449 (PMID 31588021); Set1+Set2 processed matrices; 19 primary liver tumours",
        "scope": "partial independent validation: no non-tumour hepatocytes in this cohort",
        "cell_filter": "Type in {Malignant cell, HPC-like}; HPC-like is non-malignant by GEO/paper annotation",
        "common_genes": len(common),
        "signature_sizes": {k: len(v) for k, v in sigs.items()},
        "fullcc_overlap_late": len(set(sigs["full_cc"]) & set(sigs["late_human"])),
        "n_cells_by_group": obs["group"].value_counts().to_dict(),
        "n_patients_by_group": obs.groupby("group", observed=True)["patient_id"].nunique().to_dict(),
        "HCC_MAL_late_vs_fullcc": {
            "spearman_rho": hcc_rho, "r2": float(hcc_fit.rsquared),
            "residual_variance_ratio": float(1 - hcc_fit.rsquared),
        },
        "raw_comparisons": raw,
        "residual_comparisons": residual,
        "limitations": [
            "no non-tumour hepatocyte comparator; HCC_MAL vs HCC_HPC is exploratory and cell-identity confounded",
            "patient-level tests have small n; p values are descriptive not definitive",
            "processing platform differs between Set1 and Set2; common-gene harmonisation used",
            "regeneration late score is a module score, not a full projection onto GSE6998 pseudotime",
        ],
    }
    (RES / "stage14_gse125449_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log("HCC_MAL late vs fullcc: " + json.dumps(out["HCC_MAL_late_vs_fullcc"]))
    log("raw: " + json.dumps(raw))
    for k, v in residual.items():
        log(f"residual[{k}]: " + json.dumps(v))
    log("wrote stage14_gse125449_results.json and stage14_gse125449_cells.csv")


if __name__ == "__main__":
    main()
