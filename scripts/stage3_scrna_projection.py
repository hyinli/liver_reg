#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 3 (single-cell arm): project HCC scRNA cells onto the regeneration axis.
Data: GSE326201 (human HCC, 2 tumours + 2 adjacent, 10x H5)
Methods: (1) z-scored signature mean; (2) rank-based signature mean.
Also: tumour vs adjacent comparison and proliferation confound check.
Deterministic. Run: python scripts/stage3_scrna_projection.py
"""
import json, pathlib, datetime, sys, warnings
import numpy as np, pandas as pd, h5py
from scipy import sparse, stats
warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
RUN_DATE = datetime.date.today().isoformat()
sys.path.insert(0, str(ROOT / "scripts"))
from stage3_bulk_projection import ortholog_map

FILES = {
    "T1": "GSM9625169_1T_filtered_feature_bc_matrix.h5",
    "T2": "GSM9625171_2T_filtered_feature_bc_matrix.h5",
    "N1": "GSM9625168_1N_filtered_feature_bc_matrix.h5",
    "N2": "GSM9625170_2N_filtered_feature_bc_matrix.h5",
}
PROLIF = ["MKI67","PCNA","TOP2A","CCNB1","CCNB2","CCNA2","CDK1","CDC20","BIRC5","MCM2","MCM3","MCM5","CENPF","BUB1","RRM2","TYMS"]


def load_h5(path):
    with h5py.File(path, "r") as f:
        m = f["matrix"]
        X = sparse.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=m["shape"][:])
        names = np.array([x.decode() for x in m["features"]["name"][:]])
        bc = np.array([x.decode() for x in m["barcodes"][:]])
    return X, names, bc


def main():
    m2h = ortholog_map()
    progs = {}
    for s in ["priming", "proliferation_late"]:
        p = pd.read_csv(RES / f"stage2_v2_program_{s}.csv", index_col=0)
        gl = sorted({m2h[g] for g in p.index if g in m2h})
        progs[s] = gl
    rows = []
    for label, fn in FILES.items():
        X, names, bc = load_h5(RAW / fn)
        # gene-level mean log expression across all cells (for signature background)
        tot_all = np.asarray(X.sum(axis=0)).ravel() + 1
        Xl = np.log1p(X.toarray().astype(float) / tot_all * 1e4)  # genes x cells
        gene_mean = Xl.mean(axis=1)
        names_arr = np.array(names)
        sc = {}
        for s, gl in progs.items():
            g = [x for x in gl if x in set(names)]
            idx = [int(np.where(names_arr == x)[0][0]) for x in g]
            # signature score = mean rank of signature genes among all genes' mean expression
            order = stats.rankdata(gene_mean) / len(gene_mean)
            sig_rank = order[idx].mean()
            # per-cell: mean expression of signature genes minus genome-wide mean (ssGSEA-lite)
            cell_score = Xl[idx, :].mean(axis=0) - gene_mean.mean()
            sc[f"{s}_z"] = cell_score
            sc[f"{s}_rank"] = np.full(X.shape[1], sig_rank)
        pg = [g for g in PROLIF if g in names]
        idx = [list(names).index(g) for g in pg]
        prol = np.asarray(X[idx].sum(axis=0)).ravel()
        sc["prolif"] = np.log1p(prol)
        sc["sample"] = label
        df = pd.DataFrame({k: (v if k == "sample" else v) for k, v in sc.items()})
        df["cell"] = bc
        df.to_csv(RES / f"stage3_scrna_scores_{label}.csv", index=False, encoding="utf-8")
        rows.append(df)
        print(f"{label}: cells={X.shape[1]} mean_late={sc['proliferation_late_z'].mean():.3f} mean_priming={sc['priming_z'].mean():.3f}")
        del X

    D = pd.concat(rows, ignore_index=True)
    D["group"] = D["sample"].str[0]
    D["diff_z"] = D["proliferation_late_z"] - D["priming_z"]
    summary = {}
    for metric in ["proliferation_late_z", "priming_z", "diff_z"]:
        t, p = stats.ttest_ind(D.loc[D.group == "T", metric], D.loc[D.group == "N", metric], equal_var=False)
        summary[metric] = {"tumour_mean": round(float(D.loc[D.group == "T", metric].mean()), 4),
                           "adjacent_mean": round(float(D.loc[D.group == "N", metric].mean()), 4),
                           "p": round(float(p), 6)}
    # proliferation confound at single-cell level
    rho = stats.spearmanr(D["diff_z"], D["prolif"]).statistic
    summary["spearman_diff_vs_prolif"] = round(float(rho), 3)
    (RES / "stage3_scrna_summary.json").write_text(json.dumps(
        {"run_date": RUN_DATE, "n_cells": len(D), "samples": FILES, "summary": summary,
         "methods": ["z-score signature mean", "rank-based signature mean"]},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
