#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage21 (direction 2): sensitivity benchmark of the stage15 framework
(complete-cell-cycle 1:1 matching + expression/cycle-matched random gene-set
null + MixedLM) using independent TRUE POSITIVE controls.

Purpose: exclude "negative result caused by an over-conservative method".
Controls:
  P1  split complete-cycle halves A/B (A as matching covariate, B as target;
      and swapped) -> matched difference sensitivity.
  P2  full complete-cycle score vs mature-function-matched random gene sets
      -> random-gene null sensitivity to a strong true programme.
  P3  literature-based HCC marker set (external prior, not selected on this
      comparison) -> matched difference + random gene null.
  N1  late regeneration programme (the main hypothesis target) -> reference.
  Power: minimum detectable effect (MDE) under the observed null distribution.

Deterministic: seed 20261229.
"""
import datetime, importlib.util, json, pathlib, sys, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEED = 20261229


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def score_dense(X, genes, glist):
    ii = pd.Index(genes).get_indexer(glist)
    ii = ii[ii >= 0]
    return (X[:, ii].mean(axis=1) - X.mean(axis=1)).astype(float)


def benchmark(s15, obs, T, N, X, genes, target_genes, ctrl_col, label, n_perm=300):
    obs = obs.copy()
    obs["_y"] = score_dense(X, genes, target_genes)
    pairs, sd = s15.match_pairs(obs, T, N, ctrl_col, k=1)
    d_raw = s15.matched_diff(obs, pairs, "_y")
    st = s15.signflip_p(d_raw)
    st["n_pairs"] = len(pairs)
    st["smd_pre"] = float((obs.loc[T, ctrl_col].mean() - obs.loc[N, ctrl_col].mean()) / sd)
    mt, mn = [a for a, b in pairs], [b for a, b in pairs]
    st["smd_post"] = float((obs.loc[mt, ctrl_col].mean() - obs.loc[mn, ctrl_col].mean()) / sd)
    st["welch_p"] = float(stats.ttest_ind(obs.loc[T, "_y"], obs.loc[N, "_y"], equal_var=False).pvalue)
    c = obs[ctrl_col].to_numpy(float)
    null, _, nb = s15.matched_gene_null(X, genes, target_genes, c, n_perm=n_perm, seed=SEED)
    d_null = np.vstack([s15.matched_diff(pd.DataFrame({"y": v}), pairs, "y") for v in null])
    st["empirical_p"] = s15.empirical_p(st["mean_delta"], d_null.mean(axis=1))
    st["null_mean"] = float(d_null.mean(axis=1).mean())
    st["null_sd"] = float(d_null.mean(axis=1).std(ddof=1))
    st["z_vs_null"] = float((st["mean_delta"] - st["null_mean"]) / (st["null_sd"] + 1e-9))
    st["mde_0p05"] = float(1.96 * st["null_sd"])
    st["n_target_genes"] = len([g for g in target_genes if g in set(genes)])
    st["n_null_bins"] = nb
    log(f"{label}: " + json.dumps({k: round(v, 5) if isinstance(v, float) else v
                                  for k, v in st.items() if k in
                                  ("mean_delta", "p_signflip", "empirical_p", "z_vs_null", "smd_pre", "smd_post", "mde_0p05")}))
    return st


def main():
    s15 = load_module("stage15_mod", ROOT / "scripts" / "stage15_matched_cc_control.py")
    s11 = load_module("stage11_mod", ROOT / "scripts" / "stage11_precise_hepatocyte_cc.py")
    obs = pd.read_csv(RES / "stage11_hepatocyte_cells.csv")
    adata = s11.load_hepatocytes()
    X = np.asarray(adata.X, dtype=np.float32)
    genes = np.asarray(adata.var_names)
    T = obs.index[obs["malignant"].astype(bool)].to_numpy()
    N = obs.index[(obs["grp"] == "N") & (obs["cnv_score"] <= 0.28413617610931396) &
                  (obs["leiden"].astype(str) != "3")].to_numpy()
    js = json.loads((RES / "stage11_cellcycle_genesets.json").read_text(encoding="utf-8"))["genes"]
    gset = set(genes)
    cc = sorted((set(js["HALLMARK_G2M_CHECKPOINT"]) | set(js["HALLMARK_E2F_TARGETS"])) & gset)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(cc))
    ccA = sorted(cc[i] for i in perm[:len(cc)//2])
    ccB = sorted(cc[i] for i in perm[len(cc)//2:])

    # mature hepatocyte function set (non-overlapping with complete cell cycle)
    mature = ["ALB", "TTR", "APOA1", "APOA2", "APOB", "FGA", "FGB", "FGG", "HP",
              "SERPINA1", "TF", "CYP2E1", "CYP1A2", "CYP3A4", "ASGR1", "SLC2A2",
              "G6PC", "PCK1", "CPS1", "OTC", "GLS2", "HAO1"]
    mature = [g for g in mature if g not in set(cc) and g in gset]
    # external prior HCC markers (not selected on this dataset comparison)
    hcc_markers = ["AFP", "GPC3", "SALL4", "DLK1", "H19", "LIN28B", "MAB21L1",
                   "LAMA1", "SPINK1", "CEACAM5", "FGF19", "CCND1", "MYC", "TERT"]
    hcc_markers = [g for g in hcc_markers if g in gset]

    out = {"run_date": datetime.date.today().isoformat(), "seed": SEED,
           "n_cells": {"T": len(T), "N": len(N)}, "n_cc": len(cc),
           "n_ccA": len(ccA), "n_ccB": len(ccB), "n_mature": len(mature),
           "n_hcc_markers": len(hcc_markers), "tests": {}}
    # scores used as matching covariates
    obs["ccA"] = score_dense(X, genes, ccA)
    obs["ccB"] = score_dense(X, genes, ccB)
    obs["mature"] = score_dense(X, genes, mature)
    out["tests"]["P1_splitcycle_A_matched_B_target"] = benchmark(
        s15, obs, T, N, X, genes, ccB, "ccA", "P1 A->B")
    out["tests"]["P1_splitcycle_B_matched_A_target"] = benchmark(
        s15, obs, T, N, X, genes, ccA, "ccB", "P1 B->A")
    out["tests"]["P2_fullcycle_vs_mature_matched_null"] = benchmark(
        s15, obs, T, N, X, genes, cc, "mature", "P2 fullCC vs mature-null")
    out["tests"]["P3_hcc_markers_vs_fullcc"] = benchmark(
        s15, obs, T, N, X, genes, hcc_markers, "full_cc_score", "P3 HCC markers")

    (RES / "stage21_positive_control_benchmark.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log("wrote stage21_positive_control_benchmark.json")


if __name__ == "__main__":
    main()
