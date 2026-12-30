#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage19: is the termination/return metabolic programme a cohort- or
microenvironment-driven artefact?

Three checks on already-downloaded public data (no new downloads):
 A. Regeneration side (GSE243302): are the 178 'termination' genes truly
    termination-specific inductions, or proliferation-suppressed genes that
    rebound above baseline after proliferation ends?
 B. Gene-set splitting by 72h direction (rebound vs late-up) across three
    independent scRNA cohorts (GSE326201, GSE125449, GSE189903), with
    complete-cell-cycle 1:1 matching.
 C. Cohort composition: mature-hepatocyte function score and per-cohort
    detectability of the programme, to explain replication discordance.

Deterministic: seed 20261229.
"""
import datetime, gzip, importlib.util, json, pathlib, sys, warnings
import numpy as np, pandas as pd
from scipy import io as sio, sparse, stats
warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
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


def matched_delta(s15, obs, T, N, ctrl, y):
    pairs, sd = s15.match_pairs(obs, T, N, ctrl, k=1)
    d = s15.matched_diff(obs, pairs, y)
    st = s15.signflip_p(d)
    st["smd_pre"] = float((obs.loc[T, ctrl].mean() - obs.loc[N, ctrl].mean()) / sd)
    mt, mn = [a for a, b in pairs], [b for a, b in pairs]
    st["smd_post"] = float((obs.loc[mt, ctrl].mean() - obs.loc[mn, ctrl].mean()) / sd)
    st["n_pairs"] = len(pairs)
    st["welch_p"] = float(stats.ttest_ind(obs.loc[T, y], obs.loc[N, y], equal_var=False).pvalue)
    return st


def main():
    s15 = load_module("stage15_mod", ROOT / "scripts" / "stage15_matched_cc_control.py")
    s14 = load_module("stage14_mod", ROOT / "scripts" / "stage14_gse125449_validation.py")
    s16 = load_module("stage16_mod", ROOT / "scripts" / "stage16_gse189903_validation.py")
    s11 = load_module("stage11_mod", ROOT / "scripts" / "stage11_precise_hepatocyte_cc.py")
    out = {"run_date": datetime.date.today().isoformat(), "seed": SEED}

    # ---------- A. Regeneration side ----------
    M = pd.read_csv(RES / "stage18_timepoint_expression.csv", index_col=0)
    m2h = s11.ortholog_map()
    late_mean = M[["7d", "14d", "21d"]].mean(axis=1)
    m_genes = sorted(M.index[((late_mean - M["72h"]) > 0.4) & (late_mean > 1.0) &
                             ((late_mean - M["control"]) > 0.3)])
    d72 = M.loc[m_genes, "72h"] - M.loc[m_genes, "control"]
    dlate = late_mean.loc[m_genes] - M.loc[m_genes, "control"]
    fc = late_mean.loc[m_genes] - M.loc[m_genes, "72h"]
    # random gene null of same size from expressed genes
    pool = M.index[M["control"] > 1.0]
    rng = np.random.default_rng(SEED)
    n_perm = 10000
    r72 = np.empty(n_perm); rlate = np.empty(n_perm); rcorr = np.empty(n_perm)
    for b in range(n_perm):
        g = rng.choice(pool.to_numpy(), size=len(m_genes), replace=False)
        a = M.loc[g, "72h"] - M.loc[g, "control"]
        c = M.loc[g, ["7d", "14d", "21d"]].mean(axis=1) - M.loc[g, "control"]
        r72[b] = (a < 0).mean()
        rlate[b] = (c > 0.3).mean()
        rcorr[b] = np.corrcoef(a, c)[0, 1]
    obs_frac72 = float((d72 < 0).mean())
    obs_fraclate = float((dlate > 0.3).mean())
    obs_corr = float(np.corrcoef(d72, fc)[0, 1])
    out["A_regeneration"] = {
        "n_mouse_genes": len(m_genes),
        "frac_72h_below_control": obs_frac72,
        "null_mean_frac_72h_below_control": float(r72.mean()),
        "p_frac_72h_below_control": float((1 + np.sum(r72 >= obs_frac72)) / (n_perm + 1)),
        "median_d72": float(d72.median()),
        "median_dlate_vs_control": float(dlate.median()),
        "frac_late_above_control_0p3": obs_fraclate,
        "null_mean_frac_late_above_control_0p3": float(rlate.mean()),
        "p_frac_late_above_control_0p3": float((1 + np.sum(rlate >= obs_fraclate)) / (n_perm + 1)),
        "corr_d72_vs_fc": obs_corr,
        "null_mean_corr_d72_vs_fc": float(rcorr.mean()),
        "p_corr_more_negative": float((1 + np.sum(rcorr <= obs_corr)) / (n_perm + 1)),
    }
    log("A: " + json.dumps(out["A_regeneration"]))
    human = sorted(set(g for g in (m2h.get(x) for x in m_genes) if g))
    d72_mouse = dict(zip(m_genes, d72.to_numpy()))
    rebound_h = sorted({m2h[g] for g in m_genes if d72_mouse[g] < 0 and m2h.get(g)})
    lateup_h = sorted(set(human) - set(rebound_h))
    out["A_regeneration"]["n_human_orthologs"] = len(human)
    out["A_regeneration"]["n_rebound_human"] = len(rebound_h)
    out["A_regeneration"]["n_lateup_human"] = len(lateup_h)
    log(f"split: human={len(human)} rebound={len(rebound_h)} late_up={len(lateup_h)}")

    # mature hepatocyte function markers, excluding any overlap with programme
    mature = ["ALB", "TTR", "APOA1", "APOA2", "APOB", "FGA", "FGB", "FGG", "HP",
              "SERPINA1", "TF", "CYP2E1", "CYP1A2", "CYP3A4", "ASGR1", "SLC2A2",
              "G6PC", "PCK1", "CPS1", "OTC", "GLS2", "HAO1"]
    mature = [g for g in mature if g not in set(human)]

    js = json.loads((RES / "stage11_cellcycle_genesets.json").read_text(encoding="utf-8"))["genes"]
    full = sorted(set(js["HALLMARK_G2M_CHECKPOINT"]) | set(js["HALLMARK_E2F_TARGETS"]))
    out["B_cohorts"] = {}

    # ---------- B1. GSE326201 ----------
    obs = pd.read_csv(RES / "stage11_hepatocyte_cells.csv")
    adata = s11.load_hepatocytes()
    X = np.asarray(adata.X, dtype=np.float32)
    genes = np.asarray(adata.var_names)
    T = obs.index[obs["malignant"].astype(bool)].to_numpy()
    N = obs.index[(obs["grp"] == "N") & (obs["cnv_score"] <= 0.28413617610931396) &
                  (obs["leiden"].astype(str) != "3")].to_numpy()
    ctrl = "full_cc_score"
    rec = {"n_T": len(T), "n_N": len(N)}
    for k, gl in [("all", human), ("rebound", rebound_h), ("late_up", lateup_h), ("mature", mature)]:
        obs[k] = score_dense(X, genes, gl)
        rec[k] = matched_delta(s15, obs, T, N, ctrl, k)
    rec["detect_rate"] = {k: float(np.mean(np.asarray(X[:, pd.Index(genes).get_indexer(gl)] > 0).mean(axis=0)))
                          for k, gl in [("all", human), ("mature", mature)]}
    rec["corr_all_vs_mature_in_N"] = float(stats.spearmanr(obs.loc[N, "all"], obs.loc[N, "mature"]).statistic)
    rec["corr_all_vs_fullcc_in_T"] = float(stats.spearmanr(obs.loc[T, "all"], obs.loc[T, ctrl]).statistic)
    out["B_cohorts"]["GSE326201"] = rec
    log("B1 GSE326201: " + json.dumps({k: round(v["mean_delta"], 4) if isinstance(v, dict) and "mean_delta" in v else v
                                      for k, v in rec.items() if k in ("all", "rebound", "late_up", "mature")}))

    # ---------- B2. GSE125449 ----------
    obs14 = pd.read_csv(RES / "stage14_gse125449_cells.csv")
    cmap = s14.sample_cancer_map()
    common = sorted(set(s14.read_symbols(1)) & set(s14.read_symbols(2)))
    o1, X1 = s14.load_set(1, common, cmap)
    o2, X2 = s14.load_set(2, common, cmap)
    X14 = np.vstack([X1, X2])
    rec14 = {}
    for label, g1, g2 in [("HCC_vs_ICC", "HCC_MAL", "ICC_MAL"), ("HCC_vs_HPC", "HCC_MAL", "HCC_HPC")]:
        T14 = obs14.index[obs14["group"] == g1].to_numpy()
        N14 = obs14.index[obs14["group"] == g2].to_numpy()
        sub = {"n_T": len(T14), "n_N": len(N14)}
        for k, gl in [("all", human), ("rebound", rebound_h), ("late_up", lateup_h), ("mature", mature)]:
            obs14[k] = score_dense(X14, common, gl)
            sub[k] = matched_delta(s15, obs14, T14, N14, "full_cc_score", k)
        rec14[label] = sub
    rec14["detect_rate"] = float(np.mean(np.asarray(X14[:, pd.Index(common).get_indexer(human)] > 0).mean(axis=0)))
    out["B_cohorts"]["GSE125449"] = rec14
    log("B2 GSE125449 done")

    # ---------- B3. GSE189903 ----------
    meta = s16.metadata()
    info = pd.read_csv(RAW / "GSE189903_Info.txt.gz", sep="\t", dtype=str)
    bc = pd.read_csv(RAW / "GSE189903_barcodes.tsv.gz", sep="\t", header=None, dtype=str)[0].to_numpy()
    if not np.array_equal(bc, info["Cell"].to_numpy()):
        info = info.set_index("Cell").loc[bc].reset_index()
    genes_raw = pd.read_csv(RAW / "GSE189903_genes.tsv.gz", sep="\t", header=None,
                            names=["ens", "symbol"], dtype=str)["symbol"].fillna("").astype(str).to_numpy()
    with gzip.open(RAW / "GSE189903_matrix.mtx.gz", "rb") as fh:
        Xall = sio.mmread(fh).tocsc()
    totals = np.asarray(Xall.sum(axis=0)).ravel()
    info["cancer"] = info["S_ID"].map(lambda x: meta.get(x, {}).get("cancer", "UNK"))
    info["tissue"] = info["S_ID"].map(lambda x: meta.get(x, {}).get("tissue", "UNK"))
    info["patient"] = info["Sample"].str.extract(r"^(\d+)", expand=False)
    keep = (((info.cancer == "HCC") & (info.tissue.eq("Adjacent non-tumor tissue") | info.Type.eq("Malignant cell"))) |
            ((info.cancer == "ICC") & (info.tissue.eq("Adjacent non-tumor tissue") | info.Type.eq("Malignant cell")))).to_numpy()
    X = Xall[:, keep].toarray().astype(np.float32)
    obs16 = info.loc[keep, ["S_ID", "Sample", "Cell", "Type", "cancer", "tissue", "patient"]].reset_index(drop=True)
    u, inv = np.unique(genes_raw, return_inverse=True)
    if len(u) < len(genes_raw):
        agg = sparse.csr_matrix((np.ones(len(genes_raw), dtype=np.float32),
                                 (inv, np.arange(len(genes_raw)))), shape=(len(u), len(genes_raw)))
        X = (agg @ X).astype(np.float32)
        genes_raw = u
    X = np.log1p(X / np.maximum(totals[keep], 1.0)[None, :] * 1e4).T
    obs16["full_cc"] = score_dense(X, genes_raw, full)
    hep_m = ["ALB", "APOA1", "APOA2", "APOB", "TTR", "FGA", "FGB", "HP", "SERPINA1", "CYP2E1", "ASGR1"]
    imm_m = ["PTPRC", "CD3D", "CD3E", "LYZ", "CD68"]
    obs16["hepatocyte"] = score_dense(X, genes_raw, hep_m)
    obs16["immune"] = score_dense(X, genes_raw, imm_m)
    adj_t_hcc = obs16[(obs16.cancer == "HCC") & (obs16.tissue.eq("Adjacent non-tumor tissue")) & (obs16.Type == "T-cell")]
    thr = float(np.quantile(adj_t_hcc["hepatocyte"], 0.99))
    T16 = obs16.index[(obs16.cancer == "HCC") & (obs16.Type == "Malignant cell")].to_numpy()
    N16 = obs16.index[(obs16.cancer == "HCC") & (obs16.tissue.eq("Adjacent non-tumor tissue")) &
                      (obs16["hepatocyte"] > thr) & (obs16["immune"] < 0)].to_numpy()
    rec16 = {"n_T": len(T16), "n_N": len(N16)}
    for k, gl in [("all", human), ("rebound", rebound_h), ("late_up", lateup_h), ("mature", mature)]:
        obs16[k] = score_dense(X, genes_raw, gl)
        rec16[k] = matched_delta(s15, obs16, T16, N16, "full_cc", k)
    rec16["detect_rate"] = float(np.mean(np.asarray(X[:, pd.Index(genes_raw).get_indexer(human)] > 0).mean(axis=0)))
    rec16["corr_all_vs_mature_in_N"] = float(stats.spearmanr(obs16.loc[N16, "all"], obs16.loc[N16, "mature"]).statistic)
    rec16["corr_all_vs_fullcc_in_T"] = float(stats.spearmanr(obs16.loc[T16, "all"], obs16.loc[T16, "full_cc"]).statistic)
    out["B_cohorts"]["GSE189903"] = rec16
    log("B3 GSE189903 done")

    (RES / "stage19_termination_confounder.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log("wrote stage19_termination_confounder.json")


if __name__ == "__main__":
    main()
