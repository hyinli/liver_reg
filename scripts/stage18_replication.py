#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage18c: replicate the termination-associated metabolic programme in GSE189903 and GSE125449."""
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


def matched_test(s15, obs, T, N, X, genes, term_genes, ctrl="full_cc", label=""):
    obs = obs.copy()
    obs["term"] = score_dense(X, genes, term_genes)
    c = obs[ctrl].to_numpy(float)
    pairs, sd = s15.match_pairs(obs, T, N, ctrl, k=1)
    d_raw = s15.matched_diff(obs, pairs, "term")
    null, _, _ = s15.matched_gene_null(X, genes, term_genes, c, n_perm=500)
    d_null = np.vstack([s15.matched_diff(pd.DataFrame({"y": v}), pairs, "y") for v in null])
    st = s15.signflip_p(d_raw)
    st["empirical_p"] = s15.empirical_p(st["mean_delta"], d_null.mean(axis=1))
    st["null_mean"] = float(d_null.mean(axis=1).mean())
    st["null_sd"] = float(d_null.mean(axis=1).std(ddof=1))
    st["z_vs_null"] = float((st["mean_delta"] - st["null_mean"]) / (st["null_sd"] + 1e-9))
    st["raw_delta"] = float(obs.loc[T, "term"].mean() - obs.loc[N, "term"].mean())
    st["n_T"] = len(T); st["n_N"] = len(N)
    st["mixedlm"] = s15.mixedlm(obs, T, N, "term", ctrl, "patient")
    log(f"{label}: " + json.dumps(st))
    return st


def main():
    s15 = load_module("stage15_mod", ROOT / "scripts" / "stage15_matched_cc_control.py")
    s14 = load_module("stage14_mod", ROOT / "scripts" / "stage14_gse125449_validation.py")
    s16 = load_module("stage16_mod", ROOT / "scripts" / "stage16_gse189903_validation.py")
    s11 = load_module("stage11_mod", ROOT / "scripts" / "stage11_precise_hepatocyte_cc.py")
    M = pd.read_csv(RES / "stage18_timepoint_expression.csv", index_col=0)
    m2h = s11.ortholog_map()
    late_mean = M[["7d", "14d", "21d"]].mean(axis=1)
    m_genes = sorted(M.index[((late_mean - M["72h"]) > 0.4) & (late_mean > 1.0) &
                             ((late_mean - M["control"]) > 0.3)])
    term_genes = sorted(set(g for g in (m2h.get(x) for x in m_genes) if g))
    log(f"termination genes (fc>0.4): mouse={len(m_genes)} human={len(term_genes)}")
    out = {"run_date": datetime.date.today().isoformat(), "seed": SEED,
           "termination_gene_n": len(term_genes), "comparisons": {}}

    # GSE125449
    obs14 = pd.read_csv(RES / "stage14_gse125449_cells.csv")
    cmap = s14.sample_cancer_map()
    common = sorted(set(s14.read_symbols(1)) & set(s14.read_symbols(2)))
    o1, X1 = s14.load_set(1, common, cmap)
    o2, X2 = s14.load_set(2, common, cmap)
    X14 = np.vstack([X1, X2])
    for label, g1, g2 in [("HCC_MAL_vs_ICC_MAL", "HCC_MAL", "ICC_MAL"),
                          ("HCC_MAL_vs_HCC_HPC", "HCC_MAL", "HCC_HPC")]:
        T = obs14.index[obs14["group"] == g1].to_numpy()
        N = obs14.index[obs14["group"] == g2].to_numpy()
        out["comparisons"]["GSE125449|" + label] = matched_test(
            s15, obs14, T, N, X14, common, term_genes, "full_cc_score", "GSE125449 " + label)

    # GSE189903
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
    js = json.loads((RES / "stage11_cellcycle_genesets.json").read_text(encoding="utf-8"))["genes"]
    full = sorted(set(js["HALLMARK_G2M_CHECKPOINT"]) | set(js["HALLMARK_E2F_TARGETS"]))
    obs16["full_cc"] = score_dense(X, genes_raw, full)
    hep_m = ["ALB", "APOA1", "APOA2", "APOB", "TTR", "FGA", "FGB", "HP", "SERPINA1", "CYP2E1", "ASGR1"]
    imm_m = ["PTPRC", "CD3D", "CD3E", "LYZ", "CD68"]
    obs16["hepatocyte"] = score_dense(X, genes_raw, hep_m)
    obs16["immune"] = score_dense(X, genes_raw, imm_m)
    adj_t_hcc = obs16[(obs16.cancer == "HCC") & (obs16.tissue.eq("Adjacent non-tumor tissue")) & (obs16.Type == "T-cell")]
    thr = float(np.quantile(adj_t_hcc["hepatocyte"], 0.99))
    T = obs16.index[(obs16.cancer == "HCC") & (obs16.Type == "Malignant cell")].to_numpy()
    N = obs16.index[(obs16.cancer == "HCC") & (obs16.tissue.eq("Adjacent non-tumor tissue")) &
                    (obs16["hepatocyte"] > thr) & (obs16["immune"] < 0)].to_numpy()
    out["comparisons"]["GSE189903|HCC_mal_vs_ADJ_hep"] = matched_test(
        s15, obs16, T, N, X, genes_raw, term_genes, "full_cc", "GSE189903 HCC_mal_vs_ADJ_hep")

    (RES / "stage18_replication.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log("wrote stage18_replication.json")


if __name__ == "__main__":
    main()
