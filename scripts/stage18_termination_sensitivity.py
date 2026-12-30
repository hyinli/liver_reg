#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage18b: termination-program threshold sensitivity (GSE243302 -> GSE326201)."""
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


def main():
    s15 = load_module("stage15_mod", ROOT / "scripts" / "stage15_matched_cc_control.py")
    s11 = load_module("stage11_mod", ROOT / "scripts" / "stage11_precise_hepatocyte_cc.py")
    M = pd.read_csv(RES / "stage18_timepoint_expression.csv", index_col=0)
    obs = pd.read_csv(RES / "stage11_hepatocyte_cells.csv")
    adata = s11.load_hepatocytes()
    X = np.asarray(adata.X, dtype=np.float32)
    genes = np.asarray(adata.var_names)
    m2h = s11.ortholog_map()
    late_mean = M[["7d", "14d", "21d"]].mean(axis=1)
    fc = late_mean - M["72h"]
    T = obs.index[obs["malignant"].astype(bool)].to_numpy()
    N = obs.index[(obs["grp"] == "N") & (obs["cnv_score"] <= 0.28413617610931396) &
                  (obs["leiden"].astype(str) != "3")].to_numpy()
    c = obs["full_cc_score"].to_numpy(float)
    out = {}
    for thr in (0.4, 0.6, 0.8, 1.0):
        m_genes = sorted(M.index[(fc > thr) & (late_mean > 1.0) & (late_mean - M["control"] > 0.3)])
        h_genes = sorted(set(g for g in (m2h.get(x) for x in m_genes) if g) & set(genes))
        ii = pd.Index(genes).get_indexer(h_genes)
        s = (X[:, ii].mean(axis=1) - X.mean(axis=1)).astype(float)
        d = obs.copy(); d["s"] = s
        pairs, sd = s15.match_pairs(d, T, N, "full_cc_score", k=1)
        d_raw = s15.matched_diff(d, pairs, "s")
        null, _, _ = s15.matched_gene_null(X, genes, h_genes, c, n_perm=500)
        d_null = np.vstack([s15.matched_diff(pd.DataFrame({"y": v}), pairs, "y") for v in null])
        st = s15.signflip_p(d_raw)
        st["empirical_p"] = s15.empirical_p(st["mean_delta"], d_null.mean(axis=1))
        st["null_mean"] = float(d_null.mean(axis=1).mean())
        st["null_sd"] = float(d_null.mean(axis=1).std(ddof=1))
        st["z_vs_null"] = float((st["mean_delta"] - st["null_mean"]) / (st["null_sd"] + 1e-9))
        rec = {"mouse_n": len(m_genes), "human_present_n": len(h_genes),
               "human_genes": h_genes[:40],
               "raw_delta": float(d.loc[T, "s"].mean() - d.loc[N, "s"].mean()),
               "corr_fullcc_T": float(stats.spearmanr(d.loc[T, "s"], d.loc[T, "full_cc_score"]).statistic),
               "matched": st,
               "ols_residual": s15.ols_resid_stat(d, T, N, "s", "full_cc_score")}
        out[f"fc>{thr}"] = rec
        log(f"fc>{thr}: " + json.dumps({k: v for k, v in rec.items() if k != "human_genes"}))
    (RES / "stage18_termination_sensitivity.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log("wrote stage18_termination_sensitivity.json")


if __name__ == "__main__":
    main()
