#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage18 P2: termination-inclusive regeneration axis (GSE243302, PHx 6h-21d).

GSE243302 provides mouse hepatocyte RNA-seq (FPKM) at undamaged control and
6h/12h/24h/48h/72h/7d/14d/21d after 70% PHx, filling the termination/return gap
of GSE6998 (which ended at 72h). Ensembl mouse IDs are mapped to symbols via
MyGene.info, then to human 1:1 orthologs via MGI. A data-driven termination
programme (7d/14d/21d > 72h) is defined and tested in GSE326201 malignant vs
CNV-low adjacent hepatocytes with complete-cycle matching and matched random
gene sets.

Deterministic: seed 20261229.
"""
import datetime
import gzip
import importlib.util
import json
import pathlib
import sys
import urllib.request
import warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
SEED = 20261229
FPKM = RAW / "GSE243302_FPKM.txt.gz"
CACHE = RES / "stage18_ensmusg_symbol.tsv.gz"


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def fetch_json(url, data=None, timeout=120):
    if data is None:
        req = urllib.request.Request(url, headers={"User-Agent": "wb-stage18/1.0"})
    else:
        req = urllib.request.Request(url, data=json.dumps(data).encode(),
                                     headers={"Content-Type": "application/json", "User-Agent": "wb-stage18/1.0"},
                                     method="POST")
    return urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8")


def ensembl_to_symbol(ids):
    if CACHE.exists():
        d = pd.read_csv(CACHE, sep="\t")
        log(f"loaded {len(d)} Ensembl->symbol mappings from cache")
        return dict(zip(d["ensembl"], d["symbol"]))
    rec = []
    for i in range(0, len(ids), 1000):
        chunk = list(ids[i:i+1000])
        raw = fetch_json("https://mygene.info/v3/query",
                         {"q": chunk, "scopes": "ensembl.gene", "fields": "symbol,ensembl.gene", "species": "mouse"})
        for hit in json.loads(raw):
            if not hit.get("symbol"):
                continue
            ens = hit.get("ensembl", {})
            elist = ens if isinstance(ens, list) else [ens]
            for e in elist:
                if isinstance(e, dict) and e.get("gene"):
                    rec.append((e["gene"], hit["symbol"]))
        log(f"MyGene batch {i//1000+1}: {len(rec)} cumulative")
    out = pd.DataFrame(rec, columns=["ensembl", "symbol"]).drop_duplicates("ensembl")
    out.to_csv(CACHE, sep="\t", index=False, compression="gzip")
    return dict(zip(out["ensembl"], out["symbol"]))


def main():
    s15 = load_module("stage15_mod", ROOT / "scripts" / "stage15_matched_cc_control.py")
    s11 = load_module("stage11_mod", ROOT / "scripts" / "stage11_precise_hepatocyte_cc.py")
    log(f"python={sys.version.split()[0]} seed={SEED}")
    fp = pd.read_csv(FPKM, sep="\t", index_col=0)
    ph_cols = [c for c in fp.columns if c.startswith("PHx_") or c.lower().startswith("control")]
    fp = fp[ph_cols]
    log(f"FPKM matrix {fp.shape}; columns={list(fp.columns)}")
    e2s = ensembl_to_symbol(fp.index.astype(str))
    fp["symbol"] = fp.index.astype(str).map(e2s)
    fp = fp.dropna(subset=["symbol"])
    lg = np.log2(fp.drop(columns=["symbol"]) + 1.0)
    lg["symbol"] = fp["symbol"]
    lg = lg.groupby("symbol").mean()
    log(f"symbol matrix {lg.shape}")

    groups = {
        "control": ["Control_2", "control_l"],
        "6h": ["PHx_6h_1", "PHx_6h_2"], "12h": ["PHx_12h_1", "PHx_12h_2"],
        "24h": ["PHx_24h_1", "PHx_24h_2"], "48h": ["PHx_48h_1", "PHx_48h_2"],
        "72h": ["PHx_72h_1", "PHx_72h_2"], "7d": ["PHx_7d_1", "PHx_7d_2"],
        "14d": ["PHx_14d_1", "PHx_14d_2"], "21d": ["PHx_21d_1", "PHx_21d_2"],
    }
    groups = {k: [c for c in v if c in lg.columns] for k, v in groups.items()}
    M = pd.DataFrame({k: lg[v].mean(axis=1) for k, v in groups.items()})
    m2h = s11.ortholog_map()
    js = json.loads((RES / "stage11_cellcycle_genesets.json").read_text(encoding="utf-8"))["genes"]
    h2m = {v: k for k, v in m2h.items()}
    cc_mouse = sorted(set(h2m[g] for g in (set(js["HALLMARK_G2M_CHECKPOINT"]) | set(js["HALLMARK_E2F_TARGETS"]))
                          if g in h2m) & set(M.index))
    cc_score = M.loc[cc_mouse].mean(axis=0) - M.mean(axis=0)
    log("cell-cycle score by time: " + json.dumps({k: round(float(v), 4) for k, v in cc_score.items()}))

    late_mean = M[["7d", "14d", "21d"]].mean(axis=1)
    fc_term = late_mean - M["72h"]
    term_mouse = sorted(M.index[(fc_term > 1.0) & (late_mean > 1.0) & (late_mean - M["control"] > 0.5)])
    transient_mouse = sorted(M.index[(M["72h"] - M["control"] > 1.0) & (M["72h"] - late_mean > 1.0)])
    term_human = sorted(set(m2h.get(g) for g in term_mouse) - {None})
    trans_human = sorted(set(m2h.get(g) for g in transient_mouse) - {None})
    log(f"termination mouse={len(term_mouse)} human={len(term_human)}; transient mouse={len(transient_mouse)} human={len(trans_human)}")

    # Test in GSE326201 precise hepatocytes
    obs = pd.read_csv(RES / "stage11_hepatocyte_cells.csv")
    adata = s11.load_hepatocytes()
    if adata.n_obs != len(obs):
        raise RuntimeError("stage11 row mismatch")
    X = np.asarray(adata.X, dtype=np.float32)
    genes = np.asarray(adata.var_names)
    def score(gl):
        ii = pd.Index(genes).get_indexer(gl)
        ii = ii[ii >= 0]
        return (X[:, ii].mean(axis=1) - X.mean(axis=1)).astype(float) if len(ii) else np.zeros(X.shape[0])
    obs["termination"] = score(term_human)
    obs["transient_72h"] = score(trans_human)
    T = obs.index[obs["malignant"].astype(bool)].to_numpy()
    N = obs.index[(obs["grp"] == "N") & (obs["cnv_score"] <= 0.28413617610931396) &
                  (obs["leiden"].astype(str) != "3")].to_numpy()
    c = obs["full_cc_score"].to_numpy(float)
    null_term, _, nb = s15.matched_gene_null(X, genes, term_human, c)
    log(f"generated {null_term.shape[0]} matched null sets for termination program (bins={nb})")
    out = {
        "run_date": datetime.date.today().isoformat(),
        "dataset": "GSE243302 PHx 6h-21d FPKM + GSE326201 hepatocytes",
        "seed": SEED, "cell_cycle_by_time": {k: float(v) for k, v in cc_score.items()},
        "termination_mouse_n": len(term_mouse), "termination_human_n": len(term_human),
        "transient_mouse_n": len(transient_mouse), "transient_human_n": len(trans_human),
        "termination_human_genes": term_human[:40],
        "n_T": len(T), "n_N": len(N), "null_bins": nb, "tests": {},
    }
    for sname in ["termination", "transient_72h"]:
        rec = {
            "raw_T_minus_N": float(obs.loc[T, sname].mean() - obs.loc[N, sname].mean()),
            "raw_p": float(stats.ttest_ind(obs.loc[T, sname], obs.loc[N, sname], equal_var=False).pvalue),
            "corr_with_fullcc": float(stats.spearmanr(obs.loc[T, sname], obs.loc[T, "full_cc_score"]).statistic),
        }
        pairs, sd = s15.match_pairs(obs, T, N, "full_cc_score", k=1)
        d_raw = s15.matched_diff(obs, pairs, sname)
        d_null = np.vstack([s15.matched_diff(pd.DataFrame({"y": v}), pairs, "y") for v in null_term])
        st = s15.signflip_p(d_raw)
        st["empirical_p_vs_matched_null"] = s15.empirical_p(st["mean_delta"], d_null.mean(axis=1))
        st["null_mean"] = float(d_null.mean(axis=1).mean())
        st["null_sd"] = float(d_null.mean(axis=1).std(ddof=1))
        st["z_vs_null"] = float((st["mean_delta"] - st["null_mean"]) / (st["null_sd"] + 1e-9))
        st["smd_fullcc_pre"] = float((obs.loc[T, "full_cc_score"].mean() - obs.loc[N, "full_cc_score"].mean()) / sd)
        mt, mn = [a for a, b in pairs], [b for a, b in pairs]
        st["smd_fullcc_post"] = float((obs.loc[mt, "full_cc_score"].mean() - obs.loc[mn, "full_cc_score"].mean()) / sd)
        st["mixedlm"] = s15.mixedlm(obs, T, N, sname, "full_cc_score", "sample")
        rec["matched_1to1"] = st
        obs_res, r2 = s15.ols_resid_stat(obs, T, N, sname, "full_cc_score")
        res_null = np.array([s15.ols_resid_stat(pd.DataFrame({sname: v, "full_cc_score": c}),
                                                T, N, sname, "full_cc_score")[0] for v in null_term])
        rec["ols_residual"] = {"delta": obs_res, "r2": r2,
                               "empirical_p_vs_matched_null": s15.empirical_p(obs_res, res_null),
                               "null_mean": float(res_null.mean()), "null_sd": float(res_null.std(ddof=1))}
        out["tests"][sname] = rec
        log(f"{sname}: " + json.dumps(rec))
    M.to_csv(RES / "stage18_timepoint_expression.csv", encoding="utf-8")
    (RES / "stage18_termination_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log("wrote stage18_termination_results.json")


if __name__ == "__main__":
    main()
