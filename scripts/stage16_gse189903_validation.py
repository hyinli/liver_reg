#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage16 P1: independent HCC cohort with adjacent non-tumour tissue (GSE189903).

GSE189903 provides HCC/ICC tumour core, tumour border and adjacent non-tumour
samples. Its authors' cell-type labels do not include 'Hepatocyte', so
hepatocyte-like cells in adjacent non-tumour tissue are identified by hepatocyte
marker score relative to adjacent T-cells. The regeneration proliferation-late
programme is then tested with complete cell-cycle matching and expression/cycle-
matched random gene sets, plus patient-level analysis (sample codes encode
patient IDs 1-4).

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
from scipy import io as sio, sparse, stats

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
SEED = 20261229

MARK = {
    "hepatocyte": ["ALB", "APOA1", "APOA2", "APOB", "TTR", "FGA", "FGB", "HP", "SERPINA1", "CYP2E1", "ASGR1"],
    "immune": ["PTPRC", "CD3D", "CD3E", "LYZ", "CD68"],
    "fibroblast": ["COL1A1", "COL1A2", "DCN", "LUM"],
    "endothelial": ["PECAM1", "VWF", "CDH5"],
}


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def metadata():
    txt = gzip.decompress(urllib.request.urlopen(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE189nnn/GSE189903/matrix/GSE189903_series_matrix.txt.gz",
        timeout=60).read()).decode("utf-8", "replace")
    lines = txt.splitlines()
    titles = [x.strip('"').replace("Primary liver cancer single-cell ", "")
              for x in next(l for l in lines if l.startswith("!Sample_title")).split("\t")[1:]]
    ch = [l for l in lines if l.startswith("!Sample_characteristics_ch1")]
    cancer = [x.strip('"') for x in next(l for l in ch if "cancer type" in l).split("\t")[1:]]
    tissue = [x.strip('"') for x in next(l for l in ch if "tissue type" in l).split("\t")[1:]]
    out = {}
    for t, c, u in zip(titles, cancer, tissue):
        c_val = c.split(": ", 1)[1] if ": " in c else c
        u_val = u.split(": ", 1)[1] if ": " in u else u
        out[t] = {"cancer": "HCC" if "Hepatocellular" in c_val else "ICC" if "cholangiocarcinoma" in c_val else "UNK",
                  "tissue": u_val}
    return out


def score(X, genes, sigs):
    idx = pd.Index(genes)
    out = {}
    for name, gl in sigs.items():
        ii = idx.get_indexer(gl)
        ii = ii[ii >= 0]
        out[name] = (X[:, ii].mean(axis=1) - X.mean(axis=1)).astype(float) if len(ii) else np.zeros(X.shape[0])
    return out


def main():
    s15 = load_module("stage15_mod", ROOT / "scripts" / "stage15_matched_cc_control.py")
    log(f"python={sys.version.split()[0]} seed={SEED}")
    meta = metadata()
    info = pd.read_csv(RAW / "GSE189903_Info.txt.gz", sep="\t", dtype=str)
    barcodes = pd.read_csv(RAW / "GSE189903_barcodes.tsv.gz", sep="\t", header=None, dtype=str)[0].to_numpy()
    if not np.array_equal(barcodes, info["Cell"].to_numpy()):
        info = info.set_index("Cell").loc[barcodes].reset_index()
    genes_df = pd.read_csv(RAW / "GSE189903_genes.tsv.gz", sep="\t", header=None,
                           names=["ens", "symbol"], dtype=str)
    genes = genes_df["symbol"].fillna("").astype(str).to_numpy()

    with gzip.open(RAW / "GSE189903_matrix.mtx.gz", "rb") as fh:
        Xall = sio.mmread(fh).tocsc()
    if Xall.shape != (len(genes), len(barcodes)):
        raise RuntimeError("matrix dimension mismatch")
    totals = np.asarray(Xall.sum(axis=0)).ravel()

    info["cancer"] = info["S_ID"].map(lambda x: meta.get(x, {}).get("cancer", "UNK"))
    info["tissue"] = info["S_ID"].map(lambda x: meta.get(x, {}).get("tissue", "UNK"))
    info["patient"] = info["Sample"].str.extract(r"^(\d+)", expand=False)
    keep = (((info.cancer == "HCC") & (info.tissue.eq("Adjacent non-tumor tissue") | info.Type.eq("Malignant cell"))) |
            ((info.cancer == "ICC") & (info.tissue.eq("Adjacent non-tumor tissue") | info.Type.eq("Malignant cell")))).to_numpy()
    log(f"selected {keep.sum()} / {len(info)} cells")
    X = Xall[:, keep].toarray().astype(np.float32)
    obs = info.loc[keep, ["S_ID", "Sample", "Cell", "Type", "cancer", "tissue", "patient"]].reset_index(drop=True)

    u, inv = np.unique(genes, return_inverse=True)
    if len(u) < len(genes):
        agg = sparse.csr_matrix((np.ones(len(genes), dtype=np.float32), (inv, np.arange(len(genes)))),
                                shape=(len(u), len(genes)))
        X = (agg @ X).astype(np.float32)
        log(f"aggregated {len(genes)-len(u)} duplicate symbols")
        genes = u
    X = np.log1p(X / np.maximum(totals[keep], 1.0)[None, :] * 1e4).T

    js = json.loads((RES / "stage11_cellcycle_genesets.json").read_text(encoding="utf-8"))["genes"]
    m2h = s15.load_module("stage11_mod", ROOT / "scripts" / "stage11_precise_hepatocyte_cc.py").ortholog_map()
    late_mouse = pd.read_csv(RES / "stage2_v2_program_proliferation_late.csv", index_col=0).index
    prime_mouse = pd.read_csv(RES / "stage2_v2_program_priming.csv", index_col=0).index
    late = sorted(set(g for g in (m2h.get(str(x)) for x in late_mouse) if g))
    prime = sorted(set(g for g in (m2h.get(str(x)) for x in prime_mouse) if g))
    sigs = {
        "hepatocyte": MARK["hepatocyte"],
        "immune": MARK["immune"],
        "fibroblast": MARK["fibroblast"],
        "endothelial": MARK["endothelial"],
        "late_human": late,
        "priming_human": prime,
        "full_cc": sorted(set(js["HALLMARK_G2M_CHECKPOINT"]) | set(js["HALLMARK_E2F_TARGETS"])),
        "g2m": sorted(set(js["HALLMARK_G2M_CHECKPOINT"])),
        "e2f": sorted(set(js["HALLMARK_E2F_TARGETS"])),
        "sparse7": ["BUB1", "CCNB1", "CENPF", "MCM2", "MCM3", "PCNA", "TYMS"],
    }
    for k, v in score(X, genes, sigs).items():
        obs[k] = v
    alb_idx = pd.Index(genes).get_indexer(["ALB"])
    obs["ALB"] = X[:, alb_idx[0]] if alb_idx[0] >= 0 else 0.0

    # Data-driven hepatocyte-like selection among adjacent non-tumour cells
    adj_t_hcc = obs[(obs.cancer == "HCC") & (obs.tissue.eq("Adjacent non-tumor tissue")) & (obs.Type == "T-cell")]
    thr = float(np.quantile(adj_t_hcc["hepatocyte"], 0.99))
    adj_hcc_hep = obs[(obs.cancer == "HCC") & (obs.tissue.eq("Adjacent non-tumor tissue")) &
                      (obs["hepatocyte"] > thr) & (obs["ALB"] > 0)]
    adj_t_icc = obs[(obs.cancer == "ICC") & (obs.tissue.eq("Adjacent non-tumor tissue")) & (obs.Type == "T-cell")]
    thr_icc = float(np.quantile(adj_t_icc["hepatocyte"], 0.99)) if len(adj_t_icc) > 20 else thr
    adj_icc_hep = obs[(obs.cancer == "ICC") & (obs.tissue.eq("Adjacent non-tumor tissue")) &
                      (obs["hepatocyte"] > thr_icc) & (obs["ALB"] > 0)]
    T_hcc = obs[(obs.cancer == "HCC") & (obs.Type == "Malignant cell")]
    T_icc = obs[(obs.cancer == "ICC") & (obs.Type == "Malignant cell")]
    log(f"hep threshold HCC={thr:.4f} -> n={len(adj_hcc_hep)}; ICC={thr_icc:.4f} -> n={len(adj_icc_hep)}")
    log("hepatocyte score quantiles by group: " + json.dumps({
        "ADJ_HCC_Tcell": [round(float(x), 4) for x in np.quantile(adj_t_hcc["hepatocyte"], [0.5, 0.95, 0.99])],
        "ADJ_HCC_hep": [round(float(x), 4) for x in np.quantile(adj_hcc_hep["hepatocyte"], [0.5, 0.95])],
        "TUM_HCC_mal": [round(float(x), 4) for x in np.quantile(T_hcc["hepatocyte"], [0.5, 0.95])],
    }))

    c = obs["full_cc"].to_numpy(float)
    null_scores, n_late, n_bins = s15.matched_gene_null(X, genes, late, c)
    log(f"generated {null_scores.shape[0]} matched null sets (late={n_late}, bins={n_bins})")

    out = {
        "run_date": datetime.date.today().isoformat(),
        "dataset": "GSE189903 (HCC/ICC tumour core, border, adjacent non-tumour)",
        "seed": SEED, "hep_threshold": {"HCC": thr, "ICC": thr_icc},
        "late_present": n_late, "null_bins": n_bins,
        "n": {"TUM_HCC_mal": len(T_hcc), "ADJ_HCC_hep": len(adj_hcc_hep),
              "TUM_ICC_mal": len(T_icc), "ADJ_ICC_hep": len(adj_icc_hep)},
        "comparisons": {},
    }
    for label, T, N in [("HCC_mal_vs_ADJ_hep", T_hcc, adj_hcc_hep), ("ICC_mal_vs_ADJ_hep", T_icc, adj_icc_hep)]:
        if len(N) < 20:
            out["comparisons"][label] = {"skipped": "too few adjacent hepatocyte-like cells"}
            continue
        t_idx, n_idx = T.index.to_numpy(), N.index.to_numpy()
        rec = {"raw_delta": float(T["late_human"].mean() - N["late_human"].mean()),
               "raw_p": float(stats.ttest_ind(T["late_human"], N["late_human"], equal_var=False).pvalue)}
        for k in (1, 3):
            pairs, sd = s15.match_pairs(obs, t_idx, n_idx, "full_cc", k=k)
            d_raw = s15.matched_diff(obs, pairs, "late_human")
            d_null = np.vstack([s15.matched_diff(pd.DataFrame({"y": v}), pairs, "y") for v in null_scores])
            st = s15.signflip_p(d_raw)
            st["empirical_p_vs_matched_null"] = s15.empirical_p(st["mean_delta"], d_null.mean(axis=1))
            st["null_mean"] = float(d_null.mean(axis=1).mean())
            st["null_sd"] = float(d_null.mean(axis=1).std(ddof=1))
            st["z_vs_null"] = float((st["mean_delta"] - d_null.mean(axis=1).mean()) / (st["null_sd"] + 1e-9))
            mt = [a for a, b in pairs]
            mn = [b for a, b in pairs]
            st.update({"k": k, "smd_fullcc_pre": float(
                (obs.loc[t_idx, "full_cc"].mean() - obs.loc[n_idx, "full_cc"].mean()) / sd),
                "smd_fullcc_post": float(
                    (obs.loc[mt, "full_cc"].mean() - obs.loc[mn, "full_cc"].mean()) / sd),
                "n_matched_t": len(set(mt)), "n_matched_pairs": len(pairs)})
            rec[f"match_1to{k}"] = st
            log(f"{label} 1to{k}: " + json.dumps(st))
        obs_res, r2 = s15.ols_resid_stat(obs, t_idx, n_idx, "late_human", "full_cc")
        res_null = np.array([s15.ols_resid_stat(pd.DataFrame({"late_human": v, "full_cc": c}),
                                                t_idx, n_idx, "late_human", "full_cc")[0] for v in null_scores])
        rec["ols_residual"] = {"delta": obs_res, "r2": r2,
                               "empirical_p_vs_matched_null": s15.empirical_p(obs_res, res_null),
                               "null_mean": float(res_null.mean()),
                               "null_sd": float(res_null.std(ddof=1)),
                               "z_vs_null": float((obs_res - res_null.mean()) / (res_null.std(ddof=1) + 1e-9))}
        rec["mixedlm"] = s15.mixedlm(obs, t_idx, n_idx, "late_human", "full_cc", "S_ID")
        # patient-level paired analysis (same patient prefix)
        p = obs.groupby(["patient", "cancer", "Type", "tissue"])["late_human"].mean().reset_index()
        out_pat = []
        for pat in sorted(set(T["patient"]) & set(N["patient"])):
            a = T.loc[T.patient == pat, "late_human"].mean()
            b = N.loc[N.patient == pat, "late_human"].mean()
            out_pat.append((pat, float(a - b)))
        rec["patient_paired"] = {"pairs": out_pat,
                                 "p": float(stats.ttest_1samp([x[1] for x in out_pat], 0).pvalue) if len(out_pat) >= 3 else None}
        out["comparisons"][label] = rec
        log(f"{label} OLS: " + json.dumps(rec["ols_residual"]))
        log(f"{label} MixedLM: " + json.dumps(rec["mixedlm"]))
        log(f"{label} patient paired: " + json.dumps(rec["patient_paired"]))

    # Sensitivity: hepatocyte-like threshold q95 / q99.5 of adjacent T-cells
    t_idx = T_hcc.index.to_numpy()
    sens = {}
    adj_all = obs[(obs.cancer == "HCC") & (obs.tissue.eq("Adjacent non-tumor tissue"))]
    for q in (0.95, 0.99, 0.995):
        tq = float(np.quantile(adj_t_hcc["hepatocyte"], q))
        n_sel = adj_all[(adj_all["hepatocyte"] > tq) & (adj_all["ALB"] > 0)]
        pairs, sd = s15.match_pairs(obs, t_idx, n_sel.index.to_numpy(), "full_cc", k=1)
        d_raw = s15.matched_diff(obs, pairs, "late_human")
        d_null = np.vstack([s15.matched_diff(pd.DataFrame({"y": v}), pairs, "y") for v in null_scores])
        sens[f"q{int(q*1000)}"] = {
            "threshold": tq, "n_adj_hep": len(n_sel), "n_pairs": len(d_raw),
            "delta": float(d_raw.mean()), "null_mean": float(d_null.mean(axis=1).mean()),
            "empirical_p": s15.empirical_p(float(d_raw.mean()), d_null.mean(axis=1)),
        }
        log(f"sensitivity q={q}: " + json.dumps(sens[f"q{int(q*1000)}"]))
    out["hepatocyte_threshold_sensitivity"] = sens

    obs.to_csv(RES / "stage16_gse189903_cells.csv", index=False, encoding="utf-8")
    (RES / "stage16_gse189903_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log("wrote stage16_gse189903_results.json and cells.csv")


if __name__ == "__main__":
    main()
