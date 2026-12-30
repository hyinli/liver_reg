#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0: precise hepatocyte stratification and complete cell-cycle control.

GSE326201 (2 HCC, 2 adjacent liver) H5 matrices are parsed locally. Hepatocytes
are selected by marker scores, then refined by Leiden clustering and an
expression-based CNV-like score. Malignant hepatocytes are compared with
CNV-low adjacent hepatocytes. The regeneration proliferation-late programme is
residualised against complete MSigDB cell-cycle programmes (G2M+E2F), replacing
the sparse 7-gene control used in stage9.

Deterministic: fixed seed 20261216. No wet-lab data; no private files.
"""
import json, pathlib, sys, warnings, datetime, gzip
import urllib.request
import numpy as np, pandas as pd, h5py
from scipy import sparse, stats
from scipy.ndimage import uniform_filter1d
import scanpy as sc
import anndata as ad
import statsmodels.api as sm
warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
SEED = 20261216
FILES = {
    "T1": "GSM9625169_1T_filtered_feature_bc_matrix.h5",
    "T2": "GSM9625171_2T_filtered_feature_bc_matrix.h5",
    "N1": "GSM9625168_1N_filtered_feature_bc_matrix.h5",
    "N2": "GSM9625170_2N_filtered_feature_bc_matrix.h5",
}
MARK = {
    "hepatocyte": ["ALB", "APOA1", "APOA2", "APOB", "TTR", "FGA", "FGB", "HP", "SERPINA1", "CYP2E1", "ASGR1"],
    "myeloid": ["PTPRC", "LYZ", "CD68", "CD163", "FCGR3A", "CSF1R", "AIF1", "TYROBP"],
    "Tcell": ["PTPRC", "CD3D", "CD3E", "CD2", "IL7R", "CD8A", "CD4"],
    "Bcell": ["PTPRC", "CD79A", "MS4A1", "CD19", "IGHM"],
    "endothelial": ["PECAM1", "VWF", "CDH5", "KDR", "FLT1", "EMCN"],
    "fibroblast": ["COL1A1", "COL1A2", "ACTA2", "PDGFRB", "DCN", "LUM", "THY1"],
}
MSIGDB = {
    "HALLMARK_G2M_CHECKPOINT": "https://www.gsea-msigdb.org/gsea/msigdb/human/download_geneset.jsp?geneSetName=HALLMARK_G2M_CHECKPOINT&fileType=gmt",
    "HALLMARK_E2F_TARGETS": "https://www.gsea-msigdb.org/gsea/msigdb/human/download_geneset.jsp?geneSetName=HALLMARK_E2F_TARGETS&fileType=gmt",
}
SPARSE7 = ["BUB1", "CCNB1", "CENPF", "MCM2", "MCM3", "PCNA", "TYMS"]


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def fetch_json(url, data=None, timeout=120):
    if data is None:
        req = urllib.request.Request(url, headers={"User-Agent": "wb-stage11/1.0"})
    else:
        req = urllib.request.Request(url, data=json.dumps(data).encode(),
                                     headers={"Content-Type": "application/json", "User-Agent": "wb-stage11/1.0"},
                                     method="POST")
    return urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8")


def gene_positions(genes):
    cache = RES / "stage11_gene_positions.tsv.gz"
    if cache.exists():
        out = pd.read_csv(cache, sep="\t")
        log(f"gene positions loaded from cache: {len(out)} genes")
        return out.set_index("gene")["chrom"].astype(str).to_dict(), out.set_index("gene")["start"].astype(int).to_dict()
    rec = []
    for i in range(0, len(genes), 1000):
        chunk = list(genes[i:i+1000])
        raw = fetch_json("https://mygene.info/v3/query",
                         {"q": chunk, "scopes": "symbol", "fields": "symbol,genomic_pos", "species": "human"})
        for hit in json.loads(raw):
            gp = hit.get("genomic_pos")
            if isinstance(gp, list):
                gp = gp[0] if gp else None
            if not isinstance(gp, dict):
                continue
            chrom = str(gp.get("chr", "")).replace("chr", "")
            start = gp.get("start")
            if chrom in {str(x) for x in range(1, 23)} and isinstance(start, int):
                rec.append((hit.get("query", hit.get("symbol")), chrom, start))
        log(f"gene position batch {i//1000+1}: {len(rec)} cumulative")
    out = pd.DataFrame(rec, columns=["gene", "chrom", "start"]).drop_duplicates("gene")
    out.to_csv(cache, sep="\t", index=False, compression="gzip")
    s = out.set_index("gene")
    return s["chrom"].to_dict(), s["start"].to_dict()


def msigdb_sets():
    out = {}
    for name, url in MSIGDB.items():
        txt = fetch_json(url)
        line = txt.strip().splitlines()[0].split("\t")
        out[name] = sorted(set(x for x in line[2:] if x))
        log(f"{name}: {len(out[name])} genes")
    (RES / "stage11_cellcycle_genesets.json").write_text(
        json.dumps({"source": MSIGDB, "genes": out}, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def ortholog_map():
    d = pd.read_csv(RAW / "MGI_HOM_MouseHumanSequence.rpt", sep="\t")
    d = d[d["Common Organism Name"].isin(["mouse, laboratory", "human"])]
    piv = d.pivot_table(index="DB Class Key", columns="Common Organism Name", values="Symbol", aggfunc="first").dropna()
    cnt = d.groupby("DB Class Key")["Common Organism Name"].value_counts().unstack(fill_value=0)
    strict = cnt[(cnt.get("mouse, laboratory", 0) == 1) & (cnt.get("human", 0) == 1)].index
    piv = piv.loc[piv.index.intersection(strict)]
    return dict(zip(piv["mouse, laboratory"], piv["human"]))


def load_hepatocytes():
    mats, obs, gene_names = [], [], None
    for lab, fn in FILES.items():
        with h5py.File(RAW / fn, "r") as f:
            m = f["matrix"]
            X = sparse.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=m["shape"][:])
            names = np.array([x.decode() for x in m["features"]["name"][:]])
        u, inv = np.unique(names, return_inverse=True)
        if len(u) != len(names):
            agg = sparse.csr_matrix((np.ones(len(names), dtype=np.float32),
                                     (inv, np.arange(len(names)))), shape=(len(u), len(names)))
            X = agg @ X
            log(f"{lab}: aggregated {len(names)-len(u)} duplicate gene symbols")
            names = u
        if gene_names is None:
            gene_names = names
        elif not np.array_equal(gene_names, names):
            raise RuntimeError(f"gene order mismatch in {lab}")
        Xl = np.log1p(X.toarray().astype(np.float32) / (np.asarray(X.sum(axis=0)).ravel() + 1) * 1e4).T
        scores = {}
        for ct, gl in MARK.items():
            idx = [int(np.where(gene_names == g)[0][0]) for g in gl if g in set(gene_names)]
            scores[ct] = Xl[:, idx].mean(axis=1) - Xl.mean()
        S = pd.DataFrame(scores)
        ct = S.idxmax(axis=1).to_numpy()
        srt = np.sort(S.to_numpy(), axis=1)
        conf = (srt[:, -1] > 0.15) & ((srt[:, -1] - srt[:, -2]) > 0.05)
        mask = (ct == "hepatocyte") & conf
        mats.append(Xl[mask])
        for j in np.where(mask)[0]:
            obs.append((lab, lab[0], int(j)))
        log(f"{lab}: {X.shape[1]} cells, hepatocytes={mask.sum()}")
    Xh = np.vstack(mats).astype(np.float32)
    O = pd.DataFrame(obs, columns=["sample", "grp", "cell_idx"]).reset_index(drop=True)
    log(f"hepatocyte matrix: {Xh.shape[0]} cells x {Xh.shape[1]} genes")
    return ad.AnnData(X=Xh, obs=O, var=pd.DataFrame(index=gene_names))


def cnv_like(adata):
    chrom, start = gene_positions(adata.var_names)
    pos = pd.DataFrame({"gene": adata.var_names, "chrom": [chrom.get(g) for g in adata.var_names],
                        "start": [start.get(g) for g in adata.var_names]})
    keep = pos["chrom"].isin([str(x) for x in range(1, 23)]) & pos["start"].notna()
    expr = adata.X
    detected = np.asarray((expr > 0).mean(axis=0)).ravel()
    keep &= pd.Series(detected >= 0.05, index=pos.index)
    pos = pos[keep].copy()
    pos["chrom_n"] = pos["chrom"].astype(int)
    pos = pos.sort_values(["chrom_n", "start"])
    gidx = np.asarray([adata.var_names.get_loc(g) for g in pos["gene"]], dtype=int)
    Xg = expr[:, gidx]
    norm = (adata.obs["grp"].to_numpy() == "N")
    if norm.sum() < 10:
        raise RuntimeError("too few adjacent hepatocytes for CNV reference")
    ref_sum = Xg[norm].sum(axis=0)
    # leave-one-out reference for normal cells, full normal reference for tumour cells
    delta = np.empty_like(Xg, dtype=np.float32)
    for c in range(Xg.shape[0]):
        if norm[c]:
            r = (ref_sum - Xg[c]) / (norm.sum() - 1)
        else:
            r = ref_sum / norm.sum()
        delta[c] = Xg[c] - r
    sm = np.empty_like(delta)
    off = 0
    for ch, sub in pos.groupby("chrom", sort=False):
        cols = np.arange(off, off + len(sub))
        sm[:, cols] = uniform_filter1d(delta[:, cols], size=51, axis=1, mode="nearest")
        off += len(sub)
    cnv = np.abs(sm).mean(axis=1)
    frac = (np.abs(sm) > 0.25).mean(axis=1)
    adata.obs["cnv_score"] = cnv
    adata.obs["cnv_frac"] = frac
    return pos, float(np.quantile(cnv[norm], 0.95)), float(cnv[norm].mean() + 3*cnv[norm].std(ddof=1))


def cluster(adata):
    work = adata.copy()
    sc.pp.highly_variable_genes(work, n_top_genes=2000, flavor="seurat", batch_key="sample")
    hv = work[:, work.var.highly_variable.values].copy()
    sc.pp.scale(hv, max_value=10)
    sc.tl.pca(hv, n_comps=30, svd_solver="arpack", rng=np.random.default_rng(SEED))
    sc.pp.neighbors(hv, n_neighbors=15, use_rep="X_pca", rng=np.random.default_rng(SEED))
    sc.tl.leiden(hv, resolution=1.0, key_added="leiden", rng=np.random.default_rng(SEED))
    adata.obs["leiden"] = hv.obs["leiden"].astype(str).to_numpy()
    log(f"Leiden clusters: {adata.obs.leiden.nunique()}")


def score(adata, genes, name):
    idx = np.array([i for i, g in enumerate(adata.var_names) if g in set(genes)])
    if len(idx) == 0:
        adata.obs[name] = 0.0
        return 0
    adata.obs[name] = (adata.X[:, idx].mean(axis=1) - adata.X.mean(axis=1)).astype(float)
    return len(idx)


def welch(a, b, col):
    x, y = a[col].to_numpy(float), b[col].to_numpy(float)
    if len(x) < 5 or len(y) < 5:
        return {"p": float("nan"), "delta": float("nan"), "cohen_d": float("nan")}
    _, p = stats.ttest_ind(x, y, equal_var=False)
    sd = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    return {"p": float(p), "delta": float(x.mean()-y.mean()),
            "cohen_d": float((x.mean()-y.mean())/sd) if sd > 0 else None}


def residual_test(T, N, ctrl):
    x = np.r_[T["late_score"].to_numpy(float), N["late_score"].to_numpy(float)]
    v = np.r_[T[ctrl].to_numpy(float), N[ctrl].to_numpy(float)]
    xz = (x - x.mean()) / (x.std(ddof=0) + 1e-9)
    vz = (v - v.mean()) / (v.std(ddof=0) + 1e-9)
    fit = sm.OLS(xz, sm.add_constant(vz)).fit()
    res = pd.Series(fit.resid, index=np.r_[T.index, N.index])
    comp = pd.DataFrame({"resid": res.to_numpy(), "grp": ["T"]*len(T)+["N"]*len(N)})
    return {"rho": round(float(stats.spearmanr(x, v).statistic), 3),
            "r2": round(float(fit.rsquared), 3),
            "residual_TvsN": welch(comp[comp.grp=="T"], comp[comp.grp=="N"], "resid")}


def main():
    log(f"python={sys.version.split()[0]} scanpy={sc.__version__} seed={SEED}")
    adata = load_hepatocytes()
    pos, thr95, thr3sd = cnv_like(adata)
    thr = max(thr95, thr3sd)
    log(f"CNV threshold q95={thr95:.4f} mean+3sd={thr3sd:.4f} -> final={thr:.4f}")
    cluster(adata)

    # cluster-level malignant annotation
    cl = adata.obs.groupby("leiden", observed=True).agg(
        n=("cnv_score", "size"), mean_cnv=("cnv_score", "mean"),
        tumor_frac=("grp", lambda s: (s=="T").mean())).reset_index()
    cl["malignant_cluster"] = (cl["mean_cnv"] > thr) & (cl["tumor_frac"] > 0.7)
    cl.to_csv(RES / "stage11_cluster_summary.csv", index=False, encoding="utf-8")
    mal_clusters = set(cl.loc[cl.malignant_cluster, "leiden"])
    adata.obs["malignant"] = False
    adata.obs.loc[(adata.obs.grp=="T") & adata.obs.leiden.isin(mal_clusters) &
                  (adata.obs.cnv_score > thr), "malignant"] = True
    T = adata.obs[adata.obs.malignant].copy()
    N = adata.obs[(adata.obs.grp=="N") & (adata.obs.cnv_score <= thr) &
                  (~adata.obs.leiden.isin(mal_clusters))].copy()
    log(f"malignant hepatocytes={len(T)}, CNV-low adjacent hepatocytes={len(N)}")

    gsets = msigdb_sets()
    g2m, e2f = set(gsets["HALLMARK_G2M_CHECKPOINT"]), set(gsets["HALLMARK_E2F_TARGETS"])
    full = g2m | e2f
    m2h = ortholog_map()
    late_mouse = pd.read_csv(RES / "stage2_v2_program_proliferation_late.csv", index_col=0).index
    late_human = set(g for g in (m2h.get(str(x)) for x in late_mouse) if g)
    counts = {
        "full_cc_present": score(adata, full, "full_cc_score"),
        "g2m_present": score(adata, g2m, "g2m_score"),
        "e2f_present": score(adata, e2f, "e2f_score"),
        "sparse7_present": score(adata, SPARSE7, "sparse7_score"),
        "late_present": score(adata, late_human, "late_score"),
    }
    counts["full_cc_overlap_with_late"] = len(full & late_human)
    log(json.dumps(counts))

    # align obs subset with scores
    T = adata.obs.loc[T.index].copy()
    N = adata.obs.loc[N.index].copy()
    raw = welch(T, N, "late_score")
    cnv_check = welch(T, N, "cnv_score")
    out = {
        "run_date": datetime.date.today().isoformat(),
        "data": "GSE326201 H5; hepatocyte marker selection + Leiden + expression-CNV-like score",
        "seed": SEED,
        "thresholds": {"cnv_q95": float(thr95), "cnv_mean3sd": float(thr3sd), "cnv_final": float(thr)},
        "n_malignant": int(len(T)), "n_adjacent_cnv_low": int(len(N)),
        "malignant_clusters": sorted(list(mal_clusters)),
        "gene_counts": counts,
        "cnv_validation_malignant_vs_adjacent": cnv_check,
        "raw_late_malignant_vs_adjacent": raw,
        "residual_tests": {},
        "interpretation": "p>=0.05 after complete cell-cycle residualisation supports proliferation explanation",
    }
    for ctl in ["full_cc_score", "g2m_score", "e2f_score", "sparse7_score"]:
        out["residual_tests"][ctl] = residual_test(T, N, ctl)
        log(f"{ctl}: {json.dumps(out['residual_tests'][ctl])}")
    (RES / "stage11_residual_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    adata.obs.to_csv(RES / "stage11_hepatocyte_cells.csv", encoding="utf-8")
    log("raw=" + json.dumps(raw))
    log("Wrote stage11_cluster_summary.csv, stage11_hepatocyte_cells.csv, stage11_residual_results.json")


if __name__ == "__main__":
    main()
