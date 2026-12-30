#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage17 P3: GSE156625 onco-fetal data-driven candidate(c) test.

GSE156625 HCCF h5ad contains 109,238 cells with NormalvsTumor categories
F1/F2 (human fetal liver), Normal (adult normal liver), Tumor (HCC), plus raw
.counts for 20,417 genes. Hepatocyte-like cells are selected by hepatocyte
marker score > 0.5 and immune marker score < 0 in each compartment. A data-
driven fetal hepatocyte programme is extracted from F2 fetal hepatocytes vs
adult normal hepatocytes, stripped of cell-cycle-correlated genes, and tested in
HCC hepatocyte-like cells against adult normal hepatocytes with complete-cycle
matching and expression/cycle-matched random gene sets.

Deterministic: seed 20261229.
"""
import datetime
import importlib.util
import json
import pathlib
import sys
import warnings
import h5py
import numpy as np
import pandas as pd
from scipy import sparse, stats

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
SEED = 20261229
H5AD = RAW / "GSE156625_HCCFscanpyobj.h5ad"


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sparse_score(X, gidx, genes):
    idx = [gidx[g] for g in genes if g in gidx]
    sig = np.asarray(X[:, idx].mean(axis=1)).ravel() if idx else np.zeros(X.shape[0])
    base = np.asarray(X.mean(axis=1)).ravel()
    return (sig - base).astype(float)


def main():
    s15 = load_module("stage15_mod", ROOT / "scripts" / "stage15_matched_cc_control.py")
    s11 = load_module("stage11_mod", ROOT / "scripts" / "stage11_precise_hepatocyte_cc.py")
    log(f"python={sys.version.split()[0]} seed={SEED}")
    with h5py.File(H5AD, "r") as f:
        obs = f["obs"][()]
        genes = np.array([x.decode() for x in f["raw.var"]["index"]])
        X = sparse.csr_matrix((f["raw.X"]["data"][:], f["raw.X"]["indices"][:], f["raw.X"]["indptr"][:]),
                              shape=(len(obs), len(genes)))
        nt = np.array([x.decode() for x in f["uns"]["NormalvsTumor_categories"][:]])[obs["NormalvsTumor"]]
        pno = np.array([x.decode() for x in f["uns"]["patientno_categories"][:]])[obs["patientno"]]
    gidx = {g: i for i, g in enumerate(genes)}

    rs = np.asarray(X.sum(axis=1)).ravel()
    Xn = X.multiply((1e4 / np.maximum(rs, 1.0))[:, None]).tocsr()
    Xn.data = np.log1p(Xn.data).astype(np.float32)
    log(f"loaded {Xn.shape} cells x genes, nnz={Xn.nnz}")

    js = json.loads((RES / "stage11_cellcycle_genesets.json").read_text(encoding="utf-8"))["genes"]
    m2h = s11.ortholog_map()
    late_mouse = pd.read_csv(RES / "stage2_v2_program_proliferation_late.csv", index_col=0).index
    late = sorted(set(g for g in (m2h.get(str(x)) for x in late_mouse) if g))
    full = sorted(set(js["HALLMARK_G2M_CHECKPOINT"]) | set(js["HALLMARK_E2F_TARGETS"]))
    hep_m = ["ALB", "APOA1", "APOA2", "APOB", "TTR", "FGA", "FGB", "HP", "SERPINA1", "CYP2E1", "ASGR1"]
    imm_m = ["PTPRC", "CD3D", "CD3E", "LYZ", "CD68"]

    hs = sparse_score(Xn, gidx, hep_m)
    is_ = sparse_score(Xn, gidx, imm_m)
    meta = pd.DataFrame({"nt": nt, "patient": pno, "hepatocyte": hs, "immune": is_})
    meta["hep_like"] = (meta.hepatocyte > 0.5) & (meta.immune < 0)
    groups = {
        "Fetal_hep": meta[(meta.nt.isin(["F1", "F2"])) & meta.hep_like].index.to_numpy(),
        "Adult_hep": meta[(meta.nt == "Normal") & meta.hep_like].index.to_numpy(),
        "Tumor_hep": meta[(meta.nt == "Tumor") & meta.hep_like].index.to_numpy(),
    }
    log("hepatocyte-like groups: " + json.dumps({k: len(v) for k, v in groups.items()}))

    meta["full_cc"] = sparse_score(Xn, gidx, full)
    meta["g2m"] = sparse_score(Xn, gidx, js["HALLMARK_G2M_CHECKPOINT"])
    meta["e2f"] = sparse_score(Xn, gidx, js["HALLMARK_E2F_TARGETS"])
    meta["late_human"] = sparse_score(Xn, gidx, late)
    meta["sparse7"] = sparse_score(Xn, gidx, ["BUB1", "CCNB1", "CENPF", "MCM2", "MCM3", "PCNA", "TYMS"])

    # Data-driven fetal hepatocyte signature: F2 fetal vs adult normal hepatocyte-like
    mf = np.asarray(Xn[groups["Fetal_hep"]].mean(axis=0)).ravel()
    mn = np.asarray(Xn[groups["Adult_hep"]].mean(axis=0)).ravel()
    lfc = np.log2((mf + 0.1) / (mn + 0.1))
    ok = (mf > 0.2) & np.isfinite(lfc)
    cand = np.where(ok)[0]
    top_idx = cand[np.argsort(lfc[cand])[::-1][:200]]
    top_genes = genes[top_idx].tolist()

    rng = np.random.default_rng(SEED)
    fetal_sample = rng.choice(groups["Fetal_hep"], size=min(3000, len(groups["Fetal_hep"])), replace=False)
    sub_idx = np.concatenate([groups["Tumor_hep"], groups["Adult_hep"], fetal_sample])
    sub = meta.loc[sub_idx].copy().reset_index(drop=True)
    Xs = Xn[sub_idx, :].toarray().astype(np.float32)
    cc = sub["full_cc"].to_numpy(float)
    corr_cc = np.array([np.corrcoef(Xs[:, j], cc)[0, 1] if Xs[:, j].std() > 1e-9 else 0.0
                        for j in range(Xs.shape[1])])
    cycle_filtered = [g for g, j in zip(top_genes, [gidx[g] for g in top_genes]) if abs(corr_cc[j]) <= 0.2][:100]
    log(f"fetal signature: top200={len(top_genes)}, cycle-independent={len(cycle_filtered)}")

    sub["fetal_top200"] = Xs[:, [gidx[g] for g in top_genes]].mean(axis=1) - Xs.mean(axis=1)
    sub["fetal_indep"] = Xs[:, [gidx[g] for g in cycle_filtered]].mean(axis=1) - Xs.mean(axis=1)
    sub["grp"] = np.where(sub.index < len(groups["Tumor_hep"]), "Tumor_hep",
                          np.where(sub.index < len(groups["Tumor_hep"]) + len(groups["Adult_hep"]),
                                   "Adult_hep", "Fetal_hep"))
    n_t, n_a = len(groups["Tumor_hep"]), len(groups["Adult_hep"])
    sub["grp"] = ["Tumor_hep"]*n_t + ["Adult_hep"]*n_a + ["Fetal_hep"]*len(fetal_sample)

    null_t200, _, nb = s15.matched_gene_null(Xs, genes, top_genes, cc)
    null_ind, _, _ = s15.matched_gene_null(Xs, genes, cycle_filtered, cc)
    log(f"generated {null_t200.shape[0]} matched null sets, bins={nb}")

    out = {
        "run_date": datetime.date.today().isoformat(),
        "dataset": "GSE156625 HCCF h5ad (PMID 32976798); fetal / adult normal / HCC hepatocyte-like",
        "seed": SEED, "n_groups": {k: len(v) for k, v in groups.items()},
        "sub_n": {"Tumor_hep": n_t, "Adult_hep": n_a, "Fetal_hep": len(fetal_sample)},
        "fetal_top_genes": top_genes[:30], "fetal_indep_genes": cycle_filtered[:30],
        "null_bins": nb, "comparisons": {},
    }
    for sname, null in [("fetal_top200", null_t200), ("fetal_indep", null_ind)]:
        for label, g1, g2 in [("Fetal_vs_Adult_control", "Fetal_hep", "Adult_hep"),
                              ("Tumor_vs_Adult_primary", "Tumor_hep", "Adult_hep"),
                              ("Tumor_vs_Fetal", "Tumor_hep", "Fetal_hep")]:
            T = sub.index[sub.grp == g1].to_numpy()
            N = sub.index[sub.grp == g2].to_numpy()
            raw_delta = float(sub.loc[T, sname].mean() - sub.loc[N, sname].mean())
            pairs, sd = s15.match_pairs(sub, T, N, "full_cc", k=1)
            d_raw = s15.matched_diff(sub, pairs, sname)
            d_null = np.vstack([s15.matched_diff(pd.DataFrame({"y": v}), pairs, "y") for v in null])
            st = s15.signflip_p(d_raw)
            st["empirical_p_vs_matched_null"] = s15.empirical_p(st["mean_delta"], d_null.mean(axis=1))
            st["null_mean"] = float(d_null.mean(axis=1).mean())
            st["null_sd"] = float(d_null.mean(axis=1).std(ddof=1))
            st["z_vs_null"] = float((st["mean_delta"] - st["null_mean"]) / (st["null_sd"] + 1e-9))
            st["smd_fullcc_pre"] = float((sub.loc[T, "full_cc"].mean() - sub.loc[N, "full_cc"].mean()) / sd)
            mt, mn = [a for a, b in pairs], [b for a, b in pairs]
            st["smd_fullcc_post"] = float((sub.loc[mt, "full_cc"].mean() - sub.loc[mn, "full_cc"].mean()) / sd)
            st["raw_delta"] = raw_delta
            st["mixedlm"] = s15.mixedlm(sub, T, N, sname, "full_cc", "patient")
            out["comparisons"][f"{sname}|{label}"] = st
            log(f"{sname}|{label}: " + json.dumps(st))

    th = sub[sub.grp == "Tumor_hep"]
    out["Tumor_hep_correlations"] = {
        "fetal_indep_vs_late": float(stats.spearmanr(th["fetal_indep"], th["late_human"]).statistic),
        "fetal_indep_vs_fullcc": float(stats.spearmanr(th["fetal_indep"], th["full_cc"]).statistic),
        "late_vs_fullcc": float(stats.spearmanr(th["late_human"], th["full_cc"]).statistic),
    }
    log("Tumor_hep correlations: " + json.dumps(out["Tumor_hep_correlations"]))
    sub.to_csv(RES / "stage17_gse156625_cells.csv", index=False, encoding="utf-8")
    (RES / "stage17_gse156625_fetal_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log("wrote stage17_gse156625_fetal_results.json")


if __name__ == "__main__":
    main()
