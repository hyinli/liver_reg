#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage20 (direction 1): verify the post-PHx late-phase metabolic rebound
against (a) FPKM normalisation / global-shift artefacts in GSE243302 and
(b) independent spatial panel GSE244211 (72h vs 14d/3m/6m).

Deterministic: seed 20261229.
"""
import datetime, gzip, json, pathlib, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
SEED = 20261229


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def main():
    out = {"run_date": datetime.date.today().isoformat(), "seed": SEED}
    fp = pd.read_csv(RAW / "GSE243302_FPKM.txt.gz", sep="\t", index_col=0)
    ph_cols = [c for c in fp.columns if c.startswith("PHx_") or c.lower().startswith("control")]
    fp = fp[ph_cols]
    groups = {
        "control": ["Control_2", "control_l"],
        "6h": ["PHx_6h_1", "PHx_6h_2"], "12h": ["PHx_12h_1", "PHx_12h_2"],
        "24h": ["PHx_24h_1", "PHx_24h_2"], "48h": ["PHx_48h_1", "PHx_48h_2"],
        "72h": ["PHx_72h_1", "PHx_72h_2"], "7d": ["PHx_7d_1", "PHx_7d_2"],
        "14d": ["PHx_14d_1", "PHx_14d_2"], "21d": ["PHx_21d_1", "PHx_21d_2"],
    }
    groups = {k: [c for c in v if c in fp.columns] for k, v in groups.items()}
    F = pd.DataFrame({k: fp[v].mean(axis=1) for k, v in groups.items()})
    L = np.log2(F + 1.0)
    late = L[["7d", "14d", "21d"]].mean(axis=1)
    m_genes = sorted(L.index[((late - L["72h"]) > 0.4) & (late > 1.0) &
                             ((late - L["control"]) > 0.3)])
    # normalisation diagnostics
    out["normalisation"] = {
        "total_FPKM_by_time": {k: round(float(F[k].sum()), 1) for k in groups},
        "median_FPKM_by_time": {k: round(float(F[k].median()), 3) for k in groups},
        "upperquartile_FPKM_by_time": {k: round(float(F[k].quantile(0.75)), 3) for k in groups},
        "n_genes_FPKM_gt1_by_time": {k: int((F[k] > 1).sum()) for k in groups},
    }
    e2s = dict(pd.read_csv(RES / "stage18_ensmusg_symbol.tsv.gz", sep="\t")[["ensembl", "symbol"]].values)
    Ls = L.copy()
    Ls.index = [e2s.get(str(i), str(i)) for i in L.index]
    Ls = Ls.groupby(level=0).mean()
    late_s = Ls[["7d", "14d", "21d"]].mean(axis=1)
    hk = ["Actb", "Gapdh", "B2m", "Rplp0", "Hprt", "Tbp", "Ppia"]
    hk = [g for g in hk if g in Ls.index]
    out["normalisation"]["housekeeping_log2FC_late_vs_control"] = {
        g: round(float(late_s[g] - Ls.loc[g, "control"]), 3) for g in hk}
    log("normalisation diagnostics done")

    # alternative normalisations applied to sample-level FPKM before log2
    raw = fp.copy()
    norm_variants = {"raw_FPKM": raw}
    norm_variants["total_scaled"] = raw.div(raw.sum(axis=0), axis=1) * raw.sum(axis=0).mean()
    nz_med = raw.apply(lambda c: c[c > 0].median())
    norm_variants["nonzero_median_scaled"] = raw.div(nz_med, axis=1) * nz_med.mean()
    uq = raw.apply(lambda c: c[c > 0].quantile(0.75))
    norm_variants["upperquartile_scaled"] = raw.div(uq, axis=1) * uq.mean()
    # DESeq-style median-of-ratios on genes expressed >1 in all samples
    ref = np.exp(np.log(raw.replace(0, np.nan)).mean(axis=1))
    ok = (raw > 1).all(axis=1) & ref.notna()
    sf = (raw.loc[ok].div(ref[ok], axis=0)).median(axis=0)
    norm_variants["median_of_ratios_scaled"] = raw.div(sf, axis=1) * sf.mean()

    glob = {}
    for name, mat in norm_variants.items():
        G = pd.DataFrame({k: mat[v].mean(axis=1) for k, v in groups.items()})
        LG = np.log2(G + 1.0)
        gl = LG[["7d", "14d", "21d"]].mean(axis=1)
        d = gl.loc[m_genes] - LG.loc[m_genes, "control"]
        all_d = gl - LG["control"]
        glob[name] = {
            "frac_178_above_ctrl_0p3": round(float((d > 0.3).mean()), 4),
            "median_d178_late_vs_ctrl": round(float(d.median()), 4),
            "median_allgenes_late_vs_ctrl": round(float(all_d.median()), 4),
            "frac_allgenes_above_ctrl_0p3": round(float((all_d > 0.3).mean()), 4),
            "median_d178_late_vs_72h": round(float((gl.loc[m_genes] - LG.loc[m_genes, "72h"]).median()), 4),
        }
    out["normalisation_robustness"] = glob
    log("normalisation: " + json.dumps(glob))

    # GSE244211 spatial panel: 72h vs 14d / 3m / 6m
    import importlib.util
    spec = importlib.util.spec_from_file_location("s2b", ROOT / "scripts" / "stage2b_termination_anchor.py")
    s2b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s2b)
    mats = {k: s2b.load_counts(RAW / fn) for k, fn in s2b.FILES.items()}
    common = set.intersection(*[set(m.columns) for m in mats.values()])
    func = [g for g in s2b.FUNCTION if g in common]
    cyc = [g for g in s2b.CYCLE if g in common]
    fracs = {}
    for k, m in mats.items():
        tot = m.sum(axis=1).replace(0, np.nan)
        n = m.div(tot, axis=0)
        fracs[k] = {"cycle": float(n[cyc].sum(axis=1).mean()),
                    "function": float(n[func].sum(axis=1).mean()),
                    "n_cells": int(len(m))}
    late_keys = ["14d_rep1", "14d_rep2", "3m", "6m"]
    early_keys = ["72h_rep1", "72h_rep2"]
    c_late = np.mean([fracs[k]["cycle"] for k in late_keys])
    c_early = np.mean([fracs[k]["cycle"] for k in early_keys])
    f_late = np.mean([fracs[k]["function"] for k in late_keys])
    f_early = np.mean([fracs[k]["function"] for k in early_keys])
    # per-gene direction on panel, 72h vs late
    per_gene = {}
    for g in func + cyc:
        v_early = np.mean([(mats[k][g] / mats[k].sum(axis=1).replace(0, np.nan)).mean() for k in early_keys])
        v_late = np.mean([(mats[k][g] / mats[k].sum(axis=1).replace(0, np.nan)).mean() for k in late_keys])
        per_gene[g] = {"early": round(float(v_early), 6), "late": round(float(v_late), 6),
                       "ratio": round(float(v_late / (v_early + 1e-12)), 3)}
    out["GSE244211_spatial"] = {
        "panel_function_genes": func, "panel_cycle_genes": cyc,
        "by_sample": fracs,
        "cycle_early_mean": round(c_early, 6), "cycle_late_mean": round(c_late, 6),
        "cycle_late_over_early": round(c_late / (c_early + 1e-12), 3),
        "function_early_mean": round(f_early, 6), "function_late_mean": round(f_late, 6),
        "function_late_over_early": round(f_late / (f_early + 1e-12), 3),
        "n_function_up": int(sum(1 for g in func if per_gene[g]["ratio"] > 1)),
        "n_function_total": len(func),
        "per_gene": per_gene,
        "limitation": "no 0h/untreated sample in downloaded 6 samples; cannot test above-baseline overshoot, only 72h->14d/3m/6m direction",
    }
    log("GSE244211: " + json.dumps({k: v for k, v in out["GSE244211_spatial"].items()
                                   if k not in ("by_sample", "per_gene")}))
    (RES / "stage20_termination_external_check.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log("wrote stage20_termination_external_check.json")


if __name__ == "__main__":
    main()
