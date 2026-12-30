#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2b (limitation fix, path A+B): derive a TERMINATION/RETURN anchor from
GSE244211 spatial data (late time points 14d/3m/6m) using its 100-gene panel.
The panel lacks Mki67/Top2a/Birc5 but contains Ccna1/Ccnb1/Ccnd1/Ccne1 (cell cycle)
and mature-function zonation genes (Cps1/Cyp2e1/G6pc/Ass1) -> build a
REGRESSION SCORE = mature function - cell cycle, comparable across samples.
Output: per-cell scores and per-timepoint summary; downstream axis uses these
as the missing termination anchor.
"""
import gzip, pathlib, json, datetime, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RES = ROOT / "results"
RUN_DATE = datetime.date.today().isoformat()

FILES = {
    "72h_rep1": "GSM7808706_32696-Slide1_B1_results.txt.gz",
    "72h_rep2": "GSM7808707_32696-Slide2_D1_results.txt.gz",
    "14d_rep1": "GSM7808708_32696-Slide3_B1-1_results.txt.gz",
    "14d_rep2": "GSM7808709_32696-Slide3_C1_results.txt.gz",
    "3m":       "GSM7808711_32696-Slide1_D2_results.txt.gz",
    "6m":       "GSM7808712_32696-Slide2_D2_results.txt.gz",
}
CYCLE = ["Ccna1", "Ccnb1", "Ccnd1", "Ccne1"]
FUNCTION = ["Cps1", "Cyp2e1", "Cyp1a2", "G6pc", "Ass1", "Fbp1", "Glul", "Pck1", "Apom", "Apof"]


def load_counts(path):
    # columns: x, y, cell_id, gene, (blank); 1 molecule per row
    genes, cells = [], []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 4:
                continue
            cells.append(p[2]); genes.append(p[3])
    df = pd.DataFrame({"cell": cells, "gene": genes})
    mat = df.groupby(["cell", "gene"]).size().unstack(fill_value=0)
    return mat


def main():
    summaries, all_scores = [], []
    # first pass: load all, compute raw fractions with common gene sets
    loaded = {}
    for label, fn in FILES.items():
        mat = load_counts(RAW / fn)
        tot = mat.sum(axis=1).replace(0, np.nan)
        norm = mat.div(tot, axis=0)
        loaded[label] = (mat, norm)
    common = set.intersection(*[set(m.columns) for m, _ in loaded.values()])
    cycle_g = [g for g in CYCLE if g in common]
    func_g = [g for g in FUNCTION if g in common]
    # pooled cell-level values across all samples for global z-scaling
    pooled_cycle, pooled_func = [], []
    for label, (mat, norm) in loaded.items():
        pooled_cycle.append(norm[cycle_g].mean(axis=1).values)
        pooled_func.append(norm[func_g].mean(axis=1).values)
    pc = np.concatenate(pooled_cycle); pf = np.concatenate(pooled_func)
    mu_c, sd_c = pc.mean(), pc.std(ddof=1) + 1e-9
    mu_f, sd_f = pf.mean(), pf.std(ddof=1) + 1e-9

    for label, (mat, norm) in loaded.items():
        cycle = norm[cycle_g].mean(axis=1)
        func = norm[func_g].mean(axis=1)
        # GLOBAL z-score (same reference across samples)
        score = (func - mu_f) / sd_f - (cycle - mu_c) / sd_c
        all_scores.append(pd.DataFrame({"sample": label, "cell": mat.index,
                                        "cycle": cycle, "function": func, "regression_score": score}))
        summaries.append({"sample": label, "n_cells": len(mat),
                          "n_genes_panel": mat.shape[1],
                          "n_cycle_genes": len(cycle_g), "n_function_genes": len(func_g),
                          "mean_cycle_frac": round(float(cycle.mean()), 5),
                          "mean_function_frac": round(float(func.mean()), 5),
                          "mean_regression_score": round(float(score.mean()), 4)})
        print(f"{label}: cells={len(mat)} cycle={cycle.mean():.5f} func={func.mean():.5f} score={score.mean():.4f}")

    pd.DataFrame(summaries).to_csv(RES / "stage2b_termination_summary.csv", index=False, encoding="utf-8")
    pd.concat(all_scores, ignore_index=True).to_csv(RES / "stage2b_cell_regression_scores.csv", index=False, encoding="utf-8")

    # anchor definition: same-platform comparison 72h (proliferation peak) vs late (termination)
    s = pd.DataFrame(summaries)
    def grp(prefix):
        v = s[s["sample"].str.startswith(prefix)]
        return float(v["mean_cycle_frac"].mean()), float(v["mean_regression_score"].mean())
    c72, r72 = grp("72h")
    c14, r14 = grp("14d")
    clate = float(s[s["sample"].isin(["3m", "6m"])]["mean_cycle_frac"].mean())
    rlate = float(s[s["sample"].isin(["3m", "6m"])]["mean_regression_score"].mean())
    anchor = {"run_date": RUN_DATE,
              "panel": "100-gene WNT/zonation/cell-cycle panel (GSE244211)",
              "n_samples": len(FILES), "total_cells": int(s["n_cells"].sum()),
              "limitation": "panel lacks Mki67/Top2a/Birc5; uses Ccna1/Ccnb1/Ccnd1/Ccne1 instead",
              "cycle_fraction_72h": round(c72, 5),
              "cycle_fraction_14d": round(c14, 5),
              "cycle_fraction_3m_6m": round(clate, 5),
              "regression_score_72h": round(r72, 4),
              "regression_score_14d": round(r14, 4),
              "regression_score_3m_6m": round(rlate, 4),
              "cycle_drop_72h_to_late_fold": round(c72 / clate, 2) if clate > 0 else None,
              "interpretation": ("falling cell-cycle fraction and rising regression score from 72h to 3m/6m "
                                 "on the SAME platform marks the termination/return anchor")}
    (RES / "stage2b_anchor.json").write_text(json.dumps(anchor, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nANCHOR:", json.dumps(anchor, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
