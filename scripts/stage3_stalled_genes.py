#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 3 core: stalled-program test.
Definition (H1): genes TRANSIENT in regeneration (peak early, fall back by 72h)
but PERSISTENTLY HIGH in tumours vs adjacent non-tumour liver.
- transient from GSE6998 (mouse PHx time course)
- persistence from TCGA-LIHC tumour (01) vs adjacent (11)
- mouse->human via MGI 1:1 orthologs
- enrichment: hypergeometric against GO-ish curated categories (marker sets)
Deterministic. Run: python scripts/stage3_stalled_genes.py
"""
import json, pathlib, datetime, sys, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
RUN_DATE = datetime.date.today().isoformat()
sys.path.insert(0, str(ROOT / "scripts"))
from stage3_bulk_projection import ortholog_map


def load_mouse_series():
    from stage2_axis_v2 import parse_matrix, map_probes
    import re
    tab, titles, gsms = parse_matrix(RAW / "GSE6998_series_matrix.txt.gz")
    keep, hrs = [], []
    for j, g in enumerate(gsms):
        t = titles[j].lower()
        if "developmental" in t:
            continue
        m = re.search(r"t(\d+)", t)
        if m:
            keep.append(g); hrs.append(int(m.group(1)))
    df = map_probes(tab[["probe"] + keep])
    df.columns = hrs
    hours = sorted(set(hrs))
    return pd.DataFrame({h: df[h].median(axis=1) for h in hours})


def main():
    m2h = ortholog_map()
    X = load_mouse_series()  # genes x hours (vsn scale)
    # transient: peak at early hour (1/2/6) AND >=1.5x higher than 72h; and peak > T0
    early = [1, 2, 6]
    peak_early = X[early].max(axis=1)
    late = X[72]
    base = X[0]
    transient = (peak_early > base + 20) & (peak_early > late + 20) & (peak_early > late * 1.5)
    tg_mouse = X.index[transient].tolist()
    tg_human = sorted({m2h[g] for g in tg_mouse if g in m2h})
    print(f"transient mouse genes={len(tg_mouse)}; human orthologs={len(tg_human)}")

    # TCGA tumour vs adjacent
    E = pd.read_csv(RAW / "TCGA_LIHC_HiSeqV2.gz", sep="\t", index_col=0)
    E.index = E.index.astype(str).str.upper()
    tumor = [c for c in E.columns if c.split("-")[-1].startswith("0")]
    normal = [c for c in E.columns if c.split("-")[-1].startswith("1")]
    present = [g for g in tg_human if g in E.index]
    d = E.loc[present, tumor].mean(axis=1) - E.loc[present, normal].mean(axis=1)
    # persistent = up in tumour (log2FC > 0.5)
    persistent = d[d > 0.5].index.tolist()
    print(f"present in TCGA={len(present)}; persistently high in tumour={len(persistent)}")

    pd.DataFrame({"gene": tg_human, "in_TCGA": [g in E.index for g in tg_human],
                  "tumor_minus_adjacent": [float(d.get(g, np.nan)) for g in tg_human]}
                 ).to_csv(RES / "stage3_stalled_genes.csv", index=False, encoding="utf-8")

    # comparison: random gene sets - is persistent fraction enriched?
    n_pers = len(persistent); n_pres = len(present)
    rng = np.random.default_rng(20261215)
    null = []
    for _ in range(500):
        rs = rng.choice(E.index, n_pres, replace=False)
        dd = E.loc[rs, tumor].mean(axis=1) - E.loc[rs, normal].mean(axis=1)
        null.append((dd > 0.5).sum())
    null = np.array(null)
    emp_p = (null >= n_pers).sum() + 1
    emp_p /= (len(null) + 1)
    # also: are stalled genes simply proliferation genes?
    PROLIF = {"MKI67","PCNA","TOP2A","CCNB1","CCNB2","CCNA2","CDK1","CDC20","BIRC5","MCM2","MCM3","MCM5","CENPF","BUB1","RRM2","TYMS"}
    overlap = sorted(set(persistent) & PROLIF)

    summary = {"run_date": RUN_DATE, "definition": "transient in PH (early peak >T0 and >1.5x 72h) AND persistently high in HCC vs adjacent (log2FC>0.5)",
               "n_transient_mouse": len(tg_mouse), "n_transient_human_orthologs": len(tg_human),
               "n_present_TCGA": n_pres, "n_persistent_in_tumour": n_pers,
               "persistent_fraction": round(n_pers / n_pres, 4) if n_pres else None,
               "random_set_mean_persistent": round(float(null.mean()), 2),
               "empirical_p_enrichment": round(float(emp_p), 5),
               "overlap_with_proliferation_genes": overlap,
               "note": "empirical p <0.05 means stalled program is enriched beyond random; overlap shows if it is just proliferation"}
    (RES / "stage3_stalled_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
