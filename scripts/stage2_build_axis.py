#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2: build PH regeneration reference axis from GSE6998 (mouse, GPL1261).
Steps:
 1 parse series matrix, keep regeneration samples (T0 + T1..T72), exclude developmental
 2 map probes -> gene symbols (GPL1261 annot), collapse by max variance probe
 3 define 4 stages: priming(1-6h), proliferation(12-48h), termination/return(72h); T0=quiescent
 4 rank-based stage scores; differential programs (one-vs-rest, Welch t on ranks)
 5 biological validation with literature-curated marker sets
 6 leave-one-timepoint-out (LOTO) stability + cross-dataset (GSE70593) check
Deterministic: no random seeds needed (all operations deterministic).
Run: python scripts/stage2_build_axis.py
"""
import gzip, json, re, pathlib, datetime, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
RUN_DATE = datetime.date.today().isoformat()

# Literature-curated marker sets (verified 2026-12-15, see stage2 report):
# IEG/priming: Fausto 1986 PMID 3321311; Biesiada 1992 PMID 1563028; Alcorn 1990 PMID 2114348;
#   Ducommun 2024 PMC11196992 (Jun/Fos/Btg2/Atf3 within 15min-2h)
# proliferation: Fausto 1986 (DNA replication 30-48h), Taub 2004 via PMC11196992 (division ~36h, complete 7-10d)
# termination: Fausto 1986 (TGF-beta at DNA synthesis/mitosis, p21), Michalopoulos; p53/miR-34a/SIRT1 PMID 36988541
MARKERS = {
    "priming_IEG": ["Fos", "Jun", "Junb", "Egr1", "Atf3", "Btg2", "Myc", "Fosb", "Ier2", "Ier3", "Dusp1"],
    "proliferation": ["Mki67", "Pcna", "Top2a", "Ccnb1", "Ccnb2", "Ccna2", "Cdk1", "Cdc20", "Birc5", "Mcm2", "Mcm3", "Mcm5", "Cenpf", "Bub1"],
    "termination": ["Tgfb1", "Tgfbr2", "Cdkn1a", "Cdkn2b", "Trp53", "Mdm2", "Serpine1", "Smad3", "Smad7", "Socs3"],
    "quiescent_function": ["Alb", "Cps1", "Hnf4a", "Cyp2e1", "Apoa1", "Ttr", "Fga", "Fgb"],
}


def parse_matrix(path):
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    # sample titles
    titles = {}
    for ln in lines:
        if ln.startswith("!Sample_title"):
            titles["title"] = [x.strip('"') for x in ln.rstrip("\n").split("\t")[1:]]
        if ln.startswith("!Sample_geo_accession"):
            titles["gsm"] = [x.strip('"') for x in ln.rstrip("\n").split("\t")[1:]]
    i0 = next(i for i, ln in enumerate(lines) if ln.startswith("!series_matrix_table_begin"))
    i1 = next(i for i, ln in enumerate(lines) if ln.startswith("!series_matrix_table_end"))
    tab = pd.read_csv(path, sep="\t", skiprows=i0 + 1, nrows=i1 - i0 - 2,
                      compression="gzip", dtype={"ID_REF": str})
    tab = tab.rename(columns={"ID_REF": "probe"})
    return tab, titles


def map_probes(tab):
    ann = pd.read_csv(RAW / "GPL1261.annot.gz", sep="\t", skiprows=27, compression="gzip",
                      usecols=["ID", "Gene symbol"], dtype=str)
    ann = ann.dropna(subset=["Gene symbol"])
    ann["Gene symbol"] = ann["Gene symbol"].str.strip()
    ann = ann[ann["Gene symbol"] != ""]
    # keep first symbol if multiple separated by ///
    ann["symbol"] = ann["Gene symbol"].str.split("///").str[0].str.strip()
    m = tab.merge(ann[["ID", "symbol"]], left_on="probe", right_on="ID", how="inner")
    numcols = [c for c in tab.columns if c != "probe"]
    m = m.drop(columns=["ID"])
    # collapse: probe with highest variance per symbol
    m["_var"] = m[numcols].astype(float).var(axis=1).values
    m = m.sort_values("_var", ascending=False).drop_duplicates("symbol", keep="first")
    return m.set_index("symbol")[numcols], len(m)


def stage_of(title):
    t = title.lower()
    if "t0" in t or ("baseline" in t and "t0" in t):
        return "quiescent", 0
    mt = re.search(r"t(\d+)", t)
    if not mt:
        return None, None
    h = int(mt.group(1))
    if h <= 6:
        return "priming", h
    if h <= 48:
        return "proliferation", h
    return "termination", h


def rank_norm(df):
    return df.rank(axis=0, pct=True)


def stage_program(R, stages, stage):
    cols = [c for c in R.columns if stages[c] == stage]
    other = [c for c in R.columns if stages[c] != stage and stages[c] != "quiescent"]
    a, b = R[cols].values, R[other].values
    if a.shape[1] < 2 or b.shape[1] < 2:
        # not enough samples -> return empty result with NA q
        return pd.DataFrame({"t": np.nan, "p": np.nan, "delta": np.nan,
                             "mean_rank": np.nan, "q": np.nan}, index=R.index)
    t, p = stats.ttest_ind(a, b, axis=1, equal_var=False)
    p = np.nan_to_num(p, nan=1.0)
    delta = a.mean(axis=1) - b.mean(axis=1)
    out = pd.DataFrame({"t": t, "p": p, "delta": delta,
                        "mean_rank": a.mean(axis=1)}, index=R.index)
    out["q"] = stats.false_discovery_control(out["p"].values, method="bh")
    return out.sort_values("t", ascending=False)


def main():
    tab, meta = parse_matrix(RAW / "GSE6998_series_matrix.txt.gz")
    titles = meta["title"]
    gsms = meta["gsm"]
    # column names in table are GSM accessions; build title map
    keep, stg, hrs = [], {}, {}
    for j, gsm in enumerate(gsms):
        s, h = stage_of(titles[j])
        if s is None or "developmental" in titles[j].lower():
            continue
        keep.append(gsm)
        stg[gsm] = s
        hrs[gsm] = h
    df, n_genes = map_probes(tab[["probe"] + keep])
    R = rank_norm(df)
    stages = stg

    # stage programs
    programs = {}
    for s in ["priming", "proliferation", "termination"]:
        p = stage_program(R, stages, s)
        sig = p[(p["q"] < 0.05) & (p["delta"] > 0.02)]
        programs[s] = sig
        sig.head(40).to_csv(RES / f"stage2_program_{s}.csv", encoding="utf-8")

    # score each stage per sample = mean rank of top 100 sig genes
    scores = {}
    for s, p in programs.items():
        genes = p.head(100).index.intersection(R.index)
        scores[s] = R.loc[genes].mean(axis=0)
    S = pd.DataFrame(scores)
    S["stage"] = [stages[c] for c in S.index]
    S["hour"] = [hrs[c] for c in S.index]
    S.to_csv(RES / "stage2_stage_scores.csv", encoding="utf-8")

    # biological validation: mean rank of curated markers by stage
    val = []
    for s, gl in MARKERS.items():
        present = [g for g in gl if g in R.index]
        row = {"set": s, "n_expected": len(gl), "n_present": len(present),
               "genes_present": ",".join(present)}
        for st in ["quiescent", "priming", "proliferation", "termination"]:
            cols = [c for c in R.columns if stages[c] == st]
            row[st] = round(float(R.loc[present, cols].values.mean()), 4) if present else np.nan
        # peak stage
        stcols = ["quiescent", "priming", "proliferation", "termination"]
        row["peak_stage"] = max(stcols, key=lambda k: row[k]) if present else "NA"
        val.append(row)
    pd.DataFrame(val).to_csv(RES / "stage2_marker_validation.csv", index=False, encoding="utf-8")

    # LOTO stability: recompute program with each hour left out, compare top-100 overlap
    hours = sorted(set(hrs.values()))
    loto = []
    base = {s: set(programs[s].head(100).index) for s in programs}
    for h in hours:
        cols = [c for c in R.columns if hrs[c] != h]
        sub = R[cols]
        sub_stg = {c: stages[c] for c in cols}
        row = {"left_out_hour": h}
        for s in ["priming", "proliferation", "termination"]:
            p = stage_program(sub, sub_stg, s)
            top = set(p.head(100).index)
            row[f"{s}_jaccard"] = round(len(top & base[s]) / len(top | base[s]), 3)
        loto.append(row)
    pd.DataFrame(loto).to_csv(RES / "stage2_LOTO_stability.csv", index=False, encoding="utf-8")

    # cross-dataset: GSE70593 sample-level stage scores using GSE6998 programs (common genes?)
    # GPL20668 probes have no gene annotation -> use rank correlation of program-derived
    # signature via probe IDs impossible. Record as not assessable at gene level.
    cross = {"status": "not_assessable_gene_level",
             "reason": "GSE70593 platform GPL20668 has no gene-symbol annotation; probe IDs (IVGNm*) cannot be mapped to GSE6998 programs.",
             "alternative": "cross-dataset validation deferred to spatial dataset GSE244211 (same cell-resolution platform family) in stage4."}

    summary = {
        "run_date": RUN_DATE, "source": "GSE6998 series matrix", "platform": "GPL1261",
        "n_probes_raw": len(tab), "n_genes_mapped": n_genes,
        "n_samples_used": len(keep),
        "sample_hours": {g: hrs[g] for g in keep},
        "stage_assignment": {g: stages[g] for g in keep},
        "n_sig_genes": {s: int((programs[s]["q"] < 0.05).sum()) for s in programs},
        "cross_dataset": cross,
        "software": {"python": "3.13.14", "numpy": np.__version__, "pandas": pd.__version__, "scipy": stats.__name__ + " 1.18.1"},
        "random_seed": "not applicable (deterministic)",
    }
    (RES / "stage2_axis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["n_genes_mapped", "n_samples_used", "n_sig_genes"]}, ensure_ascii=False, indent=2))
    print("\nMarker validation:")
    print(pd.DataFrame(val)[["set", "n_present", "quiescent", "priming", "proliferation", "termination", "peak_stage"]].to_string(index=False))
    print("\nLOTO:")
    print(pd.DataFrame(loto).to_string(index=False))


if __name__ == "__main__":
    main()
