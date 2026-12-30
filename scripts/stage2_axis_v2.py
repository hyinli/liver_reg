#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2 v2: data-driven stage definition using observed GSE6998 kinetics.
Key correction vs v1: in this dataset proliferation genes peak at 48-72h, so
72h is late-proliferation, NOT termination. Termination/return is not covered
by GSE6998 (requires GSE244211 14d/3m/6m, deferred to stage4).
Stages: quiescent=T0; priming=1-6h; proliferation=12-72h (early 12-30, late 48-72).
"""
import gzip, json, re, pathlib, datetime, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
RUN_DATE = datetime.date.today().isoformat()

MARKERS = {
    "priming_IEG": ["Fos", "Jun", "Junb", "Egr1", "Atf3", "Btg2", "Myc", "Fosb", "Ier2", "Ier3", "Dusp1"],
    "cell_cycle": ["Mki67", "Pcna", "Top2a", "Ccnb1", "Ccnb2", "Ccna2", "Cdk1", "Cdc20", "Birc5", "Mcm2", "Mcm3", "Mcm5", "Cenpf", "Bub1"],
    "growth_arrest_TGFb": ["Cdkn1a", "Cdkn2b", "Serpine1", "Smad3", "Smad7", "Socs3", "Tgfb1", "Trp53", "Mdm2"],
}


def parse_matrix(path):
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    titles = gsm = None
    for ln in lines:
        if ln.startswith("!Sample_title"):
            titles = [x.strip('"') for x in ln.rstrip("\n").split("\t")[1:]]
        if ln.startswith("!Sample_geo_accession"):
            gsm = [x.strip('"') for x in ln.rstrip("\n").split("\t")[1:]]
    i0 = next(i for i, ln in enumerate(lines) if ln.startswith("!series_matrix_table_begin"))
    i1 = next(i for i, ln in enumerate(lines) if ln.startswith("!series_matrix_table_end"))
    tab = pd.read_csv(path, sep="\t", skiprows=i0 + 1, nrows=i1 - i0 - 2,
                      compression="gzip", dtype={"ID_REF": str}).rename(columns={"ID_REF": "probe"})
    return tab, titles, gsm


def map_probes(tab):
    ann = pd.read_csv(RAW / "GPL1261.annot.gz", sep="\t", skiprows=27, compression="gzip",
                      usecols=["ID", "Gene symbol"], dtype=str).dropna(subset=["Gene symbol"])
    ann["symbol"] = ann["Gene symbol"].str.split("///").str[0].str.strip()
    ann = ann[ann["symbol"] != ""]
    m = tab.merge(ann[["ID", "symbol"]], left_on="probe", right_on="ID", how="inner").drop(columns=["ID"])
    cols = [c for c in tab.columns if c != "probe"]
    m["_var"] = m[cols].astype(float).var(axis=1).values
    m = m.sort_values("_var", ascending=False).drop_duplicates("symbol", keep="first")
    return m.set_index("symbol")[cols]


def main():
    tab, titles, gsms = parse_matrix(RAW / "GSE6998_series_matrix.txt.gz")
    keep, hrs, stg = [], [], {}
    for j, g in enumerate(gsms):
        t = titles[j].lower()
        if "developmental" in t:
            continue
        m = re.search(r"t(\d+)", t)
        if not m:
            continue
        h = int(m.group(1))
        keep.append(g); hrs.append(h)
        stg[g] = "quiescent" if h == 0 else ("priming" if h <= 6 else "proliferation")
    df = map_probes(tab[["probe"] + keep])
    df.columns = hrs
    # median across replicates at each hour
    hours = sorted(set(hrs))
    X = pd.DataFrame({h: df[h].median(axis=1) for h in hours})
    R = X.rank(axis=0, pct=True)

    # stage programs on ranks: priming vs T0, proliferation vs T0
    programs = {}
    for s, target, control in [("priming", [1, 2, 6], [0]),
                                ("proliferation_late", [48, 72], [0])]:
        a, b = R[target].values, R[control].values
        t, p = stats.ttest_ind(a, b, axis=1, equal_var=False)
        p = np.nan_to_num(p, nan=1.0)
        d = a.mean(axis=1) - b.mean(axis=1)
        o = pd.DataFrame({"t": t, "p": p, "delta": d}, index=R.index)
        o["q"] = stats.false_discovery_control(o["p"].values, method="bh")
        # effect-size selection: rank delta >= 0.15 (n=2 replicates gives low p-value power)
        o["selected"] = o["delta"] >= 0.15
        programs[s] = o.sort_values("delta", ascending=False)
        programs[s][programs[s]["selected"]].head(100).to_csv(RES / f"stage2_v2_program_{s}.csv", encoding="utf-8")

    # pseudo-axis: PC1 of rank matrix across all hours (time-ordered pseudotime proxy)
    Xc = X.sub(X.mean(axis=1), axis=0)
    U, S, Vt = np.linalg.svd(Xc.values, full_matrices=False)
    pc1 = pd.Series(Vt[0] * S[0], index=hours)
    if pc1.iloc[0] > pc1.iloc[-1]:
        pc1 = -pc1
    pc1_norm = (pc1 - pc1.min()) / (pc1.max() - pc1.min())
    pc1_norm.to_csv(RES / "stage2_v2_pseudoaxis.csv", header=["pc1_norm"], encoding="utf-8")

    # marker validation on actual log2 expression, delta vs T0
    val = []
    for name, gl in MARKERS.items():
        present = [g for g in gl if g in X.index]
        row = {"set": name, "n_expected": len(gl), "n_present": len(present),
               "genes": ",".join(present)}
        for h in hours:
            # log2 ratio with shift=64 (vsn data can be negative; ensure positive denominator)
            a, b = X.loc[present, h].values, X.loc[present, 0].values
            row[f"d{h}h"] = round(float(np.log2((a + 64) / (b + 64)).mean()), 3)
        usable = [h for h in hours if not np.isnan(row[f"d{h}h"])]
        row["peak_hour"] = max(usable, key=lambda h: row[f"d{h}h"]) if usable else "NA"
        val.append(row)
    pd.DataFrame(val).to_csv(RES / "stage2_v2_marker_validation.csv", index=False, encoding="utf-8")

    # LOTO on pseudoaxis: leave one hour out, recompute PC1, compare ordering (Spearman)
    loto = []
    for h in hours:
        sub = [x for x in hours if x != h]
        Xs = Xc[sub]
        _, _, V = np.linalg.svd(Xs.values, full_matrices=False)
        p = pd.Series(V[0], index=sub)
        if p.iloc[0] > p.iloc[-1]:
            p = -p
        rho = stats.spearmanr(p.values, pc1.loc[sub].values).statistic
        loto.append({"left_out_hour": h, "spearman_with_full_axis": round(float(rho), 3)})
    pd.DataFrame(loto).to_csv(RES / "stage2_v2_LOTO.csv", index=False, encoding="utf-8")

    summary = {
        "run_date": RUN_DATE, "source": "GSE6998", "n_genes": len(X), "hours": hours,
        "stage_map": {"0h": "quiescent", "1-6h": "priming", "12-48h": "proliferation_early",
                      "48-72h": "proliferation_late", "termination": "NOT COVERED (needs GSE244211 14d/3m/6m)"},
        "n_sig": {k: int(v["selected"].sum()) for k, v in programs.items()},
        "pc1_norm_by_hour": {str(h): round(float(pc1_norm[h]), 3) for h in hours},
        "pc1_variance_explained": round(float(S[0] ** 2 / (S ** 2).sum()), 4),
        "deterministic": True,
    }
    (RES / "stage2_v2_axis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nMarker validation (log2 delta vs T0):")
    print(pd.DataFrame(val)[["set", "n_present"] + [f"d{h}h" for h in hours] + ["peak_hour"]].to_string(index=False))
    print("\nLOTO:")
    print(pd.DataFrame(loto).to_string(index=False))


if __name__ == "__main__":
    main()
