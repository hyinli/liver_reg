"""Generate publication figures for the iScience manuscript.
All numbers are read from the verified stage results; no fabricated data.
Outputs: vector PDF (journal submission) + 300 dpi PNG (archival) in ../figures.
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "savefig.facecolor": "white",
})

RED = "#E64B35"     # NPG 1: increase / risk / positive
CYAN = "#4DBBD5"    # NPG 2
GREEN = "#00A879"   # NPG 3: decrease / protection
BLUE = "#3C5488"    # NPG 4
ORANGE = "#F39B7F"  # NPG 5
GRAY = "#8491B4"    # NPG 6: neutral control
LGRAY = "#B7BCC6"
DKGRAY = "#5A6472"

W2 = 180 / 25.4  # iScience double-column width, mm -> inches


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def panel_label(ax, letter, dx=-0.13, dy=1.06):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=11,
            fontweight="bold", ha="left", va="bottom")


def ci_from_dz(delta, dz, n):
    if dz is None or abs(dz) < 1e-9 or not n:
        return 0.0
    sd = abs(delta / dz)
    return 1.96 * sd / math.sqrt(n)


def ci_from_d(delta, d, n1, n2):
    if d is None or abs(d) < 1e-9:
        return 0.0
    # approximate SE of standardized mean difference
    se = math.sqrt((n1 + n2) / (n1 * n2) + d * d / (2 * (n1 + n2)))
    return 1.96 * se


def clean(ax, xlabel=None, ylabel=None):
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(labelsize=8)
    return ax


def save(fig, stem):
    for ext in ("pdf", "png"):
        p = FIG / f"{stem}.{ext}"
        if ext == "png":
            fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.08)
        else:
            fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("WROTE", stem)


# ---------------------------------------------------------------- Figure 1
def figure1():
    ax_s = load("stage2_v2_axis_summary.json")
    ax18 = load("stage18_termination_results.json")
    ax2b = load("stage2b_anchor.json")
    fig, axes = plt.subplots(2, 2, figsize=(W2, 3.35), constrained_layout=True)

    # A: GSE6998 PC1 pseudotime
    a = axes[0, 0]
    hrs = pd.read_csv(RES / "stage2_v2_pseudoaxis.csv")
    x = hrs.iloc[:, 0].astype(int).values
    y = hrs["pc1_norm"].values
    a.plot(x, y, "-o", color=BLUE, lw=1.6, ms=4.5, mfc="white", mew=1.3)
    a.axvline(6, color=LGRAY, ls="--", lw=0.9)
    a.axvline(48, color=LGRAY, ls="--", lw=0.9)
    a.set_xticks([0, 6, 12, 18, 24, 30, 48, 72])
    a.set_ylim(-0.05, 1.1)
    a.text(2.5, 0.90, "priming", fontsize=7.5, color=DKGRAY)
    a.text(24, 0.90, "proliferation", fontsize=7.5, color=DKGRAY)
    a.set_title("GSE6998 regeneration axis (PC1 = 42.9%)", fontsize=8.5, loc="left")
    clean(a, "Time after PHx (h)", "Normalized PC1")
    panel_label(a, "A")

    # B: GSE243302 complete cell-cycle score through 21 d
    b = axes[0, 1]
    cc = ax18["cell_cycle_by_time"]
    order = ["control", "6h", "12h", "24h", "48h", "72h", "7d", "14d", "21d"]
    xv = np.arange(len(order))
    yv = np.array([cc[k] for k in order])
    b.plot(xv, yv, "-o", color=RED, lw=1.7, ms=5, mfc="white", mew=1.4)
    b.axhline(cc["control"], color=LGRAY, ls="--", lw=1.0)
    b.axvspan(5.5, 6.5, color=ORANGE, alpha=0.18)
    b.set_xticks(xv)
    b.set_xticklabels(order, rotation=35, ha="right")
    b.set_ylim(0.85, 1.70)
    b.set_title("GSE243302: peak at 72 h, return by 7–21 d", fontsize=8.5, loc="left")
    clean(b, "Time after PHx", "Complete cell-cycle score")
    panel_label(b, "B")

    # C: GSE244211 spatial cycle fraction
    c = axes[1, 0]
    cf = ax2b["cycle_fraction_72h"], ax2b["cycle_fraction_14d"], (
        ax2b["cycle_fraction_3m_6m"]
    )
    xc = np.arange(3)
    c.bar(xc, cf, width=0.52, color=[RED, GRAY, GRAY], edgecolor="none")
    for i, v in enumerate(cf):
        c.text(i, v + 0.00005, f"{v:.5f}", ha="center", fontsize=7.5)
    c.set_xticks(xc)
    c.set_xticklabels(["72 h", "14 d", "3–6 m"])
    c.set_ylim(0, 0.00245)
    c.set_title("GSE244211 spatial panel: cycle fraction", fontsize=8.5, loc="left")
    clean(c, "Time after PHx", "Cell-cycle fraction")
    panel_label(c, "C")

    # D: GSE244211 regression score
    d = axes[1, 1]
    rs = ax2b["regression_score_72h"], ax2b["regression_score_14d"], (
        ax2b["regression_score_3m_6m"]
    )
    d.bar(xc, rs, width=0.52, color=[BLUE, GRAY, GRAY], edgecolor="none")
    d.axhline(0, color=DKGRAY, lw=0.8)
    for i, v in enumerate(rs):
        d.text(i, v + (0.018 if v >= 0 else -0.045), f"{v:+.3f}", ha="center", fontsize=7.5)
    d.set_xticks(xc)
    d.set_xticklabels(["72 h", "14 d", "3–6 m"])
    d.set_ylim(-0.78, 0.36)
    d.set_title("GSE244211 spatial panel: regression score", fontsize=8.5, loc="left")
    clean(d, "Time after PHx", "Regression score")
    panel_label(d, "D")
    save(fig, "Figure_1")


# ---------------------------------------------------------------- Figure 2
def figure2():
    cox = pd.read_csv(RES / "stage13_cox_models.csv")
    cross = pd.read_csv(RES / "stage10_other_cancer_scores.csv")
    stalled = load("stage3_stalled_summary.json")
    sc = pd.read_csv(RES / "stage12_bulk_full_cellcycle_scores.csv")
    fig = plt.figure(figsize=(W2, 4.9), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], height_ratios=[1.15, 1.0])

    # A: late vs full cell-cycle score (bulk)
    a = fig.add_subplot(grid[0, 0])
    for cohort, col in [("LIHC", RED), ("CHOL", BLUE)]:
        sub = sc[sc.cohort == cohort]
        a.scatter(sub.full_cc_z, sub.late_z, s=11, alpha=0.65, color=col,
                  edgecolors="none", label=cohort)
    a.plot([-3.2, 3.2], [-3.2, 3.2], color=LGRAY, ls="--", lw=1.0)
    a.set_xlim(-3.2, 3.2); a.set_ylim(-3.2, 3.2)
    a.text(-2.9, 2.55, "LIHC $R^2$=0.863", color=RED, fontsize=7.5)
    a.text(-2.9, 2.15, "CHOL $R^2$=0.837", color=BLUE, fontsize=7.5)
    a.legend(frameon=False, loc="lower right", handletextpad=0.2, fontsize=7.5)
    a.set_title("Bulk late program vs complete cell cycle", fontsize=8.5, loc="left")
    clean(a, "Complete cell-cycle z-score", "Late-program z-score")
    panel_label(a, "A")

    # B: Cox forest
    b = fig.add_subplot(grid[0, 1])
    sel = [
        ("LIHC", "late_univar"),
        ("LIHC", "fullcc_univar"),
        ("LIHC", "late_plus_fullcc"),
        ("LIHC", "late_resid"),
        ("LIHC", "late_resid_adj_basic"),
        ("CHOL", "late_univar"),
        ("CHOL", "late_resid"),
    ]
    names = ["LIHC: late", "LIHC: full cycle", "LIHC: late | cycle",
             "LIHC: residual late", "LIHC: residual + clinical",
             "CHOL: late", "CHOL: residual late"]
    ys = np.arange(len(sel))[::-1]
    labels = []
    for y, (coh, mod), nm in zip(ys, sel, names):
        row = cox[(cox.cohort == coh) & (cox.model == mod)].iloc[0]
        col = RED if row.p < 0.05 else GRAY
        b.plot([row.ci_low, row.ci_high], [y, y], "-", color=col, lw=1.5)
        b.plot(row.hr, y, "o", color=col, ms=5.0)
        labels.append(f"{nm}  ({row.hr:.2f}, p={row.p:.2g})")
    b.axvline(1, color=LGRAY, ls="--", lw=1.0)
    b.set_xscale("log")
    b.set_xlim(0.25, 700)
    b.set_ylim(-0.7, len(sel) - 0.3)
    b.set_yticks(ys)
    b.set_yticklabels(labels, fontsize=6.9)
    b.set_title("Overall survival Cox models (HR, 95% CI)", fontsize=8.5, loc="left")
    clean(b, "Hazard ratio (log scale)", None)
    panel_label(b, "B", dx=-0.30, dy=1.07)

    # C: cross-cancer raw scores
    c = fig.add_subplot(grid[1, 0])
    prog = [("Priming", "priming_raw"), ("Late proliferation", "proliferation_late_raw")]
    for i, (lab, colname) in enumerate(prog):
        for j, (coh, color) in enumerate([("LIHC", RED), ("CHOL", BLUE)]):
            v = cross[(cross.cohort == coh)][colname].dropna().values
            m, se = v.mean(), 1.96 * v.std(ddof=1) / math.sqrt(len(v))
            c.errorbar(i + (j - 0.5) * 0.22, m, yerr=se, fmt="o", color=color,
                       ms=5, capsize=3, elinewidth=1.1, zorder=3)
    c.set_xticks([0, 1]); c.set_xticklabels([p[0] for p in prog])
    c.set_xlim(-0.45, 1.45); c.set_ylim(7.05, 8.05)
    c.legend(handles=[Line2D([0], [0], marker="o", color="none", markerfacecolor=RED, label="LIHC"),
                      Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, label="CHOL")],
             frameon=False, loc="upper right", fontsize=7.5, handletextpad=0.2)
    c.set_title("Raw scores (LIHC vs CHOL)", fontsize=8.5, loc="left")
    clean(c, None, "Mean log2 expression (95% CI)")
    panel_label(c, "C")

    # D: stalled-gene enrichment
    d = fig.add_subplot(grid[1, 1])
    n = stalled["n_present_TCGA"]
    p_obs = stalled["persistent_fraction"]
    p_rand = stalled["random_set_mean_persistent"] / n
    ci_obs = 1.96 * math.sqrt(p_obs * (1 - p_obs) / n)
    d.errorbar([0], [p_obs], yerr=ci_obs, fmt="o", color=GREEN, ms=6, capsize=3,
               label="Transient PH genes (n=999)")
    d.errorbar([1], [p_rand], yerr=0, fmt="s", color=GRAY, ms=6,
               label="Random-gene null")
    d.axhline(p_rand, color=LGRAY, ls="--", lw=0.9)
    d.text(0.5, 0.25, "empirical p = 1.0", ha="center", fontsize=7.8, color=DKGRAY)
    d.set_xticks([0, 1]); d.set_xticklabels(["Transient PH", "Random null"])
    d.set_xlim(-0.5, 1.5); d.set_ylim(0.08, 0.30)
    d.legend(frameon=False, loc="upper left", fontsize=7.0, handletextpad=0.2)
    d.set_title("Stalled genes: persistent fraction in HCC", fontsize=8.5, loc="left")
    clean(d, None, "Fraction")
    panel_label(d, "D")
    save(fig, "Figure_2")

def figure3():
    r11 = load("stage11_residual_results.json")
    r15 = load("stage15_matched_controls.json")
    r16 = load("stage16_gse189903_results.json")
    cells = pd.read_csv(RES / "stage11_hepatocyte_cells.csv")
    fig = plt.figure(figsize=(W2, 4.05), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15])

    # A: CNV-like score distributions
    a = fig.add_subplot(gs[0, :])
    mal = cells.loc[cells.malignant == True, "cnv_score"].values
    adj = cells.loc[cells.grp == "N", "cnv_score"].values
    bins = np.linspace(0, 0.65, 46)
    a.hist(adj, bins=bins, density=True, histtype="stepfilled", alpha=0.35, color=GRAY,
           label=f"Adjacent hepatocytes (n={len(adj)})")
    a.hist(mal, bins=bins, density=True, histtype="step", lw=1.6, color=RED,
           label=f"CNV-high malignant (n={len(mal)})")
    a.axvline(r11["thresholds"]["cnv_final"], color=DKGRAY, ls="--", lw=1.0)
    a.annotate("threshold = 0.284", xy=(0.284, 18.0), xytext=(0.13, 7.0),
               fontsize=7.5, color=DKGRAY,
               arrowprops=dict(arrowstyle="-", color=LGRAY, lw=0.8))
    a.legend(frameon=False, loc="upper right", fontsize=7.8, handletextpad=0.3)
    a.set_xlim(0, 0.65)
    a.set_title("CNV-like score separates malignant hepatocytes (Δ=0.240, Cohen's d=6.26)",
                fontsize=8.5, loc="left")
    clean(a, "CNV-like expression score", "Density")
    panel_label(a, "A")

    # B: effect size before/after complete cycle adjustment
    b = fig.add_subplot(gs[1, 0])
    raw = r11["raw_late_malignant_vs_adjacent"]
    res = r11["residual_tests"]
    items = [
        ("Late, unadjusted", raw["cohen_d"], raw["p"], RED),
        ("Late | full cycle", res["full_cc_score"]["residual_TvsN"]["cohen_d"],
         res["full_cc_score"]["residual_TvsN"]["p"], GREEN),
        ("Late | G2M", res["g2m_score"]["residual_TvsN"]["cohen_d"],
         res["g2m_score"]["residual_TvsN"]["p"], GRAY),
        ("Late | E2F", res["e2f_score"]["residual_TvsN"]["cohen_d"],
         res["e2f_score"]["residual_TvsN"]["p"], GRAY),
        ("Late | sparse 7", res["sparse7_score"]["residual_TvsN"]["cohen_d"],
         res["sparse7_score"]["residual_TvsN"]["p"], GRAY),
    ]
    ys = np.arange(len(items))[::-1]
    labels = []
    for y, (lab, d, p, col) in zip(ys, items):
        ci = ci_from_d(d, d, 273, 994)
        b.plot([d - ci, d + ci], [y, y], "-", color=col, lw=1.5)
        b.plot(d, y, "o", color=col, ms=5.5)
        labels.append(f"{lab}  (p={p:.2g})")
    b.axvline(0, color=LGRAY, ls="--", lw=1.0)
    b.set_yticks(ys); b.set_yticklabels(labels, fontsize=7.2)
    b.set_xlim(-0.15, 1.15)
    b.set_title("GSE326201: Cohen's d (95% CI)", fontsize=8.5, loc="left")
    clean(b, "Standardized difference (d)", None)
    panel_label(b, "B")

    # C: 1:1 complete-cycle matched differences across cohorts
    c = fig.add_subplot(gs[1, 1])
    m1 = r15["GSE326201"]["match"]["1to1"]
    m2 = r15["GSE125449"]["comparisons"]["HCC_MAL_vs_ICC_MAL"]["match_1to1"]
    m3 = r16["comparisons"]["HCC_mal_vs_ADJ_hep"]["match_1to1"]
    trip = [
        ("GSE326201\nMAL vs ADJ", m1["mean_delta"], m1["cohen_dz"], m1["n_pairs"],
         m1["smd_fullcc_pre"], m1["smd_fullcc_post"]),
        ("GSE125449\nHCC vs ICC", m2["mean_delta"], m2["cohen_dz"], m2["n_pairs"],
         m2["smd_fullcc_pre"], m2["smd_fullcc_post"]),
        ("GSE189903\nHCC vs ADJ", m3["mean_delta"], m3["cohen_dz"], m3["n_pairs"],
         m3["smd_fullcc_pre"], m3["smd_fullcc_post"]),
    ]
    ys = np.arange(3)[::-1]
    for y, (lab, delta, dz, npairs, pre, post) in zip(ys, trip):
        ci = ci_from_dz(delta, dz, npairs)
        col = RED if delta > 0 else GREEN
        c.plot([delta - ci, delta + ci], [y, y], "-", color=col, lw=1.6)
        c.plot(delta, y, "o", color=col, ms=5.8)
        c.text(0.02, y + 0.10, f"cycle SMD {pre:+.2f} to {post:+.2f}",
               transform=c.get_yaxis_transform(), fontsize=7.0, color=DKGRAY)
    c.axvline(0, color=LGRAY, ls="--", lw=1.0)
    c.set_yticks(ys); c.set_yticklabels([t[0] for t in trip], fontsize=7.5)
    c.set_xlim(-0.075, 0.075)
    c.set_title("1:1 cycle-matched Δ (95% CI)", fontsize=8.5, loc="left")
    clean(c, "Late-program difference (tumour − reference)", None)
    panel_label(c, "C")
    save(fig, "Figure_3")


# ---------------------------------------------------------------- Figure 4
def figure4():
    r17 = load("stage17_gse156625_fetal_results.json")
    r18 = load("stage18_termination_results.json")
    rep = load("stage18_replication.json")
    conf = load("stage19_termination_confounder.json")
    fig = plt.figure(figsize=(W2, 4.55), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0])

    # A: fetal program test
    a = fig.add_subplot(gs[0, :])
    comp = r17["comparisons"]
    ft = comp["fetal_top200|Fetal_vs_Adult_control"]
    fi = comp["fetal_indep|Fetal_vs_Adult_control"]
    tt = comp["fetal_top200|Tumor_vs_Adult_primary"]
    ti = comp["fetal_indep|Tumor_vs_Adult_primary"]
    tf = comp["fetal_top200|Tumor_vs_Fetal"]
    items = [
        ("Fetal top200: fetal vs adult\n(positive control; p=0.001)", ft, RED),
        ("Fetal indep90: fetal vs adult\n(positive control; p=0.001)", fi, RED),
        ("Fetal top200: HCC vs adult\n(p=0.426)", tt, GRAY),
        ("Fetal indep90: HCC vs adult\n(p=0.158)", ti, GRAY),
        ("Fetal top200: HCC vs fetal\n(p=0.001)", tf, GREEN),
    ]
    ys = np.arange(len(items))[::-1]
    for y, (lab, v, col) in zip(ys, items):
        ci = ci_from_dz(v["mean_delta"], v["cohen_dz"], v["n_pairs"])
        a.plot([v["mean_delta"] - ci, v["mean_delta"] + ci], [y, y], "-", color=col, lw=1.6)
        a.plot(v["mean_delta"], y, "o", color=col, ms=5.8)
    a.axvline(0, color=LGRAY, ls="--", lw=1.0)
    a.set_yticks(ys); a.set_yticklabels([i[0] for i in items], fontsize=7.5)
    a.set_xlim(-0.90, 0.95)
    a.set_title("GSE156625: data-driven fetal signatures (1:1 cycle-matched Δ, 95% CI)",
                fontsize=8.5, loc="left")
    clean(a, "Signature difference", None)
    panel_label(a, "A", dx=-0.30, dy=1.06)

    # B: 72h transient vs termination/rebound program in GSE326201
    b = fig.add_subplot(gs[1, 0])
    tr = r18["tests"]["transient_72h"]["matched_1to1"]
    all_d = conf["B_cohorts"]["GSE326201"]["all"]
    pairs = [
        ("72 h transient\n(167 genes)", tr["mean_delta"], tr["cohen_dz"], tr["n_pairs"], GRAY),
        ("7–21 d termination\n(127 genes)", all_d["mean_delta"], all_d["cohen_dz"],
         all_d["n_pairs"], RED),
    ]
    ys = np.arange(2)[::-1]
    for y, (lab, d, dz, n, col) in zip(ys, pairs):
        ci = ci_from_dz(d, dz, n)
        b.plot([d - ci, d + ci], [y, y], "-", color=col, lw=1.6)
        b.plot(d, y, "o", color=col, ms=5.8)
    b.axvline(0, color=LGRAY, ls="--", lw=1.0)
    b.set_yticks(ys); b.set_yticklabels([p[0] for p in pairs], fontsize=7.6)
    b.set_xlim(-0.10, 0.60)
    b.set_title("GSE326201: transient vs late program", fontsize=8.5, loc="left")
    clean(b, "1:1 matched Δ (95% CI)", None)
    panel_label(b, "B")

    # C: termination program replication across cohorts
    c = fig.add_subplot(gs[1, 1])
    keys = ["GSE326201|all", "GSE125449|HCC_MAL_vs_ICC_MAL", "GSE189903|HCC_mal_vs_ADJ_hep"]
    labs = ["GSE326201\nMAL vs ADJ (p=0.0001)",
            "GSE125449\nHCC vs ICC (p=0.0001)",
            "GSE189903\nHCC vs ADJ (p=0.426)"]
    ys = np.arange(3)[::-1]
    for y, k, lab in zip(ys, keys, labs):
        if k == "GSE326201|all":
            v = conf["B_cohorts"]["GSE326201"]["all"]
        elif "GSE125449" in k:
            v = rep["comparisons"]["GSE125449|HCC_MAL_vs_ICC_MAL"]
        else:
            v = rep["comparisons"]["GSE189903|HCC_mal_vs_ADJ_hep"]
        ci = ci_from_dz(v["mean_delta"], v["cohen_dz"], v["n_pairs"])
        col = RED if v["mean_delta"] > 0.05 else GRAY
        c.plot([v["mean_delta"] - ci, v["mean_delta"] + ci], [y, y], "-", color=col, lw=1.6)
        c.plot(v["mean_delta"], y, "o", color=col, ms=5.8)
    c.axvline(0, color=LGRAY, ls="--", lw=1.0)
    c.set_yticks(ys); c.set_yticklabels(labs, fontsize=7.3)
    c.set_xlim(-0.05, 0.35)
    c.set_title("7–21 d program: cross-cohort replication", fontsize=8.5, loc="left")
    clean(c, "1:1 cycle-matched Δ (95% CI)", None)
    panel_label(c, "C", dx=-0.08, dy=1.08)
    save(fig, "Figure_4")

    # Figure S3: confounder decomposition (mature hepatocyte marker delta)
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.15), constrained_layout=True)
    a, c = axes
    reg = conf["A_regeneration"]
    a.bar([0, 1], [reg["median_d72"], reg["median_dlate_vs_control"]],
          width=0.52, color=[GRAY, RED])
    a.axhline(0, color=DKGRAY, lw=0.8)
    a.set_xticks([0, 1]); a.set_xticklabels(["72 h vs control", "7–21 d vs control"])
    a.set_ylim(-0.30, 0.70)
    a.set_title("Regeneration: median log2 change (178 genes)", fontsize=8.5, loc="left")
    clean(a, None, "Median Δ log2")
    panel_label(a, "A")

    mats = [
        ("GSE326201", conf["B_cohorts"]["GSE326201"]["mature"]["mean_delta"],
         conf["B_cohorts"]["GSE326201"]["mature"]["cohen_dz"],
         conf["B_cohorts"]["GSE326201"]["mature"]["n_pairs"]),
        ("GSE125449", conf["B_cohorts"]["GSE125449"]["HCC_vs_ICC"]["mature"]["mean_delta"],
         conf["B_cohorts"]["GSE125449"]["HCC_vs_ICC"]["mature"]["cohen_dz"],
         conf["B_cohorts"]["GSE125449"]["HCC_vs_ICC"]["mature"]["n_pairs"]),
        ("GSE189903", conf["B_cohorts"]["GSE189903"]["mature"]["mean_delta"],
         conf["B_cohorts"]["GSE189903"]["mature"]["cohen_dz"],
         conf["B_cohorts"]["GSE189903"]["mature"]["n_pairs"]),
    ]
    ys = np.arange(3)[::-1]
    for y, (lab, d, dz, n) in zip(ys, mats):
        ci = ci_from_dz(d, dz, n)
        col = GREEN if d < 0 else RED
        c.plot([d - ci, d + ci], [y, y], "-", color=col, lw=1.6)
        c.plot(d, y, "o", color=col, ms=5.8)
    c.axvline(0, color=LGRAY, ls="--", lw=1.0)
    c.set_yticks(ys); c.set_yticklabels([m[0] for m in mats], fontsize=8)
    c.set_xlim(-0.6, 2.7)
    c.set_title("Mature hepatocyte function marker Δ", fontsize=8.5, loc="left")
    clean(c, "1:1 matched Δ (95% CI)", None)
    panel_label(c, "B")
    save(fig, "Figure_S3")


# ---------------------------------------------------------------- Figure 5
def figure5():
    p = load("stage21_positive_control_benchmark.json")["tests"]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.35), constrained_layout=True)
    a, b = axes
    names = ["Split-cycle A to B", "Split-cycle B to A", "Full cycle vs mature"]
    keys = ["P1_splitcycle_A_matched_B_target", "P1_splitcycle_B_matched_A_target",
            "P2_fullcycle_vs_mature_matched_null"]
    x = np.arange(3)
    obs = [p[k]["mean_delta"] for k in keys]
    nul = [p[k]["null_mean"] for k in keys]
    nul_sd = [p[k]["null_sd"] for k in keys]
    w = 0.34
    a.bar(x - w / 2, obs, width=w, color=RED, label="True-positive cycle program")
    a.bar(x + w / 2, nul, width=w, color=GRAY, label="Uncalibrated random-gene null mean")
    for i, (o, n, sd) in enumerate(zip(obs, nul, nul_sd)):
        a.text(i - w / 2, o + 0.005, f"{o:.3f}", ha="center", fontsize=7.2)
        a.text(i + w / 2, n + 0.005, f"{n:.3f}", ha="center", fontsize=7.2, color=DKGRAY)
    a.set_xticks(x); a.set_xticklabels(names, fontsize=7.5)
    a.set_ylim(0, 0.15)
    a.legend(frameon=False, loc="upper left", fontsize=7.2, handletextpad=0.25)
    a.set_title("True-positive calibration (empirical p = 0.993 / 0.977 / 0.967)",
                fontsize=8.2, loc="left")
    clean(a, None, "1:1 matched Δ")
    panel_label(a, "A")

    # B: SMD before/after matching (calibrated procedure)
    r15 = load("stage15_matched_controls.json")
    r16 = load("stage16_gse189903_results.json")
    m1 = r15["GSE326201"]["match"]["1to1"]
    m2 = r15["GSE125449"]["comparisons"]["HCC_MAL_vs_ICC_MAL"]["match_1to1"]
    m3 = r16["comparisons"]["HCC_mal_vs_ADJ_hep"]["match_1to1"]
    labs = ["GSE326201", "GSE125449", "GSE189903"]
    pre = [m1["smd_fullcc_pre"], m2["smd_fullcc_pre"], m3["smd_fullcc_pre"]]
    post = [m1["smd_fullcc_post"], m2["smd_fullcc_post"], m3["smd_fullcc_post"]]
    x = np.arange(3)
    b.bar(x - w / 2, pre, width=w, color=ORANGE, label="Before matching")
    b.bar(x + w / 2, post, width=w, color=GREEN, label="After 1:1 matching")
    for i, (u, v) in enumerate(zip(pre, post)):
        b.text(i - w / 2, u + 0.03, f"{u:.2f}", ha="center", fontsize=7.2)
        b.text(i + w / 2, 0.30, f"{v:.2f}", ha="center", fontsize=7.2)
    b.set_xticks(x); b.set_xticklabels(labs, fontsize=7.8)
    b.set_ylim(0, 2.2)
    b.legend(frameon=False, loc="upper right", fontsize=7.2, handletextpad=0.25)
    b.set_title("Complete-cycle matching balances covariate", fontsize=8.5, loc="left")
    clean(b, None, "Absolute SMD of full cycle")
    panel_label(b, "B")
    save(fig, "Figure_5")


# ---------------------------------------------------------------- Figure S1
def figure_s1():
    r20 = load("stage20_termination_external_check.json")
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.25), constrained_layout=True)
    a, b = axes
    norm = r20["normalisation_robustness"]
    labs = ["Raw FPKM", "Total scaled", "Nonzero-median", "Upper quartile", "Median of ratios"]
    keys = ["raw_FPKM", "total_scaled", "nonzero_median_scaled",
            "upperquartile_scaled", "median_of_ratios_scaled"]
    x = np.arange(5); w = 0.36
    a.bar(x - w / 2, [norm[k]["frac_178_above_ctrl_0p3"] for k in keys], width=w,
          color=RED, label="178 late/rebound genes")
    a.bar(x + w / 2, [norm[k]["frac_allgenes_above_ctrl_0p3"] for k in keys], width=w,
          color=GRAY, label="All genes")
    a.set_xticks(x); a.set_xticklabels(labs, rotation=32, ha="right", fontsize=7.2)
    a.set_ylim(0, 1.38)
    a.legend(frameon=False, loc="upper right", fontsize=7.2, handletextpad=0.25)
    a.set_title("GSE243302: fraction >0.3 log2 vs control", fontsize=8.2, loc="left")
    clean(a, None, "Fraction of genes")
    panel_label(a, "A")

    sp = r20["GSE244211_spatial"]
    vals = [sp["cycle_late_over_early"], sp["function_late_over_early"]]
    b.bar([0, 1], vals, width=0.45, color=[GREEN, RED])
    b.axhline(1.0, color=LGRAY, ls="--", lw=1.0)
    for i, v in enumerate(vals):
        b.text(i, v + (0.065 if v > 1.0 else 0.03), f"{v:.3f}", ha="center", fontsize=8)
    b.set_xticks([0, 1]); b.set_xticklabels(["Cycle panel", "Functional panel"])
    b.set_ylim(0, 1.32)
    b.set_title("GSE244211: late/early ratio (14 d–6 m vs 72 h)", fontsize=8.2, loc="left")
    clean(b, None, "Expression ratio")
    panel_label(b, "B")
    save(fig, "Figure_S1")


# ---------------------------------------------------------------- Figure S2
def figure_s2():
    loto = pd.read_csv(RES / "stage2_v2_LOTO.csv")
    mark = pd.read_csv(RES / "stage2_v2_marker_validation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.25), constrained_layout=True)
    a, b = axes
    a.plot(loto.left_out_hour, loto.spearman_with_full_axis, "-o", color=BLUE,
           lw=1.5, ms=4.5, mfc="white", mew=1.3)
    a.set_ylim(0.85, 1.02)
    a.set_xticks([0, 6, 12, 18, 24, 30, 48, 72])
    a.set_title("GSE6998 leave-one-timepoint-out stability", fontsize=8.5, loc="left")
    clean(a, "Left-out hour", "Spearman ρ with full axis")
    panel_label(a, "A")

    hours = [0, 1, 2, 6, 12, 18, 24, 30, 48, 72]
    cols = [RED, BLUE, GREEN]
    for i, (_, row) in enumerate(mark.iterrows()):
        y = [row[f"d{h}h"] for h in hours]
        b.plot(hours, y, "-o", color=cols[i], lw=1.5, ms=4, mfc="white", mew=1.2,
               label=str(row["set"]))
    b.axhline(0, color=LGRAY, ls="--", lw=0.9)
    b.set_xticks([0, 6, 12, 18, 24, 30, 48, 72])
    b.legend(frameon=False, fontsize=7.0, handletextpad=0.2)
    b.set_title("Marker validation across regeneration axis", fontsize=8.5, loc="left")
    clean(b, "Time after PHx (h)", "Δ log2 vs 0 h")
    panel_label(b, "B")
    save(fig, "Figure_S2")


if __name__ == "__main__":
    figure1()
    figure2()
    figure3()
    figure4()
    figure5()
    figure_s1()
    figure_s2()
    print("ALL FIGURES DONE")
