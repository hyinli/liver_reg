#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage15 P0: cell-cycle matched control + expression-matched permutation null.

Extends stage11 (GSE326201 precise hepatocytes) and stage14 (GSE125449
independent cohort) beyond single linear OLS residualisation:
  1) 1:k nearest-neighbour matching on the complete MSigDB G2M+E2F score
     (caliper 0.2 SD) with sign-flip permutation inference;
  2) random gene sets matched to the regeneration late programme on mean
     expression decile and correlation-with-cell-cycle decile (1000 draws);
  3) patient-level random-effects models (MixedLM) as sensitivity.

Deterministic: seed 20261229.
"""
import csv
import datetime
import importlib.util
import json
import pathlib
import sys
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEED = 20261229
B_PERM = 10000
B_NULL = 1000
CALIPER = 0.2


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def match_pairs(d, t_idx, n_idx, ctrl, k=3, caliper=CALIPER):
    """Greedy 1:k nearest-neighbour matching without replacement on z(ctrl)."""
    idx = list(t_idx) + list(n_idx)
    z = (d.loc[idx, ctrl].astype(float) - d.loc[idx, ctrl].astype(float).mean()) / (
        d.loc[idx, ctrl].astype(float).std(ddof=0) + 1e-9)
    zt = z.loc[t_idx].to_numpy(float)
    zn = z.loc[n_idx].to_numpy(float)
    n_ids = np.asarray(n_idx)
    avail = np.ones(len(n_ids), dtype=bool)
    pairs = []
    for ti, tv in zip(t_idx, zt):
        dist = np.abs(zn - tv)
        cand = np.where(avail & (dist <= caliper))[0]
        if len(cand) == 0:
            continue
        for j in cand[np.argsort(dist[cand])][:k]:
            avail[j] = False
            pairs.append((ti, n_ids[j]))
    return pairs, float(np.std(d.loc[idx, ctrl].astype(float), ddof=0))


def matched_diff(d, pairs, col):
    by_t = {}
    for t, n in pairs:
        by_t.setdefault(t, []).append(n)
    diffs = np.array([float(d.loc[t, col]) - float(np.mean([d.loc[n, col] for n in ns]))
                      for t, ns in by_t.items()], dtype=float)
    return diffs


def signflip_p(diffs, seed=SEED, n=B_PERM):
    if len(diffs) < 5:
        return None
    rng = np.random.default_rng(seed)
    obs = float(diffs.mean())
    signs = rng.choice([-1.0, 1.0], size=(n, len(diffs)))
    perm = (signs * diffs).mean(axis=1)
    return {
        "mean_delta": obs,
        "cohen_dz": float(obs / diffs.std(ddof=1)) if diffs.std(ddof=1) > 0 else None,
        "p_signflip": float((1 + np.sum(np.abs(perm) >= abs(obs))) / (n + 1)),
        "n_pairs": len(diffs),
    }


def ols_resid_stat(d, t_idx, n_idx, target, ctrl):
    idx = list(t_idx) + list(n_idx)
    x = d.loc[idx, ctrl].to_numpy(float)
    y = d.loc[idx, target].to_numpy(float)
    xz = (x - x.mean()) / (x.std(ddof=0) + 1e-9)
    yz = (y - y.mean()) / (y.std(ddof=0) + 1e-9)
    fit = sm.OLS(yz, sm.add_constant(xz)).fit()
    res = fit.resid
    return float(res[:len(t_idx)].mean() - res[len(t_idx):].mean()), float(fit.rsquared)


def mixedlm(d, t_idx, n_idx, target, ctrl, group_col, formula_prefix="late"):
    idx = list(t_idx) + list(n_idx)
    sub = d.loc[idx, [target, ctrl, group_col]].copy()
    sub = sub.rename(columns={target: "y", ctrl: "x", group_col: "grp_id"})
    sub["treat"] = [1.0 if i in set(t_idx) else 0.0 for i in idx]
    sub["x"] = (sub["x"] - sub["x"].mean()) / (sub["x"].std(ddof=0) + 1e-9)
    try:
        m = smf.mixedlm("y ~ treat + x", sub, groups=sub["grp_id"]).fit(reml=True)
        s = m.summary().tables[1]
        coef = float(m.params["treat"])
        se = float(m.bse["treat"])
        p = float(m.pvalues["treat"])
        return {"coef": coef, "se": se, "p": p, "n_groups": int(sub["grp_id"].nunique()),
                "n": int(len(sub))}
    except Exception as e:
        return {"error": str(e), "n": int(len(sub))}


def matched_gene_null(X, gene_names, late_genes, ctrl_scores, n_perm=B_NULL, seed=SEED):
    """Sample random gene sets matched on expression decile and corr-with-cycle decile."""
    genes = np.asarray(gene_names)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    cs = np.asarray(ctrl_scores, dtype=float)
    corr = np.zeros(X.shape[1], dtype=float)
    ok = sd > 1e-9
    corr[ok] = [np.corrcoef(X[:, j], cs)[0, 1] for j in np.where(ok)[0]]
    keep = ok & (mu > np.quantile(mu, 0.05))
    mu_b = np.full(X.shape[1], -1, dtype=int)
    corr_b = np.full(X.shape[1], -1, dtype=int)
    mu_b[keep] = np.asarray(pd.qcut(mu[keep], 10, labels=False, duplicates="drop"))
    corr_b[keep] = np.asarray(pd.qcut(corr[keep], 10, labels=False, duplicates="drop"))
    gidx = {g: i for i, g in enumerate(genes)}
    target_idx = np.array([gidx[g] for g in late_genes if g in gidx], dtype=int)
    forbidden = set(target_idx.tolist())
    pool = {}
    for j in np.where(keep)[0]:
        if j in forbidden:
            continue
        key = (int(mu_b[j]), int(corr_b[j]))
        pool.setdefault(key, []).append(int(j))
    mu_pool = {}
    for j in np.where(keep)[0]:
        if j in forbidden:
            continue
        mu_pool.setdefault(int(mu_b[j]), []).append(int(j))
    all_pool = np.array([j for j in np.where(keep)[0] if j not in forbidden], dtype=int)
    rng = np.random.default_rng(seed)
    base = X.mean(axis=1)
    sets = []
    for _ in range(n_perm):
        chosen = []
        for j in target_idx:
            key = (int(mu_b[j]), int(corr_b[j]))
            cands = pool.get(key)
            if not cands:
                cands = mu_pool.get(int(mu_b[j]), [])
            if not cands:
                cands = all_pool
            chosen.append(int(rng.choice(cands)))
        sets.append((X[:, chosen].mean(axis=1) - base).astype(float))
    return np.vstack(sets), len(target_idx), len(pool)


def empirical_p(obs, null):
    return float((1 + np.sum(np.abs(null) >= abs(obs))) / (len(null) + 1))


def run_gse326201():
    s11 = load_module("stage11_mod", ROOT / "scripts" / "stage11_precise_hepatocyte_cc.py")
    obs = pd.read_csv(RES / "stage11_hepatocyte_cells.csv")
    adata = s11.load_hepatocytes()
    if adata.n_obs != len(obs):
        raise RuntimeError("stage11 obs/expression row mismatch")
    for col in ["sample", "grp", "cell_idx"]:
        if not np.array_equal(adata.obs[col].to_numpy(), obs[col].to_numpy()):
            raise RuntimeError(f"stage11 row order mismatch in {col}")
    X = np.asarray(adata.X, dtype=np.float32)
    genes = np.asarray(adata.var_names)
    m2h = s11.ortholog_map()
    late_mouse = pd.read_csv(RES / "stage2_v2_program_proliferation_late.csv", index_col=0).index
    late_human = sorted(set(g for g in (m2h.get(str(x)) for x in late_mouse) if g))
    gsets = json.loads((RES / "stage11_cellcycle_genesets.json").read_text(encoding="utf-8"))["genes"]
    full = set(gsets["HALLMARK_G2M_CHECKPOINT"]) | set(gsets["HALLMARK_E2F_TARGETS"])
    late_present = sorted(set(late_human) & set(genes))

    T = obs.index[obs["malignant"].astype(bool)].to_numpy()
    N = obs.index[(obs["grp"] == "N") & (obs["cnv_score"] <= 0.28413617610931396) &
                  (obs["leiden"].astype(str) != "3")].to_numpy()
    log(f"GSE326201: T={len(T)}, N={len(N)}, late_present={len(late_present)}")
    c = obs["full_cc_score"].to_numpy(float)
    null_scores, n_late, n_bins = matched_gene_null(X, genes, late_present, c)
    log(f"generated {null_scores.shape[0]} expression/cycle-matched null gene sets ({n_bins} bins)")

    out = {"late_present": n_late, "null_bins": n_bins, "T": len(T), "N": len(N), "match": {}}
    for k in (1, 3):
        pairs, sd = match_pairs(obs, T, N, "full_cc_score", k=k)
        d_raw = matched_diff(obs, pairs, "late_score")
        d_null = np.vstack([matched_diff(pd.DataFrame({"late_score": v}), pairs, "late_score")
                            for v in null_scores])
        stat = signflip_p(d_raw)
        stat["empirical_p_vs_matched_null"] = empirical_p(stat["mean_delta"], d_null.mean(axis=1))
        stat["null_mean"] = float(d_null.mean(axis=1).mean())
        stat["null_sd"] = float(d_null.mean(axis=1).std(ddof=1))
        stat["z_vs_null"] = float((stat["mean_delta"] - stat["null_mean"]) / (stat["null_sd"] + 1e-9))
        # balance before/after matching
        pre = float(obs.loc[T, "full_cc_score"].mean() - obs.loc[N, "full_cc_score"].mean()) / sd
        matched_t = [a for a, b in pairs]
        matched_n = [b for a, b in pairs]
        post = float(obs.loc[matched_t, "full_cc_score"].mean() - obs.loc[matched_n, "full_cc_score"].mean()) / sd
        stat.update({"k": k, "caliper_sd": CALIPER, "smd_fullcc_pre": pre, "smd_fullcc_post": post,
                     "n_matched_t": len(set(matched_t)), "n_matched_pairs": len(pairs)})
        out["match"][f"1to{k}"] = stat
        log(f"GSE326201 1to{k}: " + json.dumps(stat))

    obs_res, r2 = ols_resid_stat(obs, T, N, "late_score", "full_cc_score")
    res_null = np.array([ols_resid_stat(pd.DataFrame({"late_score": v, "full_cc_score": c}),
                                        T, N, "late_score", "full_cc_score")[0] for v in null_scores])
    out["ols_residual"] = {
        "delta": obs_res, "r2": r2, "empirical_p_vs_matched_null": empirical_p(obs_res, res_null),
        "null_mean": float(res_null.mean()), "null_sd": float(res_null.std(ddof=1)),
        "z_vs_null": float((obs_res - res_null.mean()) / (res_null.std(ddof=1) + 1e-9)),
    }
    out["mixedlm_all"] = mixedlm(obs, T, N, "late_score", "full_cc_score", "sample")
    pairs3, _ = match_pairs(obs, T, N, "full_cc_score", k=3)
    mt = list(dict.fromkeys([a for a, b in pairs3]))
    mn = list(dict.fromkeys([b for a, b in pairs3]))
    out["mixedlm_matched"] = mixedlm(obs, mt, mn, "late_score", "full_cc_score", "sample")
    log("GSE326201 OLS residual: " + json.dumps(out["ols_residual"]))
    log("GSE326201 MixedLM all: " + json.dumps(out["mixedlm_all"]))
    log("GSE326201 MixedLM matched: " + json.dumps(out["mixedlm_matched"]))
    return out


def run_gse125449():
    s14 = load_module("stage14_mod", ROOT / "scripts" / "stage14_gse125449_validation.py")
    obs = pd.read_csv(RES / "stage14_gse125449_cells.csv")
    cmap = s14.sample_cancer_map()
    s1, s2 = s14.read_symbols(1), s14.read_symbols(2)
    common = sorted(set(s1) & set(s2))
    sigs = s14.signatures(common)
    o1, X1 = s14.load_set(1, common, cmap)
    o2, X2 = s14.load_set(2, common, cmap)
    if not np.array_equal(pd.concat([o1, o2], ignore_index=True)["barcode"].to_numpy(),
                          obs["barcode"].to_numpy()):
        raise RuntimeError("stage14 row order mismatch")
    X = np.vstack([X1, X2])
    c = obs["full_cc_score"].to_numpy(float)
    null_scores, n_late, n_bins = matched_gene_null(X, common, sigs["late_human"], c)
    log(f"GSE125449: {null_scores.shape[0]} matched null sets, late_present={n_late}, bins={n_bins}")

    out = {"late_present": n_late, "null_bins": n_bins, "comparisons": {}}
    for label, g1, g2 in [("HCC_MAL_vs_ICC_MAL", "HCC_MAL", "ICC_MAL"),
                          ("HCC_MAL_vs_HCC_HPC", "HCC_MAL", "HCC_HPC")]:
        T = obs.index[obs["group"] == g1].to_numpy()
        N = obs.index[obs["group"] == g2].to_numpy()
        rec = {"n_T": len(T), "n_N": len(N)}
        for k in (1, 3):
            pairs, sd = match_pairs(obs, T, N, "full_cc_score", k=k)
            d_raw = matched_diff(obs, pairs, "late_human_score")
            d_null = np.vstack([matched_diff(pd.DataFrame({"y": v}), pairs, "y") for v in null_scores])
            stat = signflip_p(d_raw)
            stat["empirical_p_vs_matched_null"] = empirical_p(stat["mean_delta"], d_null.mean(axis=1))
            stat["null_sd"] = float(d_null.mean(axis=1).std(ddof=1))
            stat["z_vs_null"] = float((stat["mean_delta"] - d_null.mean(axis=1).mean()) / (stat["null_sd"] + 1e-9))
            pre = float(obs.loc[T, "full_cc_score"].mean() - obs.loc[N, "full_cc_score"].mean()) / sd
            mt = [a for a, b in pairs]
            mn = [b for a, b in pairs]
            post = float(obs.loc[mt, "full_cc_score"].mean() - obs.loc[mn, "full_cc_score"].mean()) / sd
            stat.update({"k": k, "smd_fullcc_pre": pre, "smd_fullcc_post": post,
                         "n_matched_t": len(set(mt)), "n_matched_pairs": len(pairs)})
            rec[f"match_1to{k}"] = stat
            log(f"GSE125449 {label} 1to{k}: " + json.dumps(stat))
        obs_res, r2 = ols_resid_stat(obs, T, N, "late_human_score", "full_cc_score")
        res_null = np.array([ols_resid_stat(pd.DataFrame({"late_human_score": v, "full_cc_score": c}),
                                            T, N, "late_human_score", "full_cc_score")[0] for v in null_scores])
        rec["ols_residual"] = {
            "delta": obs_res, "r2": r2, "empirical_p_vs_matched_null": empirical_p(obs_res, res_null),
            "null_sd": float(res_null.std(ddof=1)),
            "z_vs_null": float((obs_res - res_null.mean()) / (res_null.std(ddof=1) + 1e-9)),
        }
        rec["mixedlm"] = mixedlm(obs, T, N, "late_human_score", "full_cc_score", "patient_id")
        out["comparisons"][label] = rec
        log(f"GSE125449 {label} OLS: " + json.dumps(rec["ols_residual"]))
        log(f"GSE125449 {label} MixedLM: " + json.dumps(rec["mixedlm"]))
    return out


def main():
    log(f"python={sys.version.split()[0]} seed={SEED} caliper={CALIPER} B_perm={B_PERM} B_null={B_NULL}")
    res = {
        "run_date": datetime.date.today().isoformat(),
        "method": "1:k nearest-neighbour matching on complete MSigDB G2M+E2F + expression/cycle-matched random gene sets + MixedLM",
        "seed": SEED,
        "GSE326201": run_gse326201(),
        "GSE125449": run_gse125449(),
    }
    (RES / "stage15_matched_controls.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log("wrote stage15_matched_controls.json")


if __name__ == "__main__":
    main()
