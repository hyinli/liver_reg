#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1: extract sample-level time points, platform and supplementary info for key GSEs."""
import json, time, urllib.parse, urllib.request, pathlib, re, datetime

ROOT = pathlib.Path(__file__).resolve().parents[1]
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
OUT = ROOT / "results" / "stage1_key_details.json"

KEY = {
    # regeneration reference axis candidates
    "GSE70593": "PHx bulk time course (mouse)",
    "GSE6998": "developmental + regenerating liver (mouse)",
    "GSE223559": "human liver regeneration spatial (Nature 2024)",
    "GSE223560": "mouse liver regeneration spatial (Nature 2024)",
    "GSE249803": "liver regeneration spatial zonation (mouse)",
    "GSE244211": "spatiotemporal gene modules in liver regeneration (mouse)",
    "GSE243302": "PHx liver + hepatocyte organoids RNA-seq (mouse)",
    "GSE263879": "PHx scRNA (mouse)",
    "GSE156625": "onco-fetal HCC (multi-species, scRNA)",
    # other regeneration models (controls)
    "GSE305543": "APAP injury (mouse)",
    "GSE328885": "PHx SIRT1 KO (mouse)",
    "GSE181761": "aging PHx (mouse)",
    # HCC tumour side
    "GSE149614": "HCC single-cell atlas (human)",
    "GSE125449": "HCC biodiversity (human)",
    "GSE151530": "HCC clonality (human)",
    "GSE189903": "HCC multiregional (human)",
    "GSE253962": "HCC spatial transcriptomics (human)",
    "GSE281759": "HCC multi-region spatial (human)",
    "GSE312804": "cirrhosis hepatocyte scRNA (human)",
    # controls
    "GSE348509": "l cirrhosis regulatory genomics (human)",
    "GSE280852": "immunobiliary atlas (human)",
}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "WorkBuddy-stage1-detail/1.0"})
    with urllib.request.urlopen(req, timeout=35) as r:
        return r.read().decode("utf-8")


def main():
    out = {"run_date": datetime.date.today().isoformat(), "datasets": []}
    for acc, role in KEY.items():
        ids = json.loads(get(EUTILS + "esearch.fcgi?" + urllib.parse.urlencode(
            {"db": "gds", "term": f"{acc}[Accession]", "retmode": "json", "retmax": 1})))["esearchresult"].get("idlist", [])
        if not ids:
            print(f"{acc} NOT FOUND")
            continue
        r = json.loads(get(EUTILS + "esummary.fcgi?" + urllib.parse.urlencode(
            {"db": "gds", "id": ids[0], "retmode": "json"})))["result"][ids[0]]
        sample_titles = [s.get("title", "") for s in r.get("samples", [])]
        # collapse sample titles into time-point-like tokens
        toks = []
        for t in sample_titles:
            m = re.findall(r"\b\d+\s*(?:h|hrs?|hours?|d|days?|w|weeks?|m|months?)\b", t, re.I)
            if m:
                toks += [x.lower().replace(" ", "") for x in m]
        out["datasets"].append({
            "accession": acc, "role": role, "title": r.get("title", ""),
            "taxon": r.get("taxon", ""), "platform_gpl": r.get("gpl", ""),
            "platform_title": r.get("platformtitle", ""),
            "n_samples": r.get("n_samples", ""), "sample_titles": sample_titles[:40],
            "timepoint_tokens": sorted(set(toks)), "pubmed_ids": r.get("pubmedids", []),
            "supplementary_files": r.get("suppfile", ""), "ftplink": r.get("ftplink", ""),
            "summary": r.get("summary", "")[:500],
            "geo_url": f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}",
        })
        print(f"{acc:12s} n={r.get('n_samples'):>4}  gpl={r.get('gpl')}  tp={sorted(set(toks))[:12]}")
        time.sleep(0.35)
    (ROOT / "results" / "stage1_key_details.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(out['datasets'])} datasets")


if __name__ == "__main__":
    main()
