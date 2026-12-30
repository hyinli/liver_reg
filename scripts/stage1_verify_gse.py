#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1 targeted verification of candidate GEO series via esearch/esummary.
Verifies that each accession exists in GEO and records official metadata.
"""
import json, time, urllib.parse, urllib.request, pathlib, datetime, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "stage1_verified_gse.json"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

CANDIDATES = [
    # regeneration: PH time series / bulk / scRNA / spatial
    "GSE70593", "GSE6998", "GSE35128", "GSE110695",
    "GSE223559", "GSE223560", "GSE249803", "GSE244211", "GSE263879",
    "GSE156625", "GSE343949", "GSE343948", "GSE315499", "GSE328885",
    "GSE243302", "GSE181761", "GSE188421", "GSE77045",
    # other regeneration models
    "GSE305543", "GSE154827", "GSE154824",
    # HCC scRNA / spatial
    "GSE149614", "GSE125449", "GSE151530", "GSE189903", "GSE210679",
    "GSE326201", "GSE319709", "GSE249843", "GSE253962", "GSE281759",
    "GSE312804", "GSE329449", "GSE290501",
    # controls
    "GSE348509", "GSE280852", "GSE315212",
]


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "WorkBuddy-stage1-verify/1.0"})
    with urllib.request.urlopen(req, timeout=35) as r:
        return r.read().decode("utf-8")


def main():
    found, missing = [], []
    for acc in CANDIDATES:
        u = EUTILS + "esearch.fcgi?" + urllib.parse.urlencode(
            {"db": "gds", "term": f'{acc}[Accession]', "retmode": "json", "retmax": 3})
        try:
            ids = json.loads(get(u))["esearchresult"].get("idlist", [])
        except Exception as e:
            print(f"{acc} ERROR {e}", file=sys.stderr)
            missing.append((acc, f"error:{e}"))
            continue
        if not ids:
            missing.append((acc, "not found in GEO"))
            print(f"{acc} NOT FOUND")
            continue
        u2 = EUTILS + "esummary.fcgi?" + urllib.parse.urlencode(
            {"db": "gds", "id": ",".join(ids), "retmode": "json"})
        dd = json.loads(get(u2)).get("result", {})
        for uid in ids:
            r = dd.get(uid, {})
            if r.get("accession") != acc:
                continue
            found.append({
                "accession": acc, "uid": uid, "title": r.get("title", ""),
                "organism": r.get("taxon", ""), "n_samples": r.get("n_samples", ""),
                "platform": r.get("gpl", ""), "pubmed_ids": r.get("pubmed_ids", []),
                "entry_type": r.get("entry_type", ""), "last_update": r.get("last_update", ""),
                "geo_url": f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}",
            })
            print(f"{acc} OK  n={r.get('n_samples')}  {r.get('title','')[:70]}")
            break
        time.sleep(0.35)
    out = {"run_date": datetime.date.today().isoformat(), "verified": found, "missing": missing}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nverified={len(found)} missing={len(missing)} -> {OUT}")


if __name__ == "__main__":
    main()
