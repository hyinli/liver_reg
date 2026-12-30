#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1: public dataset inventory via NCBI GEO DataSets (gds) E-utilities.
All accessions below come from live GEO esummary records on the run date.
Run: python scripts/stage1_geo_search.py
"""
import json, time, urllib.parse, urllib.request, pathlib, datetime, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "stage1_geo_raw.json"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
RUN_DATE = datetime.date.today().isoformat()

QUERIES = [
    # regeneration side
    ("R1", "partial hepatectomy AND liver regeneration AND mouse AND expression profiling by array"),
    ("R2", "partial hepatectomy AND liver regeneration AND rat AND expression profiling by array"),
    ("R3", "partial hepatectomy AND single cell RNA sequencing"),
    ("R4", "liver regeneration AND spatial transcriptomics"),
    ("R5", "partial hepatectomy AND RNA sequencing AND mouse"),
    ("R6", "CCl4 AND liver injury AND single cell RNA sequencing"),
    ("R7", "bile duct ligation AND liver AND single cell RNA sequencing"),
    ("R8", "DDC AND liver injury AND single cell"),
    ("R9", "acetaminophen AND liver injury AND single cell RNA sequencing"),
    # tumour side
    ("T1", "hepatocellular carcinoma AND single cell RNA sequencing AND Homo sapiens"),
    ("T2", "hepatocellular carcinoma AND spatial transcriptomics"),
    ("T3", "liver cancer AND single cell RNA sequencing"),
    ("T4", "hepatocellular carcinoma AND expression profiling by array AND Homo sapiens"),
    # controls
    ("C1", "fetal liver AND single cell RNA sequencing AND human"),
    ("C2", "liver cirrhosis AND single cell RNA sequencing AND human"),
    ("C3", "normal liver AND single cell RNA sequencing AND human"),
    ("C4", "cholangiocarcinoma AND single cell RNA sequencing"),
]


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "WorkBuddy-stage1/1.0"})
    with urllib.request.urlopen(req, timeout=35) as r:
        return r.read().decode("utf-8")


def search(q, retmax=40):
    u = EUTILS + "esearch.fcgi?" + urllib.parse.urlencode(
        {"db": "gds", "term": q, "retmode": "json", "retmax": retmax, "sort": "relevance"})
    return json.loads(get(u))["esearchresult"].get("idlist", [])


def summary(uids):
    if not uids:
        return {}
    u = EUTILS + "esummary.fcgi?" + urllib.parse.urlencode(
        {"db": "gds", "id": ",".join(uids), "retmode": "json"})
    return json.loads(get(u)).get("result", {})


def main():
    out = {"run_date": RUN_DATE, "source": "NCBI GEO DataSets (gds) esearch/esummary",
           "queries": [], "records": []}
    for qid, q in QUERIES:
        try:
            ids = search(q)
            dd = summary(ids)
        except Exception as e:
            print(f"[{qid}] ERROR {e}", file=sys.stderr)
            continue
        recs = []
        for uid in ids:
            r = dd.get(uid, {})
            accession = r.get("accession", "")
            if not accession.startswith("GSE"):
                continue  # only series, skip platforms/samples
            recs.append({
                "query_id": qid, "query": q, "uid": uid, "accession": accession,
                "title": r.get("title", ""), "organism": r.get("taxon", ""),
                "n_samples": r.get("n_samples", ""), "platform": r.get("gpl", ""),
                "pubmed_ids": r.get("pubmed_ids", []), "entry_type": r.get("entry_type", ""),
                "last_update": r.get("last_update", ""),
            })
        print(f"[{qid}] {len(ids)} uids -> {len(recs)} GSE  {q[:65]}")
        out["queries"].append({"id": qid, "query": q, "n_gse": len(recs)})
        out["records"] += recs
        time.sleep(0.4)
    # dedupe by accession, union query ids
    seen = {}
    for r in out["records"]:
        if r["accession"] in seen:
            seen[r["accession"]]["query_id"] += "," + r["query_id"]
        else:
            seen[r["accession"]] = r
    out["records"] = list(seen.values())
    out["n_unique_gse"] = len(seen)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {OUT}  unique GSE={len(seen)}")


if __name__ == "__main__":
    main()
