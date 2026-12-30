#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 0 supplementary queries (S13-S18), PubMed only, merged into stage0_raw_search.json.
Europe PMC was omitted here because it intermittently timed out; the first-pass
script already covered bioRxiv/medRxiv for S1-S12.
"""
import json, time, urllib.parse, urllib.request, pathlib, datetime, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
P = ROOT / "results" / "stage0_raw_search.json"
d = json.loads(P.read_text(encoding="utf-8"))

EXTRA = [
    ("S13", '(liver regeneration[Title/Abstract] OR partial hepatectomy[Title/Abstract]) AND (hepatocellular carcinoma[Title/Abstract] OR HCC[Title/Abstract]) AND (trajectory[Title/Abstract] OR pseudotime[Title/Abstract])'),
    ("S14", '"onco-fetal" AND hepatocellular carcinoma AND (hepatocyte OR single-cell)'),
    ("S15", '"wound healing" AND gene signature AND hepatocellular carcinoma'),
    ("S16", 'regenerating liver AND tumor AND single-cell AND (mapping OR projection OR reference OR atlas)'),
    ("S17", 'hepatocyte cell state AND liver cancer AND regeneration AND (shared OR continuum OR comparison)'),
    ("S18", 'multimodal decoding of human liver regeneration'),
]
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "WorkBuddy-lit-search/1.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        return r.read().decode("utf-8")


def pubmed(q, retmax=60):
    ids = json.loads(get(EUTILS + "esearch.fcgi?" + urllib.parse.urlencode(
        {"db": "pubmed", "term": q, "retmode": "json", "retmax": retmax, "sort": "relevance"})))["esearchresult"].get("idlist", [])
    if not ids:
        return []
    dd = json.loads(get(EUTILS + "esummary.fcgi?" + urllib.parse.urlencode(
        {"db": "pubmed", "id": ",".join(ids), "retmode": "json"})))["result"]
    out = []
    for pmid in ids:
        r = dd.get(pmid, {})
        doi = next((a["value"] for a in r.get("articleids", []) if a.get("idtype") == "doi"), "")
        out.append({"source": "PubMed", "pmid": pmid, "doi": doi,
                    "title": r.get("title", ""), "journal": r.get("fulljournalname", r.get("source", "")),
                    "year": r.get("pubdate", "")[:4],
                    "authors": ", ".join(a["name"] for a in r.get("authors", [])[:3])})
    return out


def main():
    existing = {(r.get("pmid") or r.get("doi") or r["title"]).lower() for r in d["records"]}
    added = 0
    for sid, q in EXTRA:
        try:
            rs = pubmed(q)
        except Exception as e:
            print(f"[{sid}] ERROR {e}", file=sys.stderr)
            continue
        print(f"[{sid}] PubMed={len(rs)}  {q[:70]}")
        for r in rs:
            r["query_id"] = sid
            r["query"] = q
            key = (r.get("pmid") or r.get("doi") or r["title"]).lower()
            if key not in existing:
                existing.add(key)
                d["records"].append(r)
                added += 1
        d["queries"].append({"id": sid, "query": q})
        time.sleep(0.4)
    d["n_raw"] += added
    d["n_unique"] = len(d["records"])
    d["note"] += " S13-S18 added via supplementary PubMed-only pass on " + datetime.date.today().isoformat() + "."
    P.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"added={added} total={len(d['records'])}")


if __name__ == "__main__":
    main()
