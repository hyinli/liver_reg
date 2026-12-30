#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 0 reproducible literature search: liver regeneration vs HCC state trajectory.
Sources: PubMed (NCBI E-utilities), Europe PMC (includes bioRxiv/medRxiv preprints).
Google Scholar has no public API -> handled separately via web search, logged manually.
Run: python stage0_search.py
Date stamp is written from system clock at run time.
"""
import json, time, urllib.parse, urllib.request, datetime, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
RUN_DATE = datetime.date.today().isoformat()

# (id, query) -- queries 1-6 are the user-specified minimum set; 7-12 are added synonyms.
QUERIES = [
    ("S1",  "liver regeneration AND hepatocellular carcinoma AND (trajectory OR pseudotime OR single-cell)"),
    ("S2",  "partial hepatectomy AND HCC AND (gene signature OR transcriptional program)"),
    ("S3a", "hepatocyte reprogramming AND liver cancer AND regeneration"),
    ("S3b", "liver cancer AND attractor AND state transition"),
    ("S4",  "HCC AND (fetal-like OR progenitor-like) AND regeneration"),
    ("S5",  '"wound that does not heal" AND liver cancer'),
    ("S6",  "termination of liver regeneration AND hepatocellular carcinoma"),
    ("S7",  "partial hepatectomy AND single-cell RNA sequencing AND mouse liver"),
    ("S8",  "hepatocellular carcinoma AND single-cell AND pseudotime AND trajectory"),
    ("S9",  "regeneration-associated gene signature AND HCC AND prognosis"),
    ("S10", "hepatostat AND liver regeneration AND cancer"),
    ("S11", "fetal liver gene program AND hepatocellular carcinoma"),
    ("S12", "liver regeneration AND wound healing response AND hepatocarcinogenesis"),
    # Added after first pass: tighter cross-queries targeting H1 specifically.
    ("S13", '(liver regeneration[Title/Abstract] OR partial hepatectomy[Title/Abstract]) AND (hepatocellular carcinoma[Title/Abstract] OR HCC[Title/Abstract]) AND (trajectory[Title/Abstract] OR pseudotime[Title/Abstract])'),
    ("S14", '"onco-fetal" AND hepatocellular carcinoma AND (hepatocyte OR single-cell)'),
    ("S15", '"wound healing" AND gene signature AND hepatocellular carcinoma'),
    ("S16", 'regenerating liver AND tumor AND single-cell AND (mapping OR projection OR reference OR atlas)'),
    ("S17", 'hepatocyte cell state AND liver cancer AND regeneration AND (shared OR continuum OR comparison)'),
    ("S18", 'multimodal decoding of human liver regeneration'),
]

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"


def get(url):
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "WorkBuddy-lit-search/1.0"})
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read().decode("utf-8")
        except Exception as e:
            if attempt == 2:
                print(f"  ERROR {e}", file=sys.stderr)
                return None
            time.sleep(2)


def pubmed(q, retmax=60):
    u = EUTILS + "esearch.fcgi?" + urllib.parse.urlencode(
        {"db": "pubmed", "term": q, "retmode": "json", "retmax": retmax, "sort": "relevance"})
    raw = get(u)
    if not raw:
        return []
    ids = json.loads(raw)["esearchresult"].get("idlist", [])
    if not ids:
        return []
    u2 = EUTILS + "esummary.fcgi?" + urllib.parse.urlencode(
        {"db": "pubmed", "id": ",".join(ids), "retmode": "json"})
    raw2 = get(u2)
    if not raw2:
        return []
    d = json.loads(raw2)["result"]
    out = []
    for pmid in ids:
        r = d.get(pmid, {})
        doi = ""
        for aid in r.get("articleids", []):
            if aid.get("idtype") == "doi":
                doi = aid.get("value", "")
        out.append({
            "source": "PubMed", "pmid": pmid, "doi": doi,
            "title": r.get("title", ""), "journal": r.get("fulljournalname", r.get("source", "")),
            "year": r.get("pubdate", "")[:4],
            "authors": ", ".join(a["name"] for a in r.get("authors", [])[:3]),
        })
    return out


def europepmc(q, retmax=40):
    # Restrict to bioRxiv/medRxiv preprints only, to complement PubMed.
    query = f'({q}) AND (SRC:PPR)'
    u = EPMC + "?" + urllib.parse.urlencode({"query": query, "format": "json",
                                              "pageSize": retmax, "resultType": "core"})
    raw = get(u)
    if not raw:
        return []
    res = json.loads(raw).get("resultList", {}).get("result", [])
    out = []
    for r in res:
        out.append({
            "source": "EuropePMC preprint", "pmid": r.get("pmid", ""), "doi": r.get("doi", ""),
            "title": r.get("title", ""), "journal": r.get("journalTitle", r.get("bookOrReportDetails", {}).get("publisher", "preprint")),
            "year": str(r.get("pubYear", "")),
            "authors": r.get("authorString", "")[:120],
            "preprintServer": r.get("source", ""),
        })
    return out


def main():
    allrec = []
    for sid, q in QUERIES:
        print(f"[{sid}] {q}")
        pm = pubmed(q)
        ep = europepmc(q)
        print(f"     PubMed={len(pm)}  preprints={len(ep)}")
        for r in pm + ep:
            r["query_id"] = sid
            r["query"] = q
        allrec += pm + ep
        time.sleep(0.4)  # NCBI rate limit courtesy

    # dedupe by DOI then PMID then title
    seen, uniq = set(), []
    for r in allrec:
        key = (r.get("doi") or r.get("pmid") or r.get("title", "")).lower().strip()
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)

    payload = {
        "run_date": RUN_DATE,
        "sources": ["PubMed E-utilities", "Europe PMC (preprints: bioRxiv/medRxiv)"],
        "note": "Google Scholar has no public API; supplemented by interactive web search, recorded in the search log",
        "queries": [{"id": i, "query": q} for i, q in QUERIES],
        "n_raw": len(allrec), "n_unique": len(uniq), "records": uniq,
    }
    p = RES / "stage0_raw_search.json"
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote {p}  raw={len(allrec)} unique={len(uniq)}")


if __name__ == "__main__":
    main()
