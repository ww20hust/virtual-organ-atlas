"""Literature survey pass (PubMed + NIH iCite) with retraction-aware critical appraisal.

OpenAlex anonymous search was rate-limited on this network, so this pass uses the NCBI
PubMed E-utilities and the NIH iCite citation service instead:

  1. esearch: PubMed query built from a topic phrase, date-restricted, excluding
     "Retracted Publication" and "Expression of Concern" publication types;
  2. efetch (XML): title, journal, year, DOI, abstract, publication types and the
     CommentsCorrections list (retraction notices attached to the record);
  3. iCite: citation count and field-normalised citation ratio (RCR) for every PMID.

Each record gets the same transparent *heuristic* credibility label used in the earlier
OpenAlex pass (not a truth oracle):

  reject          retraction / expression-of-concern notice attached, or PubMed type
  speculative     explicit non-mainstream framing ("mind uploading", ...)
  low-trust       < 3 citations more than 2 years after publication
  unverified      low citation velocity in a non-recognised venue — idea only
  credible        moderate citation velocity
  established     recognised venue / field-normalised citation ratio >= 2 / well cited

Usage: python research/query_pubmed.py queries.json outdir [sleep]
"""
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

HEADERS = {"User-Agent": "virtual-life-atlas-survey/1.0 (research client)"}
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

RETRACT_RE = re.compile(r"retract|withdrawn|expression of concern", re.I)
SUSPICIOUS_RE = re.compile(r"\b(mind uploading|consciousness replication|universal computational connectome|univalent rough operator|quantum consciousness|reality[- ]shifting)\b", re.I)

TOP_VENUES = (
    "nature", "science", "cell", "lancet", "nejm", "new england", "plos", "pnas", "elife",
    "circulation", "journal of clinical investigation", "jci", "gut", "immunity", "neuron",
    "jama", "bmj", "european heart", "hepatology", "gastroenterology", "thorax",
    "american journal of respiratory", "diabetes", "diabetologia", "journal of cell biology",
    "embo", "genome", "nucleic acids", "biophysical journal", "journal of physiology",
    "cardiovascular research", "annual review", "physiological reviews", "science advances",
    "science signaling", "science translational", "cell reports", "molecular cell",
    "developmental cell", "cell metabolism", "cell stem cell", "cell host", "cell systems",
    "nature communications", "cell research", "physical review",
    "ieee transactions", "journal of machine learning research", "nature reviews",
    "trends in", "current opinion", "seminars in", "american journal of physiology",
    "the journal of immunology", "journal of experimental medicine", "journal of hepatology",
    "alimentary pharmacology", "american journal of clinical nutrition", "cell death",
    "autophagy", "circulation research", "human reproduction", "molecular human reproduction",
    "development", "european journal of immunology", "cancer cell", "cancer discovery",
    "science immunology", "journal of clinical oncology", "advanced science", "acs nano",
    "biomaterials", "acta biomaterialia", "journal of the american college of cardiology",
    "heart rhythm", "europace", "diabetes care", "molecular metabolism", "npj", "elife",
    "theranostics", "jci insight", "jcI", "cell reports medicine", "med", "cell genomics",
    "nature metabolism", "cell metabolism", "molecular systems biology", "embo reports",
    "embo journal", "the embo journal", "biomaterials science", "acta",
)


def fetch(url, timeout=40, tries=4):
    last = None
    for a in range(tries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa
            last = e
            time.sleep(2 + 3 * a)
    raise last


def text_of(el):
    return "".join(el.itertext()).strip() if el is not None else ""


def quality(rec, this_year=2026):
    title = rec.get("title") or ""
    venue = (rec.get("journal") or "")
    vlow = venue.lower()
    if rec.get("retracted") or RETRACT_RE.search(title):
        return "reject", ["retraction flag"]
    if SUSPICIOUS_RE.search(title + " " + (rec.get("abstract") or "")):
        return "speculative", ["non-mainstream framing"]
    year = rec.get("year") or this_year
    age = max(0.5, this_year - year + 0.5)
    cites = rec.get("cites") if rec.get("cites") is not None else 0
    vel = cites / age
    rcr = rec.get("rcr")
    top = any(vlow.startswith(t) or (" " + t) in (" " + vlow) or t in vlow for t in TOP_VENUES)
    is_preprint = rec.get("preprint") or (not venue)
    if cites < 3 and age > 2:
        label, why = "low-trust", [f"{cites} citations after {age:.1f} y"]
    elif is_preprint:
        label, why = "preprint", ["preprint"]
    elif top or (rcr is not None and rcr >= 2.0 and cites >= 10):
        label, why = "established", ["recognised venue" if top else f"field-normalised citation ratio {rcr:.1f}"]
    elif vel >= 4:
        label, why = "established", ["well cited"]
    elif vel >= 1.0 or (rcr is not None and rcr >= 1.0):
        label, why = "credible", ["moderate citation velocity"]
    else:
        label, why = "unverified", ["low citation velocity", "non-top venue"]
    return label, why


def pubmed_term(q, from_year=2020):
    """PubMed has no free-text AND default: require the first three content words in
    title/abstract, any of the remaining words, plus the date window and a retraction exclusion."""
    words = [w for w in q.lower().replace(",", " ").replace("-", " ").split() if len(w) > 2]
    head = words[:3]
    tail = words[3:]
    parts = [f"{w}[tiab]" for w in head]
    if tail:
        parts.append("(" + " OR ".join(f"{w}[tiab]" for w in tail) + ")")
    # NOTE: PubMed's "NOT pt" operator needs a filter in front of it ("AND NOT ..." returns 0 hits
    # here), so we filter retracted / concern records out explicitly after fetching each record.
    return " AND ".join(parts) + f' AND ("{from_year}/01/01"[PDAT] : "2026/12/31"[PDAT])'


def search(q, n=8, from_year=2020):
    term = pubmed_term(q, from_year)
    u = f"{EUTILS}/esearch.fcgi?db=pubmed&retmax={n}&sort=relevance&retmode=json&term=" + urllib.parse.quote(term)
    d = json.loads(fetch(u))
    return d.get("esearchresult", {}).get("idlist", []), d.get("esearchresult", {}).get("count", "0")


def fetch_records(pmids):
    if not pmids:
        return []
    u = f"{EUTILS}/efetch.fcgi?db=pubmed&retmode=xml&id=" + ",".join(pmids)
    root = ET.fromstring(fetch(u))
    out = []
    for art in root.findall(".//PubmedArticle"):
        mc = art.find("MedlineCitation")
        pmid = text_of(mc.find("PMID"))
        a = mc.find("Article")
        j = a.find("Journal")
        title = text_of(a.find("ArticleTitle"))
        journal = text_of(j.find("Title")) if j is not None else ""
        iso = text_of(j.find("ISOAbbreviation")) if j is not None else ""
        year = None
        jd = j.find("JournalIssue/PubMedPubDate") if j is not None else None
        pd = j.find("JournalIssue/PubDate") if j is not None else None
        if pd is not None:
            y = pd.find("Year")
            if y is not None and y.text and y.text.isdigit():
                year = int(y.text)
            elif pd.find("MedlineDate") is not None:
                m = re.search(r"\d{4}", pd.find("MedlineDate").text or "")
                if m:
                    year = int(m.group(0))
        abstract = " ".join(text_of(x) for x in a.findall("Abstract/AbstractText"))[:1600]
        doi = ""
        for el in a.findall("ELocationID"):
            if el.attrib.get("EIdType") == "doi":
                doi = el.text or ""
        if not doi:
            for el in art.findall(".//ArticleId"):
                if el.attrib.get("IdType") == "doi":
                    doi = el.text or ""
        ptypes = [text_of(x) for x in a.findall("PublicationTypeList/PublicationType")]
        authors = []
        for au in a.findall("AuthorList/Author")[:4]:
            ln = text_of(au.find("LastName")); ini = text_of(au.find("Initials"))
            if ln:
                authors.append(f"{ln} {ini}".strip())
        # retraction / expression-of-concern notices attached to this record
        flag = False
        why = []
        for cc in art.findall(".//CommentsCorrections"):
            rt = (cc.attrib.get("RefType") or "")
            if rt in ("RetractionIn", "ExpressionOfConcernIn", "WithdrawalIn", "RetractionOf"):
                flag = True
                why.append(rt)
        if any(RETRACT_RE.search(p) for p in ptypes):
            flag = True
        is_pre = any("preprint" in p.lower() for p in ptypes) or ("arxiv" in journal.lower()) or ("biorxiv" in journal.lower()) or ("medrxiv" in journal.lower())
        out.append({"source": "pubmed", "id": pmid, "doi": doi, "title": title, "year": year, "journal": journal or iso,
                    "iso": iso, "type": "preprint" if is_pre else "article", "preprint": is_pre, "authors": authors,
                    "abstract": abstract, "ptypes": ptypes, "retracted": flag, "retract_notes": why, "cites": None, "rcr": None})
    return out


def icite(pmids):
    if not pmids:
        return {}
    u = "https://icite.od.nih.gov/api/pubs?pmids=" + ",".join(pmids)
    try:
        d = json.loads(fetch(u))
    except Exception:
        return {}
    return {str(x.get("pmid")): x for x in d.get("data", [])}


def run(queries, outdir, n=10, sleep=1.1):
    os.makedirs(outdir, exist_ok=True)
    summary = {}
    for name, q in queries.items():
        err = ""
        recs = []
        try:
            pmids, count = search(q, n=n)
            recs = fetch_records(pmids)
            ic = icite(pmids)
            for r in recs:
                x = ic.get(str(r["id"]))
                if x:
                    r["cites"] = x.get("citation_count")
                    r["rcr"] = x.get("relative_citation_ratio")
                    r["year"] = r["year"] or x.get("year")
                    r["journal"] = r["journal"] or x.get("journal")
            # rank: credible first, then citations
            for r in recs:
                r["quality"], r["quality_reasons"] = quality(r)
            order = {"reject": 0, "speculative": 1, "low-trust": 2, "unverified": 3, "credible": 4, "preprint": 5, "established": 6}
            recs.sort(key=lambda r: (-order.get(r["quality"], 0), -(r.get("cites") or 0)))
        except Exception as e:  # noqa
            err = repr(e)[:200]
        json.dump({"query": q, "error": err, "results": recs}, open(os.path.join(outdir, f"q_{name}.json"), "w"), ensure_ascii=False, indent=1)
        kept = [r for r in recs if r["quality"] in ("established", "credible")]
        summary[name] = {"query": q, "n": len(recs), "kept": len(kept), "error": err}
        print(f"== {name}: {q} -> {len(recs)} hits, {len(kept)} credible+ {err}", flush=True)
        for r in recs[:3]:
            print(f"   [{r['quality']:<12}] {r.get('year')} | {str(r.get('title'))[:80]} | {str(r.get('journal'))[:28]} | c={r.get('cites')} rcr={r.get('rcr')}", flush=True)
        time.sleep(sleep)
    json.dump(summary, open(os.path.join(outdir, "_summary.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    run(json.load(open(sys.argv[1])), sys.argv[2])
