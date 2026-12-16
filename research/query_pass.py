"""Literature survey pass: OpenAlex title/abstract search, retraction-aware, with critical appraisal.

Same machinery as ``query_organs_openalex.py`` (kept for provenance). For every
query we pull the most-cited recent works, exclude retracted records at the API
(``is_retracted:false``), decode abstracts, and attach a transparent *heuristic* credibility
label (not a truth oracle):

  reject          retracted / expression of concern / withdrawn
  speculative     explicit non-mainstream framing ("mind uploading", "reality-shifting", ...)
  low-trust       very few citations for its age, or a retracted venue
  unverified      few citations and not a recognised venue — treated as an idea only
  credible        moderate citation velocity
  established     recognised venue / well cited
  preprint        arXiv/bioRxiv/medRxiv — ideas only, not treated as established
  preprint-established  preprint that is also heavily cited

Usage: python research/query_pass.py queries.json outdir
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HEADERS = {"User-Agent": "virtual-life-atlas-survey/1.0 (research client)", "Accept": "application/json"}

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
    "european heart journal", "heart rhythm", "europace", "diabetes care", "diabetes obesity",
    "molecular metabolism", "cell metabolism", "journal of clinical endocrinology",
    "biology of reproduction", "human reproduction update", "npj", "elife",
)


def fetch_json(url, timeout=30):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def decode_abstract(inv):
    if not inv:
        return ""
    pos = []
    for word, ps in inv.items():
        for p in ps:
            pos.append((p, word))
    return " ".join(w for _, w in sorted(pos))[:1600]


def quality(rec, this_year=2026):
    title = rec.get("title") or ""
    venue = (rec.get("journal") or "")
    vlow = venue.lower()
    if rec.get("is_retracted") or RETRACT_RE.search(title):
        return "reject", ["retraction flag"]
    if SUSPICIOUS_RE.search(title + " " + (rec.get("abstract") or "")):
        return "speculative", ["non-mainstream framing"]
    if "retracted" in vlow:
        return "reject", ["retracted venue"]
    year = rec.get("year") or this_year
    age = max(0.5, this_year - year + 0.5)
    cites = rec.get("cites") or 0
    vel = cites / age
    stype = (rec.get("source_type") or "")
    is_preprint = (rec.get("type") == "preprint") or ("arxiv" in vlow) or ("biorxiv" in vlow) or ("medrxiv" in vlow) or ("research square" in vlow) or ("ssrn" in vlow) or ("preprint" in vlow) or (not venue and not stype)
    top = any(vlow.startswith(t) or t in vlow for t in TOP_VENUES)
    if cites < 3 and age > 2:
        label, why = "low-trust", [f"{cites} citations after {age:.1f} y"]
    elif is_preprint:
        label, why = ("preprint-established" if (cites >= 40 or vel >= 15) else "preprint"), ["preprint"]
    elif top:
        label, why = "established", ["recognised venue"]
    elif vel >= 4:
        label, why = "established", ["well cited"]
    elif vel >= 1.0:
        label, why = "credible", ["moderate citation velocity"]
    else:
        label, why = "unverified", ["low citation velocity", "non-top venue"]
    if stype == "repository":
        why.append("repository record")
    return label, why


def openalex(q, n=8, from_date="2020-01-01"):
    flt = urllib.parse.quote(f"title_and_abstract.search:{q},from_publication_date:{from_date},is_retracted:false")
    url = (f"https://api.openalex.org/works?filter={flt}&per-page={n}"
           f"&select=id,doi,title,publication_year,cited_by_count,primary_location,authorships,type,referenced_works_count,is_retracted,abstract_inverted_index"
           f"&sort=cited_by_count:desc")
    d = fetch_json(url)
    out = []
    for w in d.get("results", []):
        loc = w.get("primary_location") or {}
        src = loc.get("source") or {}
        out.append({
            "source": "openalex", "id": w.get("id"), "doi": w.get("doi"), "title": w.get("title"),
            "year": w.get("publication_year"), "cites": w.get("cited_by_count"),
            "journal": src.get("display_name"), "source_type": src.get("type"), "type": w.get("type"),
            "refs": w.get("referenced_works_count"), "is_retracted": w.get("is_retracted"),
            "authors": [a["author"]["display_name"] for a in (w.get("authorships") or [])[:4]],
            "abstract": decode_abstract(w.get("abstract_inverted_index")),
        })
    return out


def run(queries, outdir, n=8, from_date="2020-01-01"):
    os.makedirs(outdir, exist_ok=True)
    summary = {}
    for name, q in queries.items():
        err = ""
        recs = []
        for attempt in range(12):
            try:
                recs = openalex(q, n=n, from_date=from_date)
                err = ""
                break
            except urllib.error.HTTPError as e:  # noqa
                err = str(e)
                wait = 8.0 * (attempt + 1)
                try:
                    body = e.read().decode("utf-8", "replace")
                    m = re.search(r'"retryAfter":\s*(\d+)', body)
                    if m:
                        wait = max(wait, float(m.group(1)) + 1.0)
                except Exception:
                    pass
                time.sleep(min(wait, 45.0))
            except Exception as e:  # noqa
                err = str(e)
                time.sleep(2 + 2 * attempt)
        if not recs:
            err = err + " (gave up)"
        for r in recs:
            r["quality"], r["quality_reasons"] = quality(r)
        order = {"reject": 0, "speculative": 1, "low-trust": 2, "unverified": 3, "credible": 4, "preprint": 5, "preprint-established": 6, "established": 7}
        recs.sort(key=lambda r: (-order.get(r["quality"], 0), -(r.get("cites") or 0)))
        json.dump({"query": q, "error": err, "results": recs}, open(os.path.join(outdir, f"q_{name}.json"), "w"), ensure_ascii=False, indent=1)
        kept = [r for r in recs if r["quality"] in ("established", "preprint-established", "credible")]
        summary[name] = {"query": q, "n": len(recs), "kept": len(kept), "error": err}
        print(f"== {name}: {q} -> {len(recs)} hits, {len(kept)} credible+ {err}", flush=True)
        for r in recs[:4]:
            print(f"   [{r['quality']:<19}] {r.get('year')} | {str(r.get('title'))[:90]} | {str(r.get('journal'))[:30]} | c={r.get('cites')}", flush=True)
        time.sleep(1.15)
    json.dump(summary, open(os.path.join(outdir, "_summary.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    run(json.load(open(sys.argv[1])), sys.argv[2])
