"""Literature survey helper: Europe PMC search (JSON REST API)."""
import json, sys, time, urllib.parse, urllib.request

HEADERS = {"User-Agent": "virtual-organs-survey/1.0 (research client)"}


def fetch(url, timeout=60):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def search(q, n=6, core=False):
    url = ("https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=" + urllib.parse.quote(q)
           + f"&format=json&pageSize={n}&resultType={'core' if core else 'lite'}&sort=CITED%20desc")
    for attempt in range(3):
        try:
            d = fetch(url)
            break
        except Exception as e:  # noqa
            err = str(e)
            time.sleep(3 + attempt * 3)
    else:
        return {"query": q, "error": err}
    out = []
    for r in d.get("resultList", {}).get("result", []):
        out.append({
            "title": r.get("title"), "year": r.get("pubYear"), "doi": r.get("doi"),
            "journal": r.get("journalTitle") or r.get("bookOrReportDetails", {}).get("publisher") or r.get("source"),
            "authors": r.get("authorString", "")[:120], "pmid": r.get("pmid"), "pmcid": r.get("pmcid"),
            "cites": r.get("citedByCount"), "abstract": (r.get("abstractText") or "")[:1200],
            "source": r.get("source"), "id": r.get("id"),
        })
    return {"query": q, "count": d.get("hitCount"), "results": out}


if __name__ == "__main__":
    queries = json.load(open(sys.argv[1]))
    out = {}
    for name, q in queries.items():
        out[name] = search(q)
        print(f"== {name}: {q}  (count={out[name].get('count')}, err={out[name].get('error', '')})")
        for r in out[name].get("results", []):
            print(f"  [{r['year']}] {r['title']} | {r['journal']} | cites={r['cites']} | {r['doi']} | {r['pmcid']}")
        time.sleep(0.5)
    json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
