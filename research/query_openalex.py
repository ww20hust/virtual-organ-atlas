"""Literature survey helper: OpenAlex search with polite generic client name."""
import json, sys, time, urllib.parse, urllib.request

HEADERS = {"User-Agent": "virtual-organs-survey/1.0 (research client)"}


def fetch(url, timeout=45, headers=None):
    h = dict(HEADERS)
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def search(q, n=8):
    url = ("https://api.openalex.org/works?search=" + urllib.parse.quote(q)
           + f"&per-page={n}&select=id,doi,title,publication_year,cited_by_count,primary_location,authorships,type&sort=relevance_score:desc")
    try:
        d = fetch(url)
    except Exception as e:  # noqa
        return {"query": q, "error": str(e)}
    out = []
    for w in d.get("results", []):
        src = (w.get("primary_location") or {}).get("source") or {}
        out.append({
            "title": w.get("title"), "year": w.get("publication_year"), "doi": w.get("doi"),
            "cites": w.get("cited_by_count"), "journal": src.get("display_name"),
            "type": w.get("type"),
            "authors": [a["author"]["display_name"] for a in (w.get("authorships") or [])[:4]],
        })
    return {"query": q, "count": d.get("meta", {}).get("count"), "results": out}


if __name__ == "__main__":
    queries = json.load(open(sys.argv[1]))
    out = {}
    for name, q in queries.items():
        out[name] = search(q)
        print(f"== {name}: {q}  (count={out[name].get('count')}, err={out[name].get('error', '')})")
        for r in out[name].get("results", []):
            print(f"  [{r['year']}] {r['title']} | {r['journal']} | cites={r['cites']} | {r['doi']}")
        time.sleep(0.3)
    json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
