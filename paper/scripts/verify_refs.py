"""Verify every bibliographic entry against OpenAlex before it is cited in the paper.
Writes paper/data/references_verified.json (metadata exactly as returned by OpenAlex)."""
import json, time, urllib.request, urllib.parse, sys, os

UA = "virtual-organs-survey/1.0 (research client)"
CANDIDATES = {
    # --- self-improvement / verifier / symbolic discovery ---
    "coscientist": "10.1038/s41586-026-10644-y",
    "alphaevolve": "10.48550/arxiv.2506.13131",
    "llmsr": "10.48550/arxiv.2404.18400",
    "physagent": "10.48550/arxiv.2602.12259",
    "godelagent": "10.18653/v1/2025.acl-long.1354",
    "recursive_introspection": "10.52202/079017-1754",
    "testtime_compute": "10.48550/arxiv.2408.03314",
    "multiagent_verify": "10.48550/arxiv.2502.20379",
    "rsi_review": "10.48550/arxiv.2607.07663",
    "sindy": "10.1073/pnas.1517384113",
    "pysr": "10.48550/arxiv.2305.01582",
    "lasso": "10.1111/j.2517-6161.1996.tb02080.x",
    "ridge": "10.1080/00401706.1970.10488634",
    "bootstrap": "10.1214/aos/1176344552",
    # --- virtual cells / digital twins ---
    "virtualcell_review": "10.1038/s41746-025-02198-6",
    "perturbation_benchmark": "10.1126/sciadv.aed3414",
    "vcworld": "10.48550/arxiv.2512.00306",
    "qsp_io": "10.1038/s41746-024-01188-4",
    "qsp_ai": "10.1016/j.drudis.2025.104448",
    # --- organ modelling ---
    "ord": "10.1371/journal.pcbi.1002061",
    "magnus_keizer": "10.1152/ajpcell.1998.274.4.C1158",
    "cardio_stack": "10.1002/psp4.13229",
    "cardio_bpj": "10.1016/j.bpj.2025.12.015",
    "hep_tox": "10.1093/toxsci/kfaf176",
    "ti_jtb": "10.1016/j.jtbi.2025.112310",
    "ti_exhaustion": "10.1007/s11538-025-01507-0",
    "lung_il6": "10.1016/j.cellsig.2025.112019",
    "beta_network": "10.1016/j.bpj.2026.08.013",
    "beta_multiscale": "10.3389/fchbi.2026.1996838",
    "oocyte_age": "10.1007/s00204-026-04540-7",
    "oocyte_variants": "10.1093/humupd/dmag012",
    "nsc_grn": "10.1038/s41586-025-09997-7",
    "holistic": "10.1098/rsif.2025.0468",
}

def fetch(doi):
    url = "https://api.openalex.org/works/https://doi.org/" + urllib.parse.quote(doi)
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)

out = {}
for key, doi in CANDIDATES.items():
    try:
        w = fetch(doi)
        auth = []
        for a in (w.get("authorships") or []):
            nm = (a.get("author") or {}).get("display_name")
            if nm:
                auth.append(nm)
        loc = w.get("primary_location") or {}
        src = (loc.get("source") or {}) or {}
        b = w.get("biblio") or {}
        out[key] = {
            "doi": doi, "title": w.get("title"), "year": w.get("publication_year"),
            "authors": auth, "journal": src.get("display_name"),
            "volume": b.get("volume"), "issue": b.get("issue"),
            "first_page": b.get("first_page"), "last_page": b.get("last_page"),
            "type": w.get("type"), "cited_by_count": w.get("cited_by_count"),
            "ok": True,
        }
        print(f"OK   {key:24s} {w.get('publication_year')} | {(w.get('title') or '')[:70]} | {src.get('display_name')}")
    except Exception as e:
        out[key] = {"doi": doi, "ok": False, "error": str(e)}
        print(f"FAIL {key:24s} {doi} :: {e}")
    time.sleep(0.15)

json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "data", "references_verified.json"), "w"), indent=1)
print("saved", sum(v["ok"] for v in out.values()), "of", len(out))
