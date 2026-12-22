# Naturalist attention before the cohort date, from GBIF (records with event year <= 2017).
# 1) match: /species/match (name + class, strict) -> accepted GBIF speciesKey for every cohort species -> gbif/match.jsonl
# 2) facets: occurrence counts per matched speciesKey (batches of keys), year 1600-2017, facet on speciesKey,
#    unfiltered and filtered (British Isles, Europe, human observation, preserved specimen) -> gbif/facet_<class>_<filter>.csv
# Caveat: GBIF today holds records digitised after 2017 for events dated <= 2017, so counts describe historical
# recording as visible in GBIF now, not as of 1 Jan 2018.
import json, os, sys, time, urllib.parse, urllib.request, urllib.error, concurrent.futures as cf
import pandas as pd

UA = {"User-Agent": "genome-atlas-research"}


def get(url, tries=12):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if i == tries - 1:
                raise
            time.sleep(45 if e.code == 429 else 5 * (i + 1))
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def match(row):
    tid, name, cl = row
    cls = "Insecta" if cl == 50557 else "Arachnida"
    m = get(
        "https://api.gbif.org/v1/species/match?"
        + urllib.parse.urlencode(
            {"name": name, "class": cls, "kingdom": "Animalia", "strict": "true"}
        )
    )
    return {
        "id": int(tid),
        "name": name,
        "match": m.get("matchType"),
        "conf": m.get("confidence"),
        "rank": m.get("rank"),
        "status": m.get("status"),
        "gclass": m.get("class"),
        "skey": m.get("speciesKey"),
        "gname": m.get("species"),
    }


FILTERS = {
    "all": [],
    "bi": [
        ("country", "GB"),
        ("country", "IE"),
        ("country", "IM"),
        ("country", "JE"),
        ("country", "GG"),
    ],
    "europe": [("continent", "EUROPE")],
    "human": [("basisOfRecord", "HUMAN_OBSERVATION")],
    "spec": [("basisOfRecord", "PRESERVED_SPECIMEN")],
}


def facets(flt, keys, B=150):
    # counts for the matched cohort keys only: multi-valued taxonKey filter, facet on speciesKey (facetOffset is capped at 10000)
    out = f"gbif/facet_{flt}.csv"
    if os.path.exists(out):
        return
    rows = []
    for i in range(0, len(keys), B):
        q = (
            [("year", "1600,2017"), ("limit", 0), ("facet", "speciesKey"), ("facetLimit", 1000)]
            + [("taxonKey", k) for k in keys[i : i + B]]
            + FILTERS[flt]
        )
        c = get("https://api.gbif.org/v1/occurrence/search?" + urllib.parse.urlencode(q))["facets"]
        rows += [(int(x["name"]), x["count"]) for x in (c[0]["counts"] if c else [])]
        if i % (B * 100) == 0:
            print(flt, i, time.strftime("%H:%M:%S"), flush=True)
    pd.DataFrame(rows, columns=["skey", "n"]).drop_duplicates("skey").to_csv(out, index=False)
    print(out, len(rows), flush=True)


if __name__ == "__main__":
    os.makedirs("gbif", exist_ok=True)
    if sys.argv[1] == "facets":
        m = pd.read_json("gbif/match.jsonl", lines=True)
        ok = m[
            m.match.isin(["EXACT", "FUZZY"])
            & m["rank"].isin(["SPECIES", "SUBSPECIES", "VARIETY"])
            & m.skey.notna()
        ]
        keys = sorted(ok.skey.astype(int).unique())
        print("keys", len(keys), flush=True)
        for f in FILTERS:
            facets(f, keys)
    else:
        OUT = "gbif/match.jsonl"
        done = set()
        if os.path.exists(OUT):
            done = {json.loads(l)["id"] for l in open(OUT)}
        d = pd.read_csv("data.csv", usecols=["id", "name", "cl"])
        todo = [
            r
            for r in d[["id", "name", "cl"]].itertuples(index=False, name=None)
            if r[0] not in done
        ]
        print("done", len(done), "todo", len(todo), flush=True)
        with open(OUT, "a") as fh, cf.ThreadPoolExecutor(int(sys.argv[2])) as ex:
            futs = {ex.submit(match, r): r for r in todo}
            for k, f in enumerate(cf.as_completed(futs)):
                try:
                    fh.write(json.dumps(f.result()) + "\n")
                except Exception as e:
                    print("fail", futs[f], e, flush=True)
                if k % 5000 == 0:
                    fh.flush()
                    print(k, time.strftime("%H:%M:%S"), flush=True)
