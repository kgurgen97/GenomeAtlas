import os

# Approximate GBIF as it stood on 1 Jan 2018: occurrence records (year <= 2017) only from datasets registered in GBIF
# before 2018 (gbif/datasets_meta.csv 'created'). For each such dataset with records of the class (optionally filtered:
# British Isles, Europe, human observation), facet on speciesKey; datasets with more than 11 000 species are split by order, then family, then genus.
# Conservative: a dataset re-registered after 2017 drops out even if its records were visible earlier under another key;
# records added after 2017 to an old dataset stay in (residual leakage).
# Output: gbif/snap_<filter>.csv with columns datasetKey, skey, n.
import json, os, sys, time, urllib.parse, concurrent.futures as cf
import pandas as pd
import gbif_fetch as g

API = "https://api.gbif.org/v1/occurrence/search?"


def facet(q, field):
    rows = []
    off = 0
    while True:
        c = g.get(
            API
            + urllib.parse.urlencode(
                q + [("limit", 0), ("facet", field), ("facetLimit", 1000), ("facetOffset", off)]
            )
        )["facets"]
        c = c[0]["counts"] if c else []
        rows += [(x["name"], x["count"]) for x in c]
        if len(c) < 1000:
            return rows, False
        if off >= 10000:
            return rows, True
        off += 1000


RANKS = ["orderKey", "familyKey", "genusKey"]


def split(q, level=0):
    rows, capped = facet(q, "speciesKey")
    if not capped:
        return rows
    if level == len(RANKS):
        print("still capped", q, flush=True)
        return rows
    out = []
    for k, _ in facet(q, RANKS[level])[0]:
        out += split(q + [(RANKS[level], k)], level + 1)
    return out


def dataset(ck, dk, flt):
    rows = split([("classKey", ck), ("year", "1600,2017"), ("datasetKey", dk)] + g.FILTERS[flt])
    return [(dk, int(s), n) for s, n in rows]


if __name__ == "__main__":
    flt = sys.argv[1]
    out = f"gbif/snap_{flt}.csv"
    lock = out + ".lock"
    if os.path.exists(out) or os.path.exists(lock):
        print(flt, "skip: done or running elsewhere", flush=True)
        sys.exit(0)
    open(lock, "w").close()
    meta = pd.read_csv("gbif/datasets_meta.csv")
    old = set(meta[meta.created.str[:4].astype(int) < 2018].datasetKey)
    jobs = []
    for ck in [216, 367]:
        ds, _ = facet([("classKey", ck), ("year", "1600,2017")] + g.FILTERS[flt], "datasetKey")
        jobs += [(ck, k) for k, n in ds if k in old]
    print(flt, "old datasets", len(jobs), flush=True)
    res = []
    with cf.ThreadPoolExecutor(int(sys.argv[2])) as ex:
        futs = {ex.submit(dataset, ck, dk, flt): dk for ck, dk in jobs}
        for i, f in enumerate(cf.as_completed(futs)):
            try:
                res += f.result()
            except Exception as e:
                print("fail", futs[f], e, flush=True)
            if i % 200 == 0:
                print(flt, i, time.strftime("%H:%M:%S"), flush=True)
    pd.DataFrame(res, columns=["datasetKey", "skey", "n"]).to_csv(out, index=False)
    print(out, len(res), flush=True)
