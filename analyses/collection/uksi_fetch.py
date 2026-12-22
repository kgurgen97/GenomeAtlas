# Fetch UK Species Inventory (UKSI, GBIF dataset dbaa27eb-29e7-4cbb-8eab-3f689cfce116, doi 10.15468/rm6pm4)
# species-rank names for Insecta and Arachnida (accepted names and synonyms) into uksi/uksi_species.csv.
# Paged per order so each query stays well under the search API's depth limit; pages are cached in uksi/pages.
import json, subprocess, time, csv
from pathlib import Path

DS = "dbaa27eb-29e7-4cbb-8eab-3f689cfce116"
API = "https://api.gbif.org/v1/species/search"
cache = Path("uksi/pages")
cache.mkdir(parents=True, exist_ok=True)


def get(params, tag=None):
    f = cache / (tag + ".json") if tag else None
    if f and f.exists():
        return json.loads(f.read_text())
    for j in range(5):
        try:
            out = subprocess.check_output(
                ["curl", "-fsSL", "--max-time", "180", "-G", API]
                + sum([["--data-urlencode", f"{k}={v}"] for k, v in params.items()], [])
            )
            d = json.loads(out)
            # keep only what we need, so the cache stays small
            d["results"] = [
                {
                    k: x.get(k)
                    for k in [
                        "key",
                        "canonicalName",
                        "taxonomicStatus",
                        "accepted",
                        "taxonID",
                        "rank",
                    ]
                }
                for x in d["results"]
            ]
            if f:
                f.write_text(json.dumps(d))
            return d
        except Exception as e:
            print("retry", tag, str(e)[:60], flush=True)
            time.sleep(5 * (j + 1))
    raise RuntimeError(params)


def children(k, rank):
    out = []
    off = 0
    while True:
        d = get(
            {"datasetKey": DS, "highertaxonKey": k, "rank": rank, "limit": 500, "offset": off},
            f"{rank}_{k}_{off}",
        )
        out += d["results"]
        if d.get("endOfRecords") or not d["results"]:
            return out
        off += 500


rows = []
for cl in ["Insecta", "Arachnida"]:
    ck = next(
        x["key"]
        for x in get({"datasetKey": DS, "q": cl, "rank": "CLASS", "limit": 5}, "class_" + cl)[
            "results"
        ]
        if x.get("canonicalName") == cl
    )
    orders = [o for o in children(ck, "ORDER") if o["taxonomicStatus"] == "ACCEPTED"]
    print(cl, "orders", len(orders), flush=True)
    for o in orders:
        sp = children(o["key"], "SPECIES")
        rows += [
            [
                cl,
                o["canonicalName"],
                x["canonicalName"] or "",
                x["taxonomicStatus"] or "",
                x["accepted"] or "",
                x["taxonID"] or "",
            ]
            for x in sp
        ]
        print(cl, o["canonicalName"], len(sp), flush=True)
with open("uksi/uksi_species.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["class", "order", "name", "status", "accepted", "taxonID"])
    w.writerows(rows)
print("saved", len(rows))
