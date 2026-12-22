import json, pandas as pd, concurrent.futures as cf, subprocess, time, os

path = "data/matches.csv"
if not os.path.exists(path):
    ids = set(pd.read_csv("data/traits_matched.csv").id)
    a = pd.DataFrame(
        [j for j in map(json.loads, open("../../collection/gbif/match.jsonl")) if j["id"] in ids]
    )
    a.to_csv(path, index=False)
a = pd.read_csv(path)
print(len(a), a.match.value_counts(), a.skey.nunique(), flush=True)
out = "data/country.jsonl"
open(out, "a").close()
done = {i["id"] for i in map(json.loads, open(out))}


def one(t):
    url = (
        "https://api.gbif.org/v1/occurrence/search?speciesKey=%d&year=1600,2017&limit=0&facet=country&facetLimit=300"
        % t.skey
    )
    for i in range(3):
        try:
            time.sleep(0.22)
            z = json.loads(subprocess.check_output(["curl", "--max-time", "12", "-sLf", url]))
            return dict(
                id=t.id,
                n=z["count"],
                country={k["name"]: k["count"] for k in z["facets"][0]["counts"]}
                if z["facets"]
                else {},
            )
        except Exception:
            time.sleep(1 + i)


with cf.ThreadPoolExecutor(4) as pool, open(out, "a") as f:
    for j, r in enumerate(
        pool.map(one, [t for t in a.itertuples() if t.id not in done and pd.notna(t.skey)])
    ):
        if r:
            f.write(json.dumps(r) + "\n")
            f.flush()
        if j % 100 == 0:
            print(j, flush=True)
