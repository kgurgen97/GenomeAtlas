# Literature check beyond PubMed: Europe PMC hit count (all sources: PubMed, PMC full text, AGRICOLA, preprints ...)
# for the exact binomial, publication year <= 2017. Resumable; writes lit2/epmc.jsonl {id, n}.
import json, sys, time, urllib.parse, urllib.request, concurrent.futures as cf, os
import pandas as pd

UA = {"User-Agent": "genome-atlas-research"}
API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
OUT = "lit2/epmc.jsonl"


def count(name):
    q = urllib.parse.urlencode(
        {
            "query": f'"{name}" AND PUB_YEAR:[1600 TO 2017]',
            "format": "json",
            "pageSize": 1,
            "resultType": "idlist",
        }
    )
    for i in range(10):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(API + q, headers=UA), timeout=90
            ) as r:
                return json.load(r)["hitCount"]
        except Exception as e:
            if i == 9:
                raise
            time.sleep(60 if getattr(e, "code", 0) == 429 else 5 * (i + 1))


if __name__ == "__main__":
    # argv[2]: species list (default lit2/needed.csv = species in genera with a first assembly 2018-2025, the only ones
    # that enter the genus x year conditional models)
    d = pd.read_csv(sys.argv[2] if len(sys.argv) > 2 else "lit2/needed.csv")
    done = set()
    if os.path.exists(OUT):
        done = {json.loads(l)["id"] for l in open(OUT)}
    todo = [(i, n) for i, n in d[["id", "name"]].itertuples(index=False) if i not in done]
    print("todo", len(todo), flush=True)
    with open(OUT, "a") as f, cf.ThreadPoolExecutor(int(sys.argv[1])) as ex:
        futs = {ex.submit(count, n): i for i, n in todo}
        for k, fu in enumerate(cf.as_completed(futs)):
            try:
                f.write(json.dumps({"id": int(futs[fu]), "n": fu.result()}) + "\n")
            except Exception as e:
                print("fail", futs[fu], e, flush=True)
            if k % 2000 == 0:
                f.flush()
                print(k, time.strftime("%H:%M:%S"), flush=True)
