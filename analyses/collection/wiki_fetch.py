# Second attention measure: English Wikipedia pageviews (user agent) Jan 2016 - Dec 2017.
# Step 1: Wikidata -> enwiki article via NCBI taxon id (P685), then via taxon name (P225) for the rest.
# Step 2: monthly pageviews summed over 2016-2017. Writes wiki/articles.csv and wiki/views.csv.
import json, sys, time, urllib.parse, urllib.request, concurrent.futures as cf, os
import pandas as pd

UA = {
    "User-Agent": "genome-atlas-research (academic bibliometric study)",
    "Accept": "application/sparql-results+json",
}


def get(url, data=None):
    for i in range(10):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, data=data, headers=UA), timeout=15
            ) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if i == 9:
                raise
            time.sleep(min(30, 1.5 * 2**i) if e.code == 429 else 5 * (i + 1))
        except Exception:
            if i == 9:
                raise
            time.sleep(5 * (i + 1))


def sparql(values, prop):
    v = " ".join(json.dumps(x) for x in values)
    q = f"SELECT ?key ?art WHERE {{ VALUES ?key {{{v}}} ?it wdt:{prop} ?key . ?art schema:about ?it ; schema:isPartOf <https://en.wikipedia.org/> . }}"
    j = get("https://query.wikidata.org/sparql", urllib.parse.urlencode({"query": q}).encode())
    return [
        (b["key"]["value"], urllib.parse.unquote(b["art"]["value"].split("/wiki/")[1]))
        for b in j["results"]["bindings"]
    ]


def views(title):
    t = urllib.parse.quote(title.replace(" ", "_"), safe="")
    j = get(
        f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/{t}/monthly/2016010100/2017123100"
    )
    return 0 if j is None else sum(x["views"] for x in j["items"])


if __name__ == "__main__":
    d = pd.read_csv("data.csv", usecols=["id", "name"])
    if not os.path.exists("wiki/articles.csv"):
        rows = []
        ids = [str(i) for i in d.id]
        for k in range(0, len(ids), 400):
            rows += [(int(a), t, "P685") for a, t in sparql(ids[k : k + 400], "P685")]
            time.sleep(1)
            if k % 8000 == 0:
                print("P685", k, len(rows), time.strftime("%H:%M:%S"), flush=True)
        got = {r[0] for r in rows}
        rest = d[~d.id.isin(got)]
        byname = dict(zip(rest.name, rest.id))
        names = list(byname)
        for k in range(0, len(names), 300):
            rows += [(int(byname[a]), t, "P225") for a, t in sparql(names[k : k + 300], "P225")]
            time.sleep(1)
            if k % 9000 == 0:
                print("P225", k, len(rows), time.strftime("%H:%M:%S"), flush=True)
        a = pd.DataFrame(rows, columns=["id", "title", "via"]).drop_duplicates("id")
        a.to_csv("wiki/articles.csv", index=False)
    a = pd.read_csv("wiki/articles.csv")
    print("articles", len(a), a.via.value_counts().to_dict(), flush=True)
    # pageviews: species entering the conditional models first (lit2/needed.csv), then the rest; resumable, gentle rate
    need = set(pd.read_csv("lit2/needed.csv").id)
    a = pd.concat([a[a.id.isin(need)], a[~a.id.isin(need)]])
    if "needed" in sys.argv:
        a = a[a.id.isin(need)]  # only species that enter the conditional models
    OUT = "wiki/views.jsonl"
    done = set()
    if os.path.exists(OUT):
        done = {json.loads(l)["id"] for l in open(OUT)}
    todo = [(i, t) for i, t in a[["id", "title"]].itertuples(index=False) if i not in done]
    print("todo", len(todo), flush=True)
    with open(OUT, "a") as f:  # sequential: the pageview API throttles parallel clients
        for k, (i, t) in enumerate(todo):
            try:
                f.write(json.dumps({"id": int(i), "views": views(t)}) + "\n")
            except Exception as e:
                print("fail", i, e, flush=True)
            if k % 100 == 0:
                f.flush()
                print(k, time.strftime("%H:%M:%S"), flush=True)
    v = pd.DataFrame([json.loads(l) for l in open(OUT)]).drop_duplicates("id")
    a = a.drop(columns="views", errors="ignore").merge(v, on="id", how="left")
    a.to_csv("wiki/views.csv", index=False)
    print("done", a.views.notna().sum(), (a.views > 0).sum(), flush=True)
