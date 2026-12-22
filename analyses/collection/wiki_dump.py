# Wikipedia attention from Wikimedia pageview_complete monthly dumps (user agents), June 2016 + June 2017.
# Articles are matched by page_id (stable under renames), falling back to title. Writes wiki/views.csv (id,title,views).
import json, sys, time, subprocess, urllib.parse, urllib.request, os
import pandas as pd

UA = {"User-Agent": "genome-atlas-research (academic bibliometric study)"}
a = pd.read_csv("wiki/articles.csv")
if not os.path.exists("wiki/pageids.csv"):
    rows = []
    T = list(a.title)
    for k in range(0, len(T), 50):
        q = urllib.parse.urlencode(
            {
                "action": "query",
                "titles": "|".join(T[k : k + 50]),
                "format": "json",
                "formatversion": 2,
            }
        )
        for i in range(8):
            try:
                j = json.load(
                    urllib.request.urlopen(
                        urllib.request.Request(
                            "https://en.wikipedia.org/w/api.php?" + q, headers=UA
                        ),
                        timeout=60,
                    )
                )
                break
            except Exception:
                time.sleep(5 * (i + 1))
        norm = {n["to"]: n["from"] for n in j["query"].get("normalized", [])}
        rows += [
            (norm.get(p["title"], p["title"]).replace(" ", "_"), p.get("pageid"))
            for p in j["query"]["pages"]
        ]
        if k % 5000 == 0:
            print("pageids", k, time.strftime("%H:%M:%S"), flush=True)
    pd.DataFrame(rows, columns=["title", "pageid"]).to_csv("wiki/pageids.csv", index=False)
p = pd.read_csv("wiki/pageids.csv")
a["title_"] = a.title.str.replace(" ", "_")
a = a.merge(p.rename(columns={"title": "title_"}), on="title_", how="left")
pid = {str(int(x)): i for x, i in zip(a.pageid, a.id) if pd.notna(x)}
tit = {t: i for t, i in zip(a.title_, a.id)}
print("articles", len(a), "with pageid", len(pid), flush=True)
views = {}
for ym in sys.argv[1:] or ["2016-06", "2017-06"]:
    y, m = ym.split("-")
    url = f"https://dumps.wikimedia.org/other/pageview_complete/monthly/{y}/{ym}/pageviews-{y}{m}-user.bz2"
    c = subprocess.Popen(
        f"curl -s -A genome-atlas-research {url} | bzcat", shell=True, stdout=subprocess.PIPE
    )
    seen = False
    n = 0
    for l in c.stdout:
        if not l.startswith(b"en.wikipedia "):
            if seen:
                break
            continue
        seen = True
        f = l.rstrip(b"\n").split(b" ")
        if len(f) < 6:
            continue  # wiki title page_id access total hourly; skip malformed lines
        i = pid.get(f[2].decode()) if f[2] != b"null" else None
        if i is None:
            i = tit.get(f[1].decode("utf8", "replace"))
        if i is not None:
            try:
                views[i] = views.get(i, 0) + int(f[-2])
                n += 1
            except ValueError:
                pass
    c.kill()
    print(ym, "matched lines", n, "species", len(views), time.strftime("%H:%M:%S"), flush=True)
a["views"] = a.id.map(views).fillna(0).astype(int)
a[["id", "title", "pageid", "views"]].to_csv("wiki/views.csv", index=False)
print("done", (a.views > 0).sum(), flush=True)
