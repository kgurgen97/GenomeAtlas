import json, pandas as pd


def arr(v):
    return v if isinstance(v, list) else [v]


for i, src in [(3297, "odonata"), (2799, "ants"), (3289, "odonata2")]:
    z = json.load(open(str(i) + ".json"))["data"]["nexml"]
    print(
        i, [s.get("$") for s in z["meta"] if s.get("@property") == "ot:studyPublicationReference"]
    )
    for t in arr(z["trees"]["tree"])[:3]:
        print(t.get("@label"), len(t["node"]), t["edge"][0], str(t["meta"])[:180])
    o = {
        s["@id"]: next(v["$"] for v in arr(s["meta"]) if v.get("@property") == "ot:originalLabel")
        for s in z["otus"]["otu"]
    }
    print(list(o.values())[:4])
    t = arr(z["trees"]["tree"])[0]
    parent = {e["@target"]: (e["@source"], float(e["@length"])) for e in t["edge"]}
    names = {n["@id"]: o[n["@otu"]].replace("_", " ").strip() for n in t["node"] if "@otu" in n}
    if src == "ants":
        names = {n: k.replace(".", " ") for n, k in names.items()}
    if src == "odonata2":
        import re, collections

        names = {
            n: " ".join(k.split()[-2:])
            for n, k in names.items()
            if re.fullmatch(r"[A-Z][a-z]+ [a-z-]+", " ".join(k.split()[-2:]))
        }
        counts = collections.Counter(names.values())
        names = {n: k for n, k in names.items() if counts[k] == 1}
    rows = []
    for node, name in names.items():
        while node in parent:
            par, w = parent[node]
            rows.append([name, int(node[4:]), w])
            node = par
    a = pd.DataFrame(rows, columns=["name", "node", "length"])
    print(
        len(names),
        a.name.nunique(),
        a.length.min(),
        a.groupby("name").length.sum().agg(["min", "max"]),
    )
    a.to_csv(src + ".csv.gz", index=False)
