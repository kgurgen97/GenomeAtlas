import pandas as pd, numpy as np
from collections import Counter

d = pd.read_csv("base.csv").set_index("id")
out = d[["cl"]].copy()
for f in ["grafted_solution", "labelled_supertree"]:
    paths = {}
    for l in open(f + ".tsv"):
        i, *nodes = map(int, l.split())
        paths[i] = nodes
    for cl, h in d.groupby("cl"):
        v = {i: paths[i] for i in h.index if i in paths}
        n = Counter(node for path in v.values() for node in path)
        for lim in [20, 50, 100]:
            blocks = {i: next(k for k in path if n[k] <= lim) for i, path in v.items()}
            out.loc[list(blocks), f.split("_")[0] + str(lim)] = list(blocks.values())
        print(cl, f, len(v))
out.drop(columns="cl").to_csv("blocks.csv")
