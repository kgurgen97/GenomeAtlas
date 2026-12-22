import rdata, pandas as pd, numpy as np

t = rdata.read_rda("tree.rda")["tree_butterfly"]
p = {i: (j, w) for (j, i), w in zip(t["edge"], t["edge.length"])}
rows = []
for i, name in enumerate(t["tip.label"], 1):
    while i in p:
        j, w = p[i]
        rows.append([name.replace("_", " "), i, w])
        i = j
z = pd.DataFrame(rows, columns=["name", "node", "length"])
print(z.name.nunique(), z.groupby("name").length.sum().describe())
z.to_csv("dated.csv.gz", index=False)
