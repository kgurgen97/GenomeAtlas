from shared import *

t = pd.read_csv(O / "predictions.csv")
r = []
for label in ["original", "no_BI_dataset"]:
    q = bins(t[label])
    for wt in [(1, 1, 1), (3, 3, 1), (3, 4, 4), (4, 4, 1), (3, 1, 1)]:
        for rep in range(200):
            ix = order(q, wt, 7911 + rep)
            r.append([label, *wt, rep, *metrics(ix)])
a = pd.DataFrame(r, columns=["scenario", "eco", "rec", "phy", "rep"] + labels)
a.to_csv(O / "extra_ties.csv.gz", index=False)
g = a.groupby(["scenario", "eco", "rec", "phy"])
b = g[labels].mean()
for j in ["W", "edges", "coverage"]:
    for i in [0.025, 0.975]:
        b[j + str(i)] = g[j].quantile(i)
b.to_csv(O / "tie_summary.csv")
print(b[["W", "edges", "coverage", "W0.025", "W0.975"]].round(3))
