import numpy as np, pandas as pd

l = pd.read_csv("link.csv")
for k in ["all", "other"]:
    mask = l["sample"].eq("all") if k == "all" else l["sample"].ne("all")
    p = l.loc[mask, "p"].sort_values()
    l.loc[p.index, "holm"] = np.minimum(
        1, np.maximum.accumulate(p.values * np.arange(len(p), 0, -1))
    )
l.to_csv("corrected.csv", index=False)
print(l[l.holm < 0.05][["tree", "sample", "null", "p", "holm"]])
m = pd.read_csv("ml.csv").pivot(index=["start", "method"], columns="features", values="AP")
a = pd.read_csv("compare.csv").query("subset=='all'").set_index(["start", "method"])
assert (a[["full", "base"]] - m).abs().max().max() < 1e-6
c = pd.read_csv("omit_ci.csv")
assert len(c) == 12
z = pd.read_csv("refit_boot.csv")
assert len(z) == 2000
print(z.improvement.min())
print(pd.read_csv("refit_balance.csv").iloc[7:].std_after.abs().gt(0.1).sum())
