import effects_checks as E, pandas as pd, numpy as np

d = pd.read_csv("cohort.csv.gz", float_precision="round_trip").query("cl==50557")
a = E.annual(d)
a = a[a.start >= 2021]
a = a[a.gmiss == 0]
h = a[a.event & a.cat.isin(["dtol", "outside"])]
for keys in [["genus"], ["genus", "start"]]:
    common = h[h.groupby(keys).cat.transform("nunique") == 2]
    print(keys, common.cat.value_counts(), common.genus.nunique(), common.family.nunique())
    if len(keys) > 1:
        continue
    z = a[a.genus.isin(common.genus)]
    result = {}
    for c in ["dtol", "outside"]:
        b = z.copy()
        b.event = b.event & b.cat.eq(c)
        result[c] = E.fit(b, c, ["common", "pub", "alt", "synonyms", "pest", "nat"])
    E.contrast(50557, "shared", result["dtol"], result["outside"])
print(E.rows)
pd.DataFrame(E.tests, columns="cl model term ratio lo hi p reliable".split()).to_csv(
    "overlap.csv", index=False
)
