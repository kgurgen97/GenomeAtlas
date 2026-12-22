import eco
from eco import E, h, pd, np

E.rows.clear()
x = h[(h.quality <= 1.1) & (h.occ > 0)].copy()
x["occupancy"] = np.log2(x.occ)
a = E.annual(x)
print(x.gmiss.sum(), x.natBI.eq(0).sum())
for k, v in [("GB", a), ("GBpositive", a[a.natBI > 0]), ("late", a[a.start >= 2021])]:
    for category in ["all", "dtol", "outside", "otherThanDToL"]:
        b = v.copy()
        if category == "otherThanDToL":
            b.event = b.event & ~b.cat.eq("dtol")
        elif category != "all":
            b.event = b.event & b.cat.eq(category)
        fit = E.fit(b, k + "_" + category, ["occupancy", "pub", "natBI", "natEU", "natRest"])
        if category == "dtol":
            ref = fit
        if category == "otherThanDToL":
            E.contrast(50557, k, ref, fit)
pd.DataFrame(
    E.rows, columns="cl model term ratio lo hi events mixed families condition reliable".split()
).to_csv("regional.csv", index=False)
pd.DataFrame(E.tests, columns="cl model term ratio lo hi p reliable".split()).to_csv(
    "regional_tests.csv", index=False
)
