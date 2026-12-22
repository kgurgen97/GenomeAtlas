from common6 import *
import effects_checks as E

x["occupancy"] = np.log2(x.occ)
a = E.annual(x)
for level in ["order", "family"]:
    for tax in sorted(x[level].unique()):
        k = f"{level}_{tax}"
        for l in ["any", "dtol", "remaining"]:
            b = a[a[level] != tax].copy()
            if l != "any":
                b.event = b.event & b.dtol.eq(l == "dtol")
            f = E.fit(b, k + "_" + l, ["occupancy", "pub", "natBI", "natEU", "natRest"])
            if l == "dtol":
                ref = f
        E.contrast(50557, k, ref, f)
for source, cols, n in [
    (E.rows, "cl model term ratio lo hi events mixed families condition reliable", "hr"),
    (E.tests, "cl model term ratio lo hi p reliable", "contrast"),
]:
    h = pd.DataFrame(source, columns=cols.split()).query("term=='occupancy'")
    h.to_csv("drop_" + n + ".csv", index=False)
    print(
        h.groupby(h.model.str.split("_").str[0] + h.model.str.split("_").str[2].fillna("")).agg(
            {"ratio": ["min", "max"], "lo": "min", "reliable": "mean"}
        )
    )
