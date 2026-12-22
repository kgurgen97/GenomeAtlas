from common6 import *
import effects_checks as E

x["occupancy"] = np.log2(x.occ)
a = E.annual(x)
for k in ["all", "chrday"]:
    for l in ["any", "dtol", "remaining"]:
        b = a.copy()
        if k == "chrday":
            b.event = b.event & b.chrday.eq(True)
        if l != "any":
            b.event = b.event & b.dtol.eq(l == "dtol")
        f = E.fit(b, k + "_" + l, ["occupancy", "pub", "natBI", "natEU", "natRest"])
        if l == "dtol":
            ref = f
    E.contrast(50557, k, ref, f)
pd.DataFrame(
    E.rows, columns="cl model term ratio lo hi events mixed families condition reliable".split()
).to_csv("quality.csv", index=False)
pd.DataFrame(E.tests, columns="cl model term ratio lo hi p reliable".split()).to_csv(
    "quality_test.csv", index=False
)
