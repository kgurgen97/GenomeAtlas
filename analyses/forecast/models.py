import sys, os
from pathlib import Path

out = Path(__file__).resolve().parent
import numpy as np, pandas as pd, effects_checks as E

os.chdir(out)
d = pd.read_csv("cohort.csv.gz", float_precision="round_trip")
need = set(d[d.eligible].id)


class T:
    CORE = ["common", "pub", "alt", "synonyms", "pest"]


f = d[d.cl == 50557]
a = E.annual(f)
core = T.CORE + ["nat", "gmiss"]
print(pd.crosstab(a[a.event].start, a.cat))
print(f.query("year>=2018").shape, f.query("year>=2018").genus.nunique())


def run(z, k, cols, ps):
    r = {}
    for p in ps:
        b = z.copy()
        if p != "all":
            b["event"] = b.event & b.cat.eq(p)
        r[p] = E.fit(b, k + "_" + p, cols)
    if "dtol" in r:
        E.contrast(50557, k, r["dtol"], r["outside"])
    return r


pp = ["dtol", "erga", "outside", "otherprog", "all"]
run(a, "main", core, pp)
run(a[a.start >= 2021], "concurrent", core, ["dtol", "outside"])
run(a[a.start >= 2024], "late", core, pp)
run(a, "region", T.CORE + ["natBI", "natEU", "natRest", "gmiss"], pp)
run(a[a.id.isin(need)], "wiki", core + ["wiki"], pp)
run(a[a.id.isin(need)], "wiki2", core + ["wiki", "positive"], pp)
w = {
    t: run(a[a.start.between(t, t + 1)], str(t), core, ["all", "outside"])
    for t in range(2018, 2026, 2)
}
for p in ["all", "outside"]:
    E.contrast(50557, "trend_" + p, w[2024][p], w[2018][p])
run(a[(a.ukall == 1) & (a.gmiss == 0)], "uk", T.CORE + ["nat", "uk"], ["dtol", "outside"])
run(a[a.order != 7088], "noLep", core, ["dtol", "outside"])
run(a, "noPest", [k for k in core if k != "pest"], ["dtol", "outside"])
ac = a.copy()
ac.event = ac.event & ac.chrday.eq(True)
run(ac, "chrom", core, ["dtol", "outside"])
os.chdir(out)
E.save()
