"""Check occupancy differences in percentage points."""

import pandas as pd, numpy as np, zipfile

a = pd.read_csv(
    zipfile.ZipFile("inputs/traits.zip").open("data/ecological_traits_2024.csv"),
    skiprows=1,
    encoding="latin1",
)
a.columns = a.columns.str.strip()
cols = a.columns[-21:]
a["name"] = a.scientific_name.str.strip()
a["breadth"] = sum(
    a[[k for k in cols if k.startswith(str(i))]]
    .apply(pd.to_numeric, errors="coerce")
    .eq(1)
    .any(axis=1)
    .astype(int)
    for i in range(1, 7)
)
a["broad"] = a.breadth.clip(upper=2)
a["specificity"] = a.specificity.str.strip().str.lower()
a = a[(~a.name.duplicated(False)) & (a.broad > 0) & a.specificity.notna()]
g = (
    pd.read_csv("inputs/gb_sd.csv.gz")
    .groupby(["scheme", "name"])
    .agg(
        n=("occ", "count"),
        ny=("year", "nunique"),
        m=("rhat", "count"),
        q=("rhat", "max"),
        pp=("occ", "mean"),
    )
    .reset_index()
)
g = g[~g.name.duplicated(False)].query("scheme=='Moths' and n==5 and m==5 and ny==5")
g.pp *= 100
c = pd.read_csv("inputs/cohort.csv.gz").query("cl==50557")
d = c.query("year>=2018")


def frame(c):
    return g.merge(c[~c.name.duplicated(False)], on="name").merge(
        a[["name", "specificity", "broad"]], on="name"
    )


v = frame(d)
x = v[v.q <= 1.1]
assert set(x.id) == set(
    pd.read_csv("traits_matched.csv").dropna(subset=["broad", "specificity"]).id
)


def calc(z, sel):
    def summary(t):
        return t.groupby(["specificity", "broad"]).pp.agg(["mean", "size"])

    u = summary(z)
    r = z[sel]
    t = summary(r)
    assert len(u) == len(t) == 8
    return [
        len(z),
        len(r),
        z.pp.mean(),
        r.pp.mean(),
        r.pp.mean() - z.pp.mean(),
        ((t["mean"] - u["mean"]) * u["size"]).sum() / len(z),
        t["size"].min(),
    ]


arr = []
for name, z in [
    ("primary", x),
    ("Rhat_1.2", v.query("q<=1.2")),
    ("all_complete", v),
    ("including_prior", frame(c).query("q<=1.1")),
]:
    arr.append([name, *calc(z, z.year <= 2025)])
for k in ["dtol", "erga"]:
    arr.append([k + "_same_target", *calc(x, x.cat == k)])
w = x[x.cat != "dtol"]
arr.append(["remove_dtol_from_both", *calc(w, w.year <= 2025)])
for fam in x.family.unique():
    z = x[x.family != fam]
    arr.append(["omit_family_" + str(fam), *calc(z, z.year <= 2025)])
r = pd.DataFrame(
    arr,
    columns="sample n selected all_mean selected_mean raw_gap standardised_gap min_selected_in_group".split(),
)
print(r.iloc[:7].round(3).to_string(index=False))
print(r.iloc[7:].standardised_gap.agg(["min", "max"]))
r.to_csv("reviewer_check.csv", index=False)
# Paired genus resampling. Complete-case limits for sparse groups are diagnostics only.
rng = np.random.default_rng(8762)


def boot(z):
    j, u = pd.factorize(z.genus)
    n = len(u)
    w = rng.multinomial(n, np.full(n, 1 / n), 4999)[:, j].astype(float)
    h = pd.get_dummies(z.specificity + z.broad.astype(str), dtype=float).values
    y = z.pp.to_numpy()

    def calc2(mask):
        a = w * np.asarray(mask)
        ct = a @ h
        return (
            (a @ y) / a.sum(1),
            ct,
            np.divide(a @ (h * y[:, None]), ct, out=np.full_like(ct, np.nan), where=ct > 0),
        )

    m, c0, _ = calc2(z.year.notna())
    for k, mask in [
        ("pooled", z.year <= 2025),
        ("dtol", z.cat == "dtol"),
        ("erga", z.cat == "erga"),
    ]:
        v, ct, t = calc2(mask)
        a = (t * c0).sum(1) / c0.sum(1) - m
        print(
            len(z),
            k,
            "raw interval",
            np.percentile(v - m, [2.5, 97.5]),
            "standardised valid",
            np.isfinite(a).sum(),
            "of 4999",
            "conditional limits",
            np.nanpercentile(a, [2.5, 97.5]),
        )


boot(x)
