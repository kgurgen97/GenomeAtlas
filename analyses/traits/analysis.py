from prep import *
import os

B = 4999
rng = np.random.default_rng(27049)


def weights(d):
    j, k = pd.factorize(d.genus)
    n = len(k)
    return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), B)])[:, j]


def stats(v):
    return [v[0], *np.nanpercentile(v[1:], [2.5, 97.5]), np.isfinite(v[1:]).sum()]


def div(a, b):
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)


out = []
groups = []


def test(label, d, col=None, pair=None):
    d = d.dropna(subset=["pp"] + ([col] if col else []))
    w = weights(d)
    r = d.release.to_numpy()
    y = d.pp.to_numpy()
    wr = w * r

    def add(m, v):
        out.append([label, len(d), r.sum(), m, *stats(v)])

    def mean(a):
        return div(a @ y, a.sum(1))

    add("all", mean(w))
    add("released", mean(wr))
    add("shift", mean(wr) - mean(w))
    if col is None:
        return
    if col in ["months", "breadth"]:
        z = d[col].to_numpy(float)

        def slope(a):
            return div(a @ (y * z) - (a @ z) * mean(a), a @ (z * z) - (a @ z) ** 2 / a.sum(1))

        add("slope_all", slope(w))
        add("slope_released", slope(wr))
        add("slope_change", slope(wr) - slope(w))
        return
    H = pd.get_dummies(d[col], dtype=float)
    h = H.to_numpy()

    def m(a):
        return div(a @ (h * y[:, None]), a @ h)

    u = m(w)
    v = m(wr)
    p = w @ h / w.sum(1)[:, None]
    add("within", ((v - u) * p).sum(1))
    for i, key in enumerate(H.columns):
        groups.append(
            [
                label,
                key,
                int(h[:, i].sum()),
                int(r @ h[:, i]),
                u[0, i],
                v[0, i],
                *stats(v[:, i] - u[:, i]),
            ]
        )
    if pair:
        i, j = [H.columns.get_loc(k) for k in pair]
        a = u[:, i] - u[:, j]
        b = v[:, i] - v[:, j]
        add("contrast_all", a)
        add("contrast_released", b)
        add("contrast_change", b - a)


diet = ("Polyphagous", "Monophagous")
for k, p in [
    ("specificity", diet),
    ("broad", (2, 1)),
    ("alt", (2, 1)),
    ("multi", (1, 0)),
    ("migrant", (1, 0)),
    ("winter", ("pupa", "larva")),
    ("months", None),
    ("breadth", None),
]:
    test(k, x.query("breadth>0") if k == "breadth" else x, k, p)
test(
    "strict_multi",
    x[~(x.obligate_univoltine.eq(1) & x.obligate_multivoltine.eq(1))],
    "multi",
    (1, 0),
)
test("resident_habitat", x[x.resident.eq(1) & x.immigrant.isna()], "broad", (2, 1))
test(
    "joint",
    x.dropna(subset=["broad", "specificity"]).assign(
        joint=lambda d: d.specificity + d.broad.astype(str)
    ),
    "joint",
)
for region, d in [
    ("IE", x[x.ire > 0]),
    ("IE_with_zero", x),
    (
        "IE_full",
        c.merge(a[["name", "ireland_10_km_squares_(2000-2016)"]], on="name")
        .rename(columns={"ireland_10_km_squares_(2000-2016)": "ire"})
        .query("ire>0"),
    ),
]:
    test(
        region,
        d.assign(pp=d.ire, release=d.year.le(2025).astype(int)),
        "specificity" if region == "IE" else None,
        diet if region == "IE" else None,
    )
b = pd.read_csv(f + "fin.csv").query("ABUNDANCE>0")
b["site"] = b.SAMPLE_DESC.str.split("_").str[1]
assert b.site.nunique() == 14
for tag, l in [
    ("FI", b),
    ("FI_common", b[b.site.isin(b.groupby("site").YEAR.nunique().loc[lambda v: v >= 20].index)]),
    ("FI_2011_15", b.query("2011<=YEAR<=2015")),
]:
    if not len(l):
        continue
    z = c.merge(
        l.groupby("valid_name").site.nunique().rename("sites"), left_on="name", right_index=True
    )
    z["pp"] = 100 * z.sites / l.site.nunique()
    z["release"] = z.year.le(2025).astype(int)
    print(tag, l.site.nunique(), len(z), len(z[~z.id.isin(x.id)]))
    test(tag, z)
    if tag == "FI":
        z[["id", "name", "genus", "family", "sites", "release", "cat"]].to_csv(
            "fin_matched.csv", index=False
        )
        gb = (
            pd.read_csv(f + "gb_sd.csv.gz")
            .groupby(["scheme", "name"])
            .agg(n=("occ", "count"), q=("rhat", "max"), m=("rhat", "count"))
            .reset_index()
        )
        gb = gb[~gb.name.duplicated(False)].query("n==5 and m==5 and q<=1.1")
        assert c.name.isin(gb.name).sum() == 1717
        test("FI_nonGB", z[~z.name.isin(gb.name)])
        test("FI_nonDToL", z[z.cat != "dtol"])
        test("FI_diet", z.merge(x[["id", "specificity"]], on="id"), "specificity", diet)
        test("FI_hab", z.merge(x[["id", "broad"]], on="id"), "broad", (2, 1))
for i in h:
    test("habitat_" + str(i), x.assign(flag=h[i].astype(int)).query("breadth>0"), "flag", (1, 0))
test("IE_recorded", x[x.ire > 0].assign(pp=lambda d: d.ire))
cols = "estimate low high valid".split()
pd.DataFrame(out, columns=["test", "n", "released", "metric"] + cols).to_csv(
    "effects.csv", index=False
)
pd.DataFrame(groups, columns=["test", "group", "n", "released", "all", "subset"] + cols).to_csv(
    "groups.csv", index=False
)
