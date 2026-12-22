from moth import *

v = v.merge(pd.read_csv("weights.csv")[["id", "weight"]], on="id")
v["wing"] = (v.forewing_minimum + v.forewing_maximum) / 10
v["diet"] = v.specificity.map({"Monophagous": 0, "Polyphagous": 1})
v["hosts"] = np.log2(v.number_hostplants)
v["broad"] = v.specificity.map(
    {"Monophagous": 0, "Polyphagous": 1, "Oligophagous (Genus)": 0, "Oligophagous (Family)": 0}
)
v["pp"] = v.occ * 100
v.groupby("specificity").agg(
    n=("id", "size"), releases=("release", "sum"), occ=("pp", "mean")
).join(v[v.release == 1].groupby("specificity").pp.mean().rename("occ_release")).to_csv(
    "groups.csv"
)
v[
    [
        "id",
        "name",
        "family",
        "genus",
        "release",
        "dtol",
        "specificity",
        "wing",
        "hosts",
        "pp",
        "weight",
    ]
].to_csv("moths.csv", index=False)
out = []


def run(t, trait, scope="raw", unit="genus", B=3999):
    a = t.dropna(subset=[trait]).reset_index(drop=True)
    x = a[trait].values
    y = a.pp.values
    g = pd.factorize(a[unit])[0]
    n = g.max() + 1
    m = a.release.values
    w = a.weight.values
    rng = np.random.default_rng(860)
    b = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=B)])

    def slope(s):
        z = np.array([s, s * x, s * y, s * x * x, s * x * y]).T
        if scope == "within_family":
            # Family-specific sufficient statistics, multiplicities by genus
            num = den = 0
            for _, d in a.groupby("family"):
                ix = d.index
                if len(ix) < 2:
                    continue
                W, X, Y, XX, XY = (b[:, g[ix]] @ z[ix]).T
                num += XY - X * Y / W.clip(1e-10)
                den += XX - X * X / W.clip(1e-10)
        else:
            W, X, Y, XX, XY = (b @ np.array([np.bincount(g, t) for t in z.T]).T).T
            num = XY - X * Y / W
            den = XX - X * X / W
        return np.divide(num, den, out=np.full(len(num), np.nan), where=den > 1e-8)

    f = slope(np.ones(len(a)))
    r = slope(m)
    i = slope(w)
    for name, q in zip(
        ["all", "released", "difference", "weighted", "weighted_difference"],
        [f, r, r - f, i, i - f],
    ):
        out.append(
            [
                trait,
                scope,
                unit,
                len(a),
                sum(m),
                n,
                name,
                q[0],
                *np.nanpercentile(q[1:], [2.5, 97.5]),
                np.isfinite(q[1:]).sum(),
            ]
        )


for tr in ["diet", "wing", "broad", "hosts"]:
    run(v, tr)
    run(v, tr, "within_family")
    for fam in v.family.value_counts().index[:2]:
        run(v[v.family != fam], tr, "omit_" + str(fam))
    run(v[~v.dtol], tr, "exclude_DToL")
run(v, "diet", unit="family")
r = pd.DataFrame(
    out, columns="trait scope cluster n events clusters estimate value lo hi finite".split()
)
r.to_csv("ecology.csv", index=False)
print(
    r.query("scope=='raw' or (trait=='diet' and estimate=='difference')")
    .round(3)
    .to_string(index=False)
)
