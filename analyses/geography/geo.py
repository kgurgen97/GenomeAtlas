from common import *
import json

j = list(map(json.loads, open(D / "country.jsonl")))
assert len(j) == len(set(t["id"] for t in j)) == 606
cc = pd.DataFrame({t["id"]: t["country"] for t in j}).T.fillna(0)
cc.index.name = "id"
f = pd.read_csv(D / "fin_matched.csv").set_index("id")
EU = "AT BE BG CH CZ DE DK EE ES FI FR GR HR HU IT LT LU LV NL NO PL PT RO SE SI SK".split()
cc = cc.reindex(columns=["GB", "IE"] + EU, fill_value=0)
r = []
raw = []
out = []


def calc(d, fields, tag):
    d = d.copy()
    w = weights(d, 9345)
    dt = d.cat.eq("dtol").values

    def gap(m):
        a = w * dt
        b = w * (~dt)
        return div(a @ m, a.sum(1)) - div(b @ m, b.sum(1))

    scores = []
    for field in fields:
        y = d[field].values
        m = (d[field].rank().values - 0.5) / len(d) * 100
        raw.append([tag, field, dt.sum(), (~dt).sum(), y[dt].mean(), y[~dt].mean(), *stat(gap(y))])
        scores.append(m)
        r.append([tag, field, dt.sum(), (~dt).sum(), *stat(gap(m))])
    for k, field in enumerate(fields[1:], 1):
        diff = scores[0] - scores[k]
        r.append([tag, fields[0] + " minus " + field, dt.sum(), (~dt).sum(), *stat(gap(diff))])
        for b in [["year"], ["family", "year"], ["grp", "year"]]:
            if "grp" in b and "grp" not in d:
                continue
            # within-stratum contrast using residualised DToL indicator, fixed original strata weights
            a = d.assign(v=dt.astype(float), y=diff)
            t = a.groupby(b)
            e = (a.v - t.v.transform("mean")).to_numpy()
            u = (a.y - t.y.transform("mean")).to_numpy()
            beta = e @ u / (e @ e)
            score = pd.Series(e * (u - e * beta)).groupby(a.genus.values).sum()
            se = np.linalg.norm(score) / (e @ e)
            out.append(
                [
                    tag,
                    field,
                    "+".join(b),
                    int((e != 0).sum()),
                    beta,
                    beta - 1.96 * se,
                    beta + 1.96 * se,
                ]
            )


for label, t in [("primary", z), ("extended", x)]:
    d = (
        t[t.year.between(2024, 2025) & t.cat.isin(["dtol", "erga"])]
        .copy()
        .join(cc, on="id")
        .join(f[["sites"]], on="id")
    )
    assert d.GB.notna().all()
    d["mainland"] = d[EU].sum(axis=1)
    d["countries"] = (d[EU] > 0).sum(axis=1)
    d["avgRankEU"] = d[EU].rank(pct=True).mean(axis=1)
    calc(d, ["GB", "mainland", "avgRankEU", "countries"], label)
    calc(d, ["natBI", "natEU"], label + "_legacy")
    calc(d, ["atlas", "ire"], label + "_atlas")
    calc(d[d.ire > 0], ["atlas", "ire"], label + "_irish_positive")
    calc(d.dropna(subset=["sites"]), ["pp", "sites"], label + "_paired")
    if label == "primary":
        d[
            [
                "id",
                "name",
                "year",
                "cat",
                "grp",
                "pp",
                "sites",
                "atlas",
                "ire",
                "natBI",
                "natEU",
                "GB",
                "IE",
                *EU,
            ]
        ].to_csv(O / "geography_species.csv", index=False)
        calc(d, ["GB", "IE", *EU], "countries")
        for year in [2024, 2025]:
            calc(d[d.year == year], ["GB", "mainland"], "year" + str(year))
        for fam in [7100, 82593]:
            calc(d[d.family != fam], ["GB", "mainland"], "omit" + str(fam))
        for k in EU:
            calc(d.assign(rest=d.mainland - d[k]), ["GB", "rest"], "drop_" + k)
        # Truncated year-matched sampling frames in both years
        for year in [2024, 2025]:
            u = z[z.year >= year].join(cc, on="id")
            u["mainland"] = u[EU].sum(axis=1)
            for field in ["GB", "mainland", "pp"]:
                u[field] = (u[field].rank() - 0.5) / len(u) * 100
            for k in ["dtol", "erga"]:
                q = u[(u.cat == k) & (u.year == year)]
                print(
                    "risk",
                    year,
                    k,
                    len(u),
                    len(q),
                    q[["GB", "mainland", "pp"]].mean().round(1).to_list(),
                )
for key, arr, cols in [
    ("rank", r, "sample measure DToL ERGA gap low high valid"),
    ("means", raw, "sample measure DToL ERGA meanD meanE gap low high valid"),
    ("adjust", out, "sample reference controls supported difference low high"),
]:
    pd.DataFrame(arr, columns=cols.split()).to_csv(O / ("geo_" + key + ".csv"), index=False)
