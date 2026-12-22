"""Compare country rankings across alternative subsets of records."""

from common import *
import json

cc = pd.DataFrame(
    {j["id"]: j["country"] for j in map(json.loads, open(D / "country.jsonl"))}
).T.fillna(0)
eu = "AT BE BG CH CZ DE DK EE ES FI FR GR HR HU IT LT LU LV NL NO PL PT RO SE SI SK".split()
cc["EU26"] = cc[eu].sum(axis=1)
f = pd.read_csv(D / "fin_matched.csv").set_index("id")
u = z.join(cc[["GB", "EU26"]], on="id").join(f[["sites"]], on="id")
assert len(u) == 565 and u.release.sum() == 364
rows = []
for year in [2018, 2024]:
    for tag, first, second in [
        ("GBIF", "GB", "EU26"),
        ("atlas", "atlas", "ire"),
        ("FI", "pp", "sites"),
        ("prior_datasets", "natBI", "natEU"),
    ]:
        d = u[u.year >= year].dropna(subset=[first, second])
        sel = d.release.eq(1).to_numpy()
        w = weights(d, 47281, n=4999)
        a = w[:, sel]
        b = w[:, ~sel]

        def rank_excess(k):
            v = d[k].to_numpy()
            # mean midrank of released minus mean midrank of all species, scaled by 100/N
            pair = np.sign(v[sel, None] - v[None, ~sel])
            return 50 * ((a @ pair) * b).sum(1) / (a.sum(1) * w.sum(1))

        i, j = rank_excess(first), rank_excess(second)
        for k, h in [(first, i), (second, j), ("paired_difference", i - j)]:
            rows.append([year, tag, len(d), sel.sum(), k, *stat(h)])
t = pd.DataFrame(rows, columns="start source n released variable excess lo hi valid".split())
print(t.round(2).to_string(index=False))
t.to_csv("audit_geo.csv", index=False)
