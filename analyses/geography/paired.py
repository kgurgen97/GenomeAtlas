from common import *

v = pd.read_csv(O / "geography_species.csv").merge(z[["id", "genus"]], on="id")
countries = list(v.columns[v.columns.get_loc("IE") + 1 : -1])
assert len(countries) == 26
v["EU26"] = v[countries].sum(axis=1)
rows = []
for region, field1, field2 in [
    ("GBIF", "GB", "EU26"),
    ("atlas", "atlas", "ire"),
    ("Finland", "pp", "sites"),
    ("legacy", "natBI", "natEU"),
]:
    d = v.dropna(subset=[field1, field2])
    w = weights(d, seed=829, n=9999)
    dt = d.cat.eq("dtol").values

    def gap(k):
        a = d[k].to_numpy()
        m = np.sign(a[dt, None] - a[None, ~dt])
        u = w[:, dt]
        t = w[:, ~dt]
        return 50 * div(((u @ m) * t).sum(1), u.sum(1) * t.sum(1))

    g1 = gap(field1)
    g2 = gap(field2)
    for label, val in [(field1, g1), (field2, g2), ("difference", g1 - g2)]:
        rows.append([region, label, len(d), *stat(val)])
pd.DataFrame(rows, columns="test measure n gap lo hi valid".split()).to_csv(
    O / "rerank.csv", index=False
)
