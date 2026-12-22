from common6 import *

t = pd.read_csv("dated.csv.gz")
w = t.set_index("node").length.groupby(level=0).first()
r = D[~D.name.duplicated(False) & D.name.isin(t.name)].copy()
t = t[t.name.isin(r.name)]
p = t.groupby("name").node.apply(list).to_dict()


def test(label, r):
    seen = set().union(*(p[n] for n in r[r.year < 2018].name))
    a = r[r.year >= 2018].reset_index(drop=True)
    y = a.year.le(2025)
    mat = np.zeros((len(a), t.groupby("name").size().max()), int)
    for i, n in enumerate(a.name):
        v = list(set(p[n]) - seen)
        mat[i, : len(v)] = v
    weights = np.zeros(w.index.max() + 1)
    weights[w.index] = w

    def score(ix):
        return weights[np.unique(mat[ix])].sum()

    obs = score(y)
    for key in ["none", "family", "genus"]:
        rng = np.random.default_rng(37)
        groups = [a.index] if key == "none" else list(a.groupby(key).groups.values())
        pools = [(g.values, int(y[g].sum())) for g in groups if y[g].any()]
        sim = np.zeros(4999)
        idx = []
        for pool, k in pools:
            if len(pool) == k:
                idx.append(np.broadcast_to(pool, (4999, k)))
            else:
                idx.append(
                    pool[np.argpartition(rng.random((4999, len(pool))), k - 1, axis=1)[:, :k]]
                )
        for i, j in enumerate(np.hstack(idx)):
            sim[i] = score(j)
        out.append(
            [
                label,
                key,
                len(r),
                len(seen),
                sum(r.year < 2018),
                sum(y),
                obs,
                sim.mean(),
                *np.quantile(sim, [0.025, 0.975]),
                (obs / sim.mean() - 1) * 100,
                ((sim <= obs).sum() + 1) / 5000,
                ((sim >= obs).sum() + 1) / 5000,
            ]
        )


out = []
test("all", r)
from Bio import Phylo

old = {n.name.replace("_", " ") for n in Phylo.read("butterfly.nwk", "newick").get_terminals()}
test("outside_previous_tree", r[~r.name.isin(old)])
df = pd.DataFrame(
    out,
    columns="sample match mapped old_edges prior events gain expected lo hi pct pLow pHigh".split(),
)
df.to_csv("dated.csv", index=False)
print(df.round(3).to_string(index=False))
