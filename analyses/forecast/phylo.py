from Bio import Phylo
import gzip, numpy as np, pandas as pd
from collections import defaultdict

d = pd.read_csv("cohort.csv.gz").query("cl==50557").set_index("id")
res = []


def test(label, paths, lengths, B):
    # fixed tree. Count marginal branches beyond the pre-2018 archive
    ids = list(paths)
    h = d.loc[ids]
    before = h.year.lt(2018).values
    y = h.year.between(2018, 2025).values
    seen = set().union(*(paths[i] for i, b in zip(ids, before) if b))
    nodes = set().union(*paths.values()) - seen
    index = {v: k + 1 for k, v in enumerate(sorted(nodes))}
    weights = np.array([0] + [lengths.get(i, 1.0) for i in sorted(nodes)])
    mat = np.zeros((len(ids), max(map(len, paths.values()))), dtype=np.int32)
    for j, i in enumerate(ids):
        p = paths[i]
        mat[j, : len(p)] = [index.get(v, 0) for v in p]

    def score(ix):
        return weights[np.unique(mat[ix])].sum()

    obs = score(y)
    for key in (
        ["random", "family"] if label.startswith("butterflies") else ["random", "order", "family"]
    ):
        rng = np.random.default_rng(205)
        group = h[key].values if key != "random" else np.zeros(len(y))
        pools = [
            (np.where((group == k) & ~before)[0], np.count_nonzero((group == k) & y))
            for k in np.unique(group[y])
        ]
        sim = np.array(
            [
                score(np.concatenate([rng.choice(p, n, replace=False) for p, n in pools]))
                for _ in range(B)
            ]
        )
        np.savetxt(label + "_" + key + ".sim", sim)
        row = [
            label,
            key,
            len(ids),
            before.sum(),
            y.sum(),
            sum(lengths.get(v, 1.0) for v in seen),
            weights.sum(),
            obs,
            sim.mean(),
            *np.percentile(sim, [2.5, 97.5]),
            obs / sim.mean(),
            (1 + (sim <= obs).sum()) / (1 + B),
            (1 + (sim >= obs).sum()) / (1 + B),
            B,
        ]
        print(row, flush=True)
        res.append(row)
        pd.DataFrame(
            res,
            columns="tree null mapped prior added prior_PD available_PD gain null_mean lo hi ratio lower_tail upper_tail B".split(),
        ).to_csv("phylo.csv", index=False)


t = Phylo.read("butterfly.nwk", "newick")
names = d[~d.name.duplicated(False)].reset_index().set_index("name").id
nodes = {n: i for i, n in enumerate(t.find_clades())}
paths = {}
w = {i: n.branch_length or 0 for n, i in nodes.items()}
assert sum(v < 0 for v in w.values()) == 2
for tip in t.get_terminals():
    name = tip.name.replace("_", " ")
    if name in names:
        i = names[name]
        assert i not in paths
        paths[i] = [nodes[n] for n in t.get_path(tip)]
print(
    len(t.get_terminals()), min(t.depths()[n] for n in t.get_terminals()), max(t.depths().values())
)
test("butterflies", {**paths}, {i: max(0, v) for i, v in w.items()}, 4999)
test("butterflies_raw", paths, w, 4999)
for f in ["grafted_solution", "labelled_supertree"]:
    paths = {}
    child = defaultdict(set)
    for l in gzip.open(f + ".gz", "rt"):
        i, *p = map(int, l.split())
        paths[i] = p
        for x, z in zip(p, p[1:]):
            child[x].add(z)
    # exclude species mapping to ancestors of other matched taxa, collapse unary nodes
    paths = {
        i: [v for v in p[1:] if len(child[v]) != 1] for i, p in paths.items() if not child[p[-1]]
    }
    root = next(iter(paths.values()))[0]
    if all(p[0] == root for p in paths.values()):
        paths = {i: p[1:] for i, p in paths.items()}
    test(f, paths, {}, 1999)
