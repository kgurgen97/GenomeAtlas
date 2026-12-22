from common6 import *
from scipy.stats import spearmanr

out = []


def run(src, rank="family"):
    t = pd.read_csv(src + ".csv.gz")
    q = t.groupby("name").node.apply(list).to_dict()
    w = t.groupby("node").length.first()
    assert (w >= 0).all()
    r = D[~D.name.duplicated(False) & D.name.isin(q)].copy()
    order = 7399 if src in ["bee", "ants"] else 6961
    r = r[r.order == order]
    seen = set().union(*(q[i] for i in r[r.year < 2018].name))
    for label, df in [("world", r[r.year >= 2018]), ("GB", x[x.name.isin(q) & x.order.eq(order)])]:
        a = df.reset_index(drop=True)
        y = a.year.le(2025).to_numpy()
        if not sum(y):
            continue
        mat = np.zeros((len(a), max(map(len, q.values()))), int)
        for i, n in enumerate(a.name):
            p = list(set(q[n]) - seen)
            mat[i, : len(p)] = p
        weights = np.zeros(w.index.max() + 1)
        weights[w.index] = w

        def score(i):
            return weights[np.unique(mat[i])].sum()

        obs = score(y)
        rng = np.random.default_rng(932)
        sel = []
        free = 0
        for _, d in a.groupby(rank):
            ix = d.index.to_numpy()
            k = sum(y[ix])
            n = len(ix)
            if k == 0:
                continue
            if n == k:
                sel.append(np.broadcast_to(ix, (9999, k)))
            else:
                free += k
                sel.append(ix[np.argpartition(rng.random((9999, n)), k - 1, axis=1)[:, :k]])
        ix = np.hstack(sel)
        sim = np.array([score(i) for i in ix])
        occ = [np.nan] * 5
        if label == "GB":
            v = 100 * a.occ.values
            z = v[ix].mean(axis=1)
            occ = [
                v[y].mean(),
                z.mean(),
                *np.percentile(z, [2.5, 97.5]),
                (1 + (z >= v[y].mean()).sum()) / 10000,
            ]
        out.append(
            [
                src,
                label,
                rank,
                len(seen),
                len(a),
                sum(y),
                free,
                obs,
                sim.mean(),
                100 * (obs / sim.mean() - 1),
                *np.percentile(sim, [2.5, 97.5]),
                min(1, 2 * (1 + min(sum(sim >= obs), sum(sim <= obs))) / 10000),
                *occ,
            ]
        )


for src in ["bee", "odonata", "odonata2", "ants"]:
    for r in ["family", "genus"]:
        run(src, r)
z = pd.DataFrame(
    out,
    columns="tree sample match prior_edges eligible releases free gain expected pct low high p occ occ_expected occ_low occ_high p_upper".split(),
)
print(z.round(4).to_string(index=False))
z.to_csv("independent.csv", index=False)
