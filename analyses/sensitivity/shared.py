from common import *
from scipy.stats import wasserstein_distance, ks_2samp

p = paths("labelled_supertree")
d = z[z.id.isin(p)].copy().sort_values("id").reset_index(drop=True)
d["fold"] = d.family.where(d.family.isin([7100, 82593]), 0)
old = np.flatnonzero(d.year < 2024)
cand = np.flatnonzero(d.year >= 2024)
assert (len(old), len(cand)) == (227, 336)
prior = set().union(*(p[i] for i in c[c.year < 2024].id if i in p))
pa = [p[i] - prior for i in d.id]
node = {e: j for j, e in enumerate(sorted(set().union(*pa)))}
members = np.zeros((len(node), len(d)), bool)
for i, s in enumerate(pa):
    for e in s:
        members[node[e], i] = True
inc = [np.where(members[:, j])[0] for j in range(len(d))]
pp = d.pp.values
low = pp <= np.quantile(pp, 0.1)
G = pd.get_dummies(d.grp, dtype=float).values
codes = G.argmax(1)
tax = pd.factorize(d.family)[0]
N = len(d)
sn = np.argsort(pp)
rank = np.argsort(sn)
sorted_y = pp[sn]
dx = np.diff(sorted_y)
cdf = np.arange(1, N) / N


def bins(v):
    return pd.qcut(pd.Series(v).rank(), 10, labels=False, duplicates="drop").values.astype(int)


def order(q, wt, seed):
    rng = np.random.default_rng(seed)
    f = tax if wt == "taxonomy" else codes
    a, b, h = (1, 0, 0) if wt == "taxonomy" else wt
    blocks = []
    for vec, fac in [(f, a), (q, b)]:
        if fac:
            target = np.bincount(vec) / N
            cnt = np.bincount(vec[old], minlength=len(target))
            blocks.append((vec, fac, target, cnt))
    new = members.sum(0)
    seen = np.zeros(len(node), bool)
    available = np.zeros(N, bool)
    available[cand] = True
    sel = []
    for step in range(135):
        sc = h * new.astype(float)
        for vec, fac, target, cnt in blocks:
            sc += fac * ((len(old) + step + 1) * target - cnt)[vec]
        sc[~available] = -np.inf
        ties = np.flatnonzero(sc > sc.max() - 1e-8)
        u = ties[rng.integers(len(ties))]
        sel.append(u)
        available[u] = False
        if h:
            j = inc[u]
            j = j[~seen[j]]
            if len(j):
                new -= members[j].sum(0)
                seen[j] = True
        for vec, fac, target, cnt in blocks:
            cnt[vec[u]] += 1
    return np.array(sel)


def metrics(t):
    ix = np.r_[old, t]
    counts = np.bincount(rank[ix], minlength=N)
    ds = abs(counts.cumsum()[:-1] / len(ix) - cdf)
    y = sorted_y[counts > 0]
    qq = np.quantile(y, [0.1, 0.25, 0.5]) - reference
    return [
        len(t),
        float(ds @ dx),
        ds[dx > 0].max(),
        *abs(qq),
        low[ix].sum() / low.sum(),
        members[:, t].any(axis=1).sum(),
        np.abs(G[ix].mean(0) - G.mean(0)).sum() / 2,
        y.mean() - pp.mean(),
    ]


reference = np.quantile(pp, [0.1, 0.25, 0.5])
labels = "added W KS q10_err q25_err median_err coverage edges TV mean_gap".split()


def pay(seq, mult, rare):
    left = 135
    ix = []
    for u in seq:
        cost = mult if rare[u] else 1
        if cost <= left:
            ix.append(u)
            left -= cost
        if not left:
            break
    return np.array(ix, int), 135 - left
