from shared import *
import itertools, math

v = pd.read_csv(D / "predictions.csv")
assert np.array_equal(v.id, d.id)
proxies = {
    "forest": bins(v.original),
    "local": bins(d.natBI),
    "excluded": bins(v.no_BI_dataset),
    "oracle": bins(pd.Series(pp)),
}
obs = cand[d.year.values[cand] < 2026]
assert len(obs) == 135
# Exact distributional minimum using optimal cumulative counts
B = 135
target = len(old) + B
C = np.full(B + 1, np.inf)
C[0] = 0
take = []
b = 0
for i, u in enumerate(sn):
    if u in old:
        b += 1
        take.append(np.zeros(B + 1, bool))
    else:
        alt = np.r_[np.inf, C[:-1]]
        take.append(alt < C)
        C = np.minimum(C, alt)
    if i < N - 1:
        C += dx[i] * abs((np.arange(B + 1) + b) / target - (i + 1) / N)
k = B
ix = []
for i in range(N - 1, -1, -1):
    if take[i][k]:
        ix.append(sn[i])
        k -= 1
ix = np.array(ix)
assert k == 0 and abs(metrics(ix)[1] - C[B]) < 1e-8
print("optimal", metrics(ix), flush=True)
bench = []
sols = {}


def add(n, t):
    t = np.array(t)
    assert len(set(t)) == 135 and set(t) <= set(cand)
    bench.append([n, *metrics(t)])
    sols[n] = t


add("exact_W", ix)
add("actual", obs)
for n, q in proxies.items():
    for w in [(0, 1, 0), (1, 1, 1)]:
        for j in range(25):
            add(n + ("_combined" if w[0] else "_only") + "_" + str(j), order(q, w, 781 + j))


# Local exchange. Evaluate true W only for oracle. Other variants use ranks converted to proxy percentiles.
def swap(t, signal):
    t = t.copy()
    steps = 0
    pool = np.argsort(signal)
    grid = np.diff(signal[pool])
    pos = np.argsort(pool)
    while steps < 200:
        ix = np.r_[old, t]
        u = np.setdiff1d(cand, t)
        gap = np.bincount(pos[ix], minlength=N).cumsum()[:-1] / target - cdf
        e = members[:, t].sum(1)
        oldm = members[:, t].astype(int)
        um = members[:, u].astype(int)
        delta = (e == 0) @ um - ((e == 1) @ oldm)[:, None] + (oldm.T * (e == 1)) @ um
        a1 = pos[t, None]
        a2 = pos[u]
        lo = np.minimum(a1, a2)
        hi = np.maximum(a1, a2)

        def shift(s):
            f = np.r_[0, np.cumsum((abs(gap + s / target) - abs(gap)) * grid)]
            return f[hi] - f[lo]

        loss = np.where(a1 < a2, shift(-1), shift(1)) - 0.02 * delta
        loss[codes[t, None] != codes[u]] = np.inf
        i, j = np.unravel_index(loss.argmin(), loss.shape)
        if loss[i, j] > -1e-10:
            break
        t[i] = u[j]
        steps += 1
    return t


for n, sig in [("forest", v.original.values), ("excluded", v.no_BI_dataset.values), ("oracle", pp)]:
    for j in range(25):
        key = n + "_combined_" + str(j)
        add(n + "_swap_" + str(j), swap(sols[key], sig))
pd.DataFrame(bench, columns=["rule", *labels]).to_csv(O / "oracle.csv", index=False)
# Coverage on alternative hierarchies, plus re-optimisation
core = paths("grafted_solution")
base = set().union(*(core[i] for i in c[c.year < 2024].id if i in core))


def mat(sets):
    nodes = set().union(*sets)
    return np.array([[j in t for t in sets] for j in nodes], bool)


taxsets = lambda df: [{("s", r.id), ("g", r.genus), ("f", r.family)} for r in df.itertuples()]
prev = set().union(*taxsets(c[c.year < 2024]))
M = {
    "expanded": members,
    "taxonomy": mat([t - prev for t in taxsets(d)]),
    "core_partial": mat([core.get(i, set()) - base for i in d.id]),
}
print("core", sum(i in core for i in d.id), sum(i in core for i in d.id.values[cand]), flush=True)


def greedy(q, w, seed, m):
    rng = np.random.default_rng(seed)
    A = np.ones(len(cand), bool)
    S = []
    new = m.sum(0)
    seen = np.zeros(len(m), bool)
    X = np.column_stack([G * w[0], np.eye(10)[q] * w[1]])
    Y = np.column_stack([G, np.eye(10)[q]])
    tar = Y.mean(0)
    cnt = Y[old].sum(0)
    for j in range(135):
        sc = (X @ ((228 + j) * tar - cnt) + w[2] * new)[cand]
        sc[~A] = -np.inf
        k = rng.choice(np.flatnonzero(sc > sc.max() - 1e-8))
        u = cand[k]
        S.append(u)
        A[k] = False
        cnt += Y[u]
        ix = m[:, u] & ~seen
        seen |= ix
        new -= m[ix].sum(0)
    return np.array(S)


rows = []


def score(tr, n, w, j, t):
    rows.append([tr, n, *w, j, metrics(t)[1], *[m[:, t].any(1).sum() for m in M.values()]])


for tr, m in M.items():
    for n in ["forest", "local"]:
        for w in itertools.product(range(4), repeat=3):
            if math.gcd(*w) != 1:
                continue
            for j in range(12):
                score(tr, n, w, j, greedy(proxies[n], w, j + 501, m))
    print(tr, flush=True)
score("ref", "actual", (0, 0, 0), 0, obs)
for j in range(500):
    score("ref", "random", (0, 0, 0), j, np.random.default_rng(3001 + j).choice(cand, 135, False))
R = pd.DataFrame(rows, columns=["tree", "proxy", "eco", "rec", "phy", "rep", "W", *M])
R.to_csv(O / "tree_draws.csv.gz", index=False)
H = R.groupby(list(R.columns[:5])).mean().reset_index().drop(columns="rep")
for tr in M:
    H[tr + "_front"] = False
    for key, f in H[H.tree != "ref"].groupby("tree"):
        vals = f[["W", tr]].values
        vals[:, 1] *= -1
        H.loc[f.index, tr + "_front"] = [
            not ((vals <= r).all(1) & (vals < r).any(1)).any() for r in vals
        ]
H.to_csv(O / "trees.csv", index=False)
