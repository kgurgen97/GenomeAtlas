from common import *
from scipy.optimize import minimize_scalar

W = weights(z)
R = z.release.values
P = z.pp.values


def q(v, w, p):
    i = np.argsort(v)
    v = v[i]
    w = w[:, i]
    return v[(np.cumsum(w, axis=1) < (p * w.sum(1))[:, None]).sum(1)]


out = []
for p in [0.05, 0.1, 0.25, 0.5, 0.75, 0.9]:
    a0 = q(P, W, p)
    b = q(P, W * R, p)
    low = P <= np.quantile(P, p)
    u = div(W @ (low * R), W @ low)
    v = div(W @ (~low * R), W @ ~low)
    out.append(
        [p, a0[0], b[0], *stat(b - a0), low.sum(), R[low].sum(), u[0], v[0], *stat(div(u, v))]
    )
pd.DataFrame(
    out,
    columns="quantile all released delta lo hi valid n_bottom released_bottom rate_bottom rate_rest RR RR_low RR_high validRR".split(),
).to_csv(O / "quantiles.csv", index=False)
rows = []
for name, d in z.groupby("grp"):
    l = d.pp <= d.pp.quantile(0.25)
    rows.append(
        [name, len(d), l.sum(), d.release[l].sum(), d.release[l].mean(), d.release[~l].mean()]
    )
pd.DataFrame(
    rows, columns="group n bottom_n bottom_released bottom_rate other_rate".split()
).to_csv(O / "tails.csv", index=False)
reg = []
res = []
for field in ["breadth", "fine"]:
    for bins in [2, 3, 4]:
        k = z[field].clip(upper=bins).astype(str) + z.specificity
        H = pd.get_dummies(k, dtype=float).values
        cnt = W @ H
        nr = (W * R) @ H
        gap = np.sum(
            (cnt / W.sum(1)[:, None]) * div((W * (R * P)) @ H, nr), axis=1
        ) - W @ P / W.sum(1)
        res.append([field, bins, len(k.unique()), nr[0].min(), *stat(gap)])
    t = z[z.specificity.isin(["Monophagous", "Polyphagous"])].copy()
    t["hab"] = t[field] - 1
    t["interaction"] = t.hab * t.poly
    for y in ["pp", "release"]:
        reg += regress(t, ["poly", "hab", "interaction"], y, field + "_" + y)
    r = t.groupby(["poly", t[field].clip(upper=2)]).release.agg(["sum", "size", "mean"])
    r.to_csv(O / (field + "_cells.csv"))
pd.DataFrame(res, columns="metric topcode groups min_selected gap lo hi valid".split()).to_csv(
    O / "habitat.csv", index=False
)
pd.DataFrame(reg, columns="model n term est low high".split()).to_csv(
    O / "interactions.csv", index=False
)
out = []
for tree in ["grafted_solution", "labelled_supertree"]:
    p = paths(tree)
    d = z[z.id.isin(p)].copy()
    nodes = set.intersection(*(p[i] for i in d.id))
    M = pd.DataFrame([{k: 1 for k in p[i] - nodes} for i in d.id]).fillna(0).values
    K = M @ M.T
    sc = np.sqrt(K.diagonal())
    K = K / sc[:, None] / sc[None, :]
    lam, U = np.linalg.eigh(K)
    lam = np.maximum(lam, 0)
    for cov in ["groups", "groups_family", "fine"]:
        cat = pd.get_dummies(
            d.grp if cov != "fine" else d.specificity, drop_first=True, dtype=float
        ).values
        X = np.column_stack([np.ones(len(d)), d.release, cat])
        if cov == "fine":
            X = np.column_stack([X, d.fine])
        if cov == "groups_family":
            X = np.column_stack([X, pd.get_dummies(d.family, drop_first=True, dtype=float)])
        Y = d.pp.values
        A = U.T @ X
        b = U.T @ Y
        df = len(d) - X.shape[1]
        assert np.linalg.matrix_rank(A) == A.shape[1]

        def fit(l, show=False):
            v = 1 - l + l * lam
            S = A.T @ (A / v[:, None])
            I = np.linalg.inv(S)
            coef = I @ (A.T @ (b / v))
            s2 = np.sum((b - A @ coef) ** 2 / v) / df
            if not show:
                return df * np.log(s2) + np.log(v).sum() + np.linalg.slogdet(S)[1]
            delta = coef[1]
            se = np.sqrt(s2 * I[1, 1])
            return [l, delta, delta - 1.96 * se, delta + 1.96 * se]

        opt = minimize_scalar(fit, bounds=(0, 0.99999), method="bounded").x
        for mode, l in [("OLS", 0), ("REML", opt), ("fixed", 0.99999)]:
            out.append([tree, len(d), d.release.sum(), cov, mode, *fit(l, True)])
pd.DataFrame(out, columns="tree n released controls fit lambda delta low high".split()).to_csv(
    O / "phylo.csv", index=False
)
