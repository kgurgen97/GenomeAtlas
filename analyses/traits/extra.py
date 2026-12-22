from prep import *
from scipy.stats import norm

rng = np.random.default_rng(4878)
B = 9999


def wt(d):
    i, u = pd.factorize(d.genus)
    n = len(u)
    return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), B)])[:, i]


def div(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)


def st(v):
    return [v[0], *np.nanpercentile(v[1:], [2.5, 97.5]), np.isfinite(v[1:]).sum()]


z = x.dropna(subset=["specificity"])
r = z.release.to_numpy()
y = z.pp.to_numpy()
assert np.allclose(y / 100, pd.read_csv(f + "gb_sd.csv.gz").groupby("name").occ.mean().loc[z.name])
H = pd.get_dummies(z.specificity, dtype=float).to_numpy()
W = wt(z)


def metrics(w, v):
    def calc(a):
        cnt = a @ H
        av = div((a * v) @ H, cnt)
        return (a * v).sum(1) / a.sum(1), av[:, -1] - av[:, 0], cnt / cnt.sum(1)[:, None], av

    u, c, p, m = calc(w)
    a, b, _, q = calc(w * r)
    return dict(
        target=u,
        released=a,
        gap=a - u,
        standardised_gap=(p * (q - m)).sum(1),
        diet_change=b - c,
        ratio_change_pct=100 * ((q[:, -1] / q[:, 0]) / (m[:, -1] / m[:, 0]) - 1),
    )


res = []
eq = []
for scenario, sd in [("fixed", None), ("independent", "sdmin"), ("correlated", "sdmax")]:
    if sd:
        mu = y / 100
        s = z[sd].to_numpy()
        k = mu * (1 - mu) / np.maximum(s * s, 1e-14) - 1
        assert (k > 0).all()
        v = np.vstack([y, 100 * rng.beta(mu * k, (1 - mu) * k, (B, len(z)))])
        for key, val in metrics(np.ones_like(W), v).items():
            res.append([scenario, "measurement", key, *st(val)])
    else:
        v = y
    for key, val in metrics(W, v).items():
        res.append([scenario, "joint", key, *st(val)])
        if key == "diet_change":
            se = np.std(val[1:], ddof=1)
            a = val[0]
            lo, hi = a + norm.ppf([0.05, 0.95]) * se
            for delta in [2, 3, 5]:
                p1 = norm.sf((a + delta) / se)
                p2 = norm.cdf((a - delta) / se)
                eq.append(
                    [
                        scenario,
                        delta,
                        a,
                        se,
                        lo,
                        hi,
                        p1,
                        p2,
                        max(p1, p2),
                        *np.percentile(val[1:], [5, 95]),
                    ]
                )
cols = "estimate low high valid".split()
pd.DataFrame(res, columns=["scenario", "variation", "metric"] + cols).to_csv(
    "uncertainty.csv", index=False
)
pd.DataFrame(
    eq,
    columns="scenario margin estimate se lo90 hi90 p_lower p_upper p_TOST percentile5 percentile95".split(),
).to_csv("tost.csv", index=False)
d = z[z.year.between(2024, 2025) & z.cat.isin(["dtol", "erga"])]
w = wt(d)
u = d.pp.to_numpy()
A = pd.get_dummies(d.specificity, dtype=float).to_numpy()


def components(k):
    t = w * d.cat.eq(k).to_numpy()
    n = t.sum(1)
    return div(t @ u, n), div(t @ A, n[:, None]), div(t @ (A * u[:, None]), n[:, None])


a, b, c1 = components("dtol")
e, g, j = components("erga")
rows = []
for p in [0, 0.25, 0.5, 96 / 142, 0.75, 1]:
    m = p * a + (1 - p) * e
    v = div(p * c1 + (1 - p) * j, p * b + (1 - p) * g)
    if p == 1:
        v = div(c1, b)
    if p == 0:
        v = div(j, g)
    for key, val in [("occupancy", m), ("diet_contrast", v[:, -1] - v[:, 0])]:
        rows.append([p, key, *st(val)])
pd.DataFrame(rows, columns=["DToL_share", "metric"] + cols).to_csv("mix.csv", index=False)
