from moth import *

out = []
for group in ["genus", "family"]:
    for name, t in [
        ("main", v),
        ("omit7100", v[v.family != 7100]),
        ("omit82593", v[v.family != 82593]),
    ]:
        h = t[t.specificity.isin(["Monophagous", "Polyphagous"])].copy()
        g, n = pd.factorize(h[group])
        n = len(n)
        w = np.vstack([np.ones(n), np.random.default_rng(860).multinomial(n, np.ones(n) / n, 3999)])

        def mean(m):
            return (w @ np.bincount(g, h.occ * m)) / (w @ np.bincount(g, m))

        p = h.specificity.eq("Polyphagous")
        m = h.release
        a, b, c, d = mean(p), mean(~p), mean(p * m), mean((~p) * m)
        for k, q in dict(
            poly_gap=100 * (c - a),
            mono_gap=100 * (d - b),
            absolute_change=100 * (c - d - a + b),
            ratio_full=a / b,
            ratio_released=c / d,
            relative_change_pct=100 * (c / d * b / a - 1),
        ).items():
            out.append([name, group, k, q[0], *np.nanpercentile(q[1:], [2.5, 97.5])])
pd.DataFrame(out, columns="subset cluster metric point lo hi".split()).to_csv(
    "ratios.csv", index=False
)
