import pandas as pd, numpy as np

a = pd.read_csv("years.csv.gz", na_values=["NA"])
m = pd.read_csv("moths.csv").query("specificity in ['Monophagous','Polyphagous']")
a["period"] = 1991 + 5 * ((a.year - 1991) // 5)
h = (
    a.groupby(["name", "period"])
    .agg(v=("occ", "mean"), n=("occ", "count"), r=("rhat", "max"), nr=("rhat", "count"))
    .query("n==5 and nr==5 and r<=1.1")
    .reset_index()
)
common = h.name[h.groupby("name").v.transform("size") == 5]
out = []
for k, z in h.groupby("period"):
    for label, d in [("available", z), ("common", z[z.name.isin(common)])]:
        u = m.merge(d, on="name", validate="1:1")
        f, g = pd.factorize(u.genus)
        n = len(g)
        w = np.vstack([np.ones(n), np.random.default_rng(860).multinomial(n, np.ones(n) / n, 3999)])

        def mean(m):
            return (w @ np.bincount(f, u.v * m)) / (w @ np.bincount(f, m))

        p = u.specificity.eq("Polyphagous")
        e = u.release
        a, b, c, d = mean(p), mean(~p), mean(p * e), mean((~p) * e)
        for key, q in dict(
            delta_pp=100 * (c - d - a + b), relative_change_pct=100 * (c / d * b / a - 1)
        ).items():
            out.append([k, label, len(u), sum(e), key, q[0], *np.percentile(q[1:], [2.5, 97.5])])
r = pd.DataFrame(out, columns="start sample n events metric point lo hi".split())
print(r.query("sample=='common'").round(3))
r.to_csv("periods.csv", index=False)
