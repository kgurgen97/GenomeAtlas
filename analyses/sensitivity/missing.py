from shared import *

miss = (~x.id.isin(z.id)).values
w = weights(x, 1079, 9999)
rows = []
for field in ["pp", "release", "pub", "natBI", "natEU", "natRest"]:
    y = x[field].values

    def avg(k):
        return (w @ (y * k)) / (w @ k)

    a1 = avg(miss)
    a2 = avg(~miss)
    rows.append([field, a1[0], a2[0], np.median(y[miss]), np.median(y[~miss]), *stat(a1 - a2)])
pd.DataFrame(
    rows, columns="variable missing complete med_missing med_complete diff lo hi valid".split()
).to_csv(O / "missing.csv", index=False)
for u in [x, z, x.loc[miss]]:
    print(len(u), u.release.sum(), u.pp.mean(), u.pp[u.release == 1].mean() - u.pp.mean())
print(pd.read_csv(O / "missing.csv").round(3).to_string(index=False))
for r in range(6):
    t = np.random.default_rng(r).choice(cand, 135, replace=False)
    ix = np.r_[old, t]
    m = metrics(t)
    assert np.isclose(m[1], wasserstein_distance(pp, pp[ix])) and np.isclose(
        m[2], ks_2samp(pp, pp[ix]).statistic
    )
