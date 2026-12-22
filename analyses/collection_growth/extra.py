from shared import *
from scipy.stats import hypergeom

u = pd.read_csv(O / "inclusion.csv").query("residentGB").copy()
u["q"] = pd.qcut(u.atlas, 4, labels=False) + 1
u = u.merge(c[c.year >= 2018][["name", "year"]], how="left", validate="1:1")
u["archive"] = u.year.le(2025)
u.groupby("q")[["name", "ncbi", "match606", "study", "released", "archive"]].agg(
    {"name": "size", **{k: "sum" for k in ["ncbi", "match606", "study", "released", "archive"]}}
).to_csv(O / "funnel.csv")
print(pd.read_csv(O / "funnel.csv"))
print(pd.crosstab(u.study, u.archive))
# conditional follow-up under random additions from the remaining pool
t = z.year.values
y = z.pp.values
low = y <= np.quantile(y, 0.1)
rng = np.random.default_rng(111)
rows = []
for yr in [2021, 2023, 2024]:
    ix = t <= yr
    rem = np.where(~ix)[0]
    k = (t <= 2025).sum() - ix.sum()
    for strat in ["simple", "family", "ecology"]:
        g = (
            np.zeros(len(t))
            if strat == "simple"
            else z["family" if strat == "family" else "grp"].values
        )
        pools = [rem[g[rem] == j] for j in np.unique(g[rem])]
        samples = np.column_stack(
            [
                pool[rng.random((4999, len(pool))).argsort(axis=1)[:, : sum(t[pool] <= 2025)]]
                for pool in pools
            ]
        )
        assert samples.shape == (4999, k)
        allidx = np.column_stack([np.tile(np.flatnonzero(ix), (4999, 1)), samples])
        sn = np.argsort(y)
        pos = np.argsort(sn)
        cnt = np.zeros((5000, len(y)))
        cnt[0, t <= 2025] = 1
        cnt[np.arange(1, 5000)[:, None], allidx] = 1
        vals = abs(
            cnt[:, sn].cumsum(1)[:, :-1] / allidx.shape[1] - np.arange(1, len(y)) / len(y)
        ) @ np.diff(y[sn])
        for lab, b in [("W", vals), ("bottom", cnt @ low)]:
            rows.append(
                [
                    yr,
                    strat,
                    lab,
                    b[0],
                    b[1:].mean(),
                    *np.quantile(b[1:], [0.025, 0.975]),
                    (1 + sum(b[1:] >= b[0] if lab == "W" else b[1:] <= b[0])) / 5000,
                ]
            )
pd.DataFrame(rows, columns="baseline rule metric observed mean lo hi p_one".split()).to_csv(
    O / "growth.csv", index=False
)
# Within-year programme comparisons preserving annual denominators
w = weights(z, 512, 4999)
R = []
for year in [2024, 2025, 0]:
    mask = t == year if year else (t >= 2024) & (t <= 2025)

    def avg(b):
        return div(w @ (b * y), w @ b)

    a1 = mask & z.cat.eq("dtol").values
    a2 = mask & z.cat.eq("erga").values
    R.append([year, a1.sum(), a2.sum(), *stat(avg(a1) - avg(a2))])
pd.DataFrame(R, columns="year dtol erga delta lo hi reps".split()).to_csv(
    O / "programme.csv", index=False
)
v = pd.read_csv(O / "oracle.csv")
v.groupby(v.rule.str.replace(r"_\d+$", "", regex=True)).mean(numeric_only=True).to_csv(
    O / "oracle_summary.csv"
)
r = pd.read_csv(O / "trees.csv")
for name in ["expanded", "taxonomy", "core_partial"]:
    s = r[r.tree == name]
    print(name, len(s), len(s[s[name + "_front"]].drop_duplicates(["W", name])))
print(pd.read_csv(O / "growth.csv").query("baseline==2023"))
print(pd.read_csv(O / "programme.csv"))
