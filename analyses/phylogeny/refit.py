from common6 import *
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression

z = pd.read_csv("trends.csv", encoding="latin1").rename(
    columns={"Group": "scheme", "Species": "name", "Mean_growth_rate": "growth"}
)
x = (
    x.merge(z[["scheme", "name", "growth", "N_Years"]], validate="1:1")
    .dropna(subset=["growth"])
    .reset_index(drop=True)
)
print(len(x), x.growth.describe())
x["logocc"] = np.log2(x.occ)
x["decline"] = x.growth.lt(0)
X = pd.concat(
    [
        x[["natBI", "natRest", "natEU", "pub", "common", "synonyms", "alt"]],
        pd.get_dummies(x.scheme, dtype=float),
    ],
    axis=1,
)
X = X.astype(float).values
fam, levels = pd.factorize(x.family)
O = x.occ.values
D = x.decline.values
I = np.arange(len(x))
A = x.release.values
H = x.chrday.eq(True).values.astype(int)
cols = [
    "target",
    "raw",
    "ipw",
    "rawdiff",
    "diff",
    "improvement",
    "ess",
    "negativeDiff",
    "negativeWeightedDiff",
]


def run(ix, y, save=False):
    p = cross_val_predict(
        LogisticRegression(max_iter=500),
        X[ix],
        y[ix],
        groups=x.family.values[ix],
        cv=GroupKFold(5),
        method="predict_proba",
    )[:, 1]
    w = y[ix] / p.clip(0.05, 0.95)
    m = y[ix]

    def values(o):
        v = o[ix]
        return np.array([v.mean(), np.average(v, weights=m), np.average(v, weights=w)])

    if save:
        bal = []
        for j, k in enumerate(
            ["natBI", "natRest", "natEU", "pub", "common", "synonyms", "alt"]
            + list(pd.get_dummies(x.scheme).columns)
        ):
            a, b, c = values(X[:, j])
            s = X[:, j].std()
            bal.append([k, a, b, c, (b - a) / s, (c - a) / s])
        pd.DataFrame(bal, columns="term target raw weighted std_before std_after".split()).to_csv(
            "refit_balance.csv", index=False
        )
    a, b, c = values(O)
    e, f, g = values(D)
    return [a, b, c, b - a, c - a, abs(b - a) - abs(c - a), sum(w) ** 2 / (w @ w), f - e, g - e]


pd.DataFrame([run(I, A, True), run(I, H)], index=["any", "chromosome"], columns=cols).to_csv(
    "refit_ipw.csv"
)
rng = np.random.default_rng(8)
out = []
for i in range(2000):
    mult = rng.multinomial(len(levels), np.ones(len(levels)) / len(levels))
    out.append(run(np.repeat(I, mult[fam]), A))
    if (i + 1) % 100 == 0:
        f = pd.DataFrame(out, columns=cols)
        f.to_csv("refit_boot.csv", index=False)
        print(i + 1, flush=True)
f.quantile([0.025, 0.5, 0.975]).to_csv("refit_intervals.csv")
