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
p = cross_val_predict(
    LogisticRegression(max_iter=500),
    X,
    x.release,
    groups=x.family,
    cv=GroupKFold(5),
    method="predict_proba",
)[:, 1]
w = x.release.values / p.clip(0.05, 0.95)


def calc(w):
    w = w / w.sum()
    a = x.logocc.values
    b = x.growth.values
    return np.array(
        [w @ x.occ, w @ x.decline, w @ b, w @ ((a - w @ a) * (b - w @ b)) / (w @ (a - w @ a) ** 2)]
    )


weights = [np.ones(len(x)), x.release.values, w, x.release.values / p.clip(0.02, 0.98)]
rows = []
group, f = pd.factorize(x.family)
r = np.random.default_rng(8)
for name, u in zip(["all", "released", "IPW05", "IPW02"], weights):
    rows.append([name, u.sum() ** 2 / (u @ u), *calc(u)])
out = pd.DataFrame(rows, columns="sample ess occ negative growth slope".split())
out.to_csv("impact.csv", index=False)
print(out)
draws = []
for i in range(2000):
    v = r.multinomial(len(f), np.ones(len(f)) / len(f))[group]
    draws.append([calc(u * v) - calc(v) for u in weights[1:3]])
s = np.array(draws)
pd.DataFrame(
    np.quantile(s, [0.025, 0.975], axis=0).reshape(4, -1),
    index=["raw_low", "IPW_low", "raw_high", "IPW_high"],
    columns=out.columns[2:],
).to_csv("impact_diff.csv")
pd.DataFrame(
    {"id": x.id, "occ": x.occ, "release": x.release, "probability": p, "weight": w}
).to_csv("weights.csv", index=False)
