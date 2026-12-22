from design import *

g = d.set_index("id")
N = ["nat", "natBI", "natEU", "natRest", "natH", "natS", "gmiss"]
base = histcols + ["synonyms", "alt", "common", "pub"]


def get(t):
    return at(t).query("cl==50557").join(g[N + ["cat"]], on="id")


from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import log_loss


def alg(k, seed):
    if k == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    if k == "RF":
        return RandomForestClassifier(
            n_estimators=100, max_depth=14, min_samples_leaf=10, n_jobs=2, random_state=seed
        )
    if k == "XGB":
        return XGBClassifier(
            n_estimators=140,
            max_depth=5,
            learning_rate=0.05,
            reg_lambda=4,
            n_jobs=2,
            random_state=seed,
            tree_method="hist",
        )
    return CatBoostClassifier(
        depth=5,
        iterations=140,
        learning_rate=0.05,
        l2_leaf_reg=4,
        random_seed=seed,
        thread_count=2,
        allow_writing_files=False,
        verbose=False,
    )


rows = []
cal = []
for t in [2020, 2022, 2024]:
    tr = pd.concat([get(i) for i in range(2018, t, 2)], ignore_index=True)
    te = get(t)
    for k in ["LR", "XGB", "Cat", "RF"]:
        for typ, cols in [("base", base), ("full", base + N)]:
            s = alg(k, 2026).fit(tr[cols], tr.y).predict_proba(te[cols])[:, 1].astype(float)
            y = te.y.values
            z = np.log(s.clip(1e-8, 1 - 1e-8) / (1 - s.clip(1e-8, 1 - 1e-8)))
            lr = LogisticRegression(C=1e6, tol=1e-10).fit(z[:, None], y)
            rows.append(
                [
                    t,
                    k,
                    typ,
                    ap(y, s),
                    auc(y, s),
                    ((s - y) ** 2).mean(),
                    log_loss(y, s),
                    s.mean(),
                    y.mean(),
                    lr.intercept_[0],
                    lr.coef_[0, 0],
                ]
            )
            for j, ix in enumerate(np.array_split(np.argsort(s), 10)):
                cal.append([t, k, typ, j + 1, s[ix].mean(), y[ix].mean()])
            pd.DataFrame(
                rows,
                columns="start method features AP AUC Brier logloss pred observed intercept slope".split(),
            ).to_csv("ml.csv", index=False)
            pd.DataFrame(
                cal, columns="start method features decile predicted observed".split()
            ).to_csv("deciles.csv", index=False)
            print(t, k, typ, rows[-1][3], flush=True)
