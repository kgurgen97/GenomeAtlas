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
