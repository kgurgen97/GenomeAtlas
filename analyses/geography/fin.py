from common import *
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

b = pd.read_csv(D / "fin.csv")
b["site"] = b.SAMPLE_DESC.str.split("_").str[1]
b = b.groupby(["valid_name", "site", "YEAR"]).ABUNDANCE.sum().reset_index()
f = pd.read_csv(D / "fin_matched.csv")
r = []
s = []
for mode, l in [
    ("full", b),
    ("long", b[b.site.isin(b.groupby("site").YEAR.nunique().loc[lambda v: v >= 20].index)]),
    ("early", b[b.YEAR <= 2004]),
    ("late", b[b.YEAR >= 2005]),
    ("median", b),
    ("noGB", b),
    ("noDToL", b),
]:
    t = l.groupby("valid_name").agg(
        spatial=("site", "nunique"),
        temporal=("YEAR", "nunique"),
        catch=("ABUNDANCE", "median" if mode == "median" else "mean"),
    )
    d = f.merge(t, left_on="name", right_index=True).reset_index(drop=True)
    if mode == "noGB":
        d = d[~d.id.isin(x.id)].reset_index(drop=True)
    if mode == "noDToL":
        d = d[d.cat != "dtol"].reset_index(drop=True)
    if mode == "full":
        assert (d.spatial == d.sites).all()
        d.to_csv(O / "fin_counts.csv", index=False)
        d[["spatial", "temporal", "catch"]].corr("spearman").to_csv(O / "fin_corr.csv")
    d["catch"] = np.log2(d["catch"])
    for cols in [["spatial"], ["temporal"], ["catch"], ["spatial", "temporal", "catch"]]:
        y = d.release.to_numpy()
        v = d[cols].to_numpy()
        v = (v - v.mean(0)) / v.std(0)
        X = np.column_stack([np.ones(len(y)), v])
        m = minimize(
            lambda a: (np.logaddexp(0, X @ a) - y * (X @ a)).sum(),
            np.zeros(X.shape[1]),
            jac=lambda a: X.T @ (expit(X @ a) - y),
            method="BFGS",
        )
        assert np.max(abs(m.jac)) < 0.001
        p0 = expit(X @ m.x)
        I = np.linalg.inv((X.T * (p0 * (1 - p0))) @ X)
        S = pd.DataFrame(X * (y - p0)[:, None]).groupby(d.genus).sum().values
        se = np.sqrt(np.diag(I @ S.T @ S @ I) * len(S) / (len(S) - 1))
        for k, t0, e in zip(cols, m.x[1:], se[1:]):
            r.append(
                [
                    mode,
                    len(y),
                    int(sum(y)),
                    len(cols),
                    k,
                    *np.exp([t0, t0 - 1.96 * e, t0 + 1.96 * e]),
                ]
            )
        pr = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(v, y, d.genus):
            pr[te] = (
                make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
                .fit(d[cols].values[tr], y[tr])
                .predict_proba(d[cols].values[te])[:, 1]
            )
        s.append([mode, "+".join(cols), roc_auc_score(y, pr), average_precision_score(y, pr)])
pd.DataFrame(r, columns="sample n events terms predictor OR low high".split()).to_csv(
    O / "fin_or.csv", index=False
)
pd.DataFrame(s, columns="sample model auc AP".split()).to_csv(O / "fin_cv.csv", index=False)
