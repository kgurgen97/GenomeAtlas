exec(open("ml.py").read().split("rows=[]")[0])
rows = []
for key in ["base", "full"]:

    def data(t):
        a = pd.read_csv(f"scores{t}.csv.gz")
        return np.log(a[key].values / (1 - a[key].values))[:, None], a.y.values

    for t in [2022, 2024]:
        z, y = data(t - 2)
        w, v = data(t)
        lr = LogisticRegression(C=1e6, tol=1e-10).fit(z, y)
        for label, p in [
            ("raw", 1 / (1 + np.exp(-w.ravel()))),
            ("platt", lr.predict_proba(w)[:, 1]),
        ]:
            rows.append(
                [key, t, label, v.mean(), p.mean(), ((v - p) ** 2).mean(), log_loss(v, p), ap(v, p)]
            )
pd.DataFrame(
    rows, columns="features start calibration observed pred Brier logloss AP".split()
).to_csv("calibrate.csv", index=False)
