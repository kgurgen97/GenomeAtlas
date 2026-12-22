exec(open("downstream.py").read().split("rows=[]")[0])
print(x.groupby("cat", dropna=False).chrday.value_counts(dropna=False))
print("n clipped", (p < 0.05).sum(), (p > 0.95).sum(), (w == 20).sum(), "max", w.max())
for c in X:
    u = X[c].astype(float)
    raw = (np.average(u, weights=x.release) - u.mean()) / u.std()
    adj = (np.average(u, weights=w) - u.mean()) / u.std()
    if c in X.columns[:7] or abs(adj) > 0.10:
        print(c, round(raw, 3), round(adj, 3))
print("excluded schemes", x.groupby("scheme").release.sum().eq(0).sum())
print("full", calc(x.release))
for name, b in [("chr", x.chrday.eq(True)), ("noLep", x.order.ne(7088)), ("noDtol", ~x.dtol)]:
    if name == "chr":
        y = b.astype(int)
        v = np.ones(len(y), dtype=bool)
    else:
        v = b
        y = x.release
    q = cross_val_predict(
        LogisticRegression(max_iter=500),
        X[v],
        y[v],
        groups=x.family[v],
        cv=GroupKFold(5),
        method="predict_proba",
    )[:, 1]
    sel = y[v].values
    print(
        name,
        v.sum(),
        sum(sel),
        *[
            round(np.average(x.occ[v], weights=k), 5)
            for k in [np.ones(len(q)), sel, sel / q.clip(0.05, 0.95)]
        ],
    )
for k in ["Gelechiids", "Carabids", "Moths", "Weevils"]:
    a = x.scheme == k
    print(
        k,
        a.sum(),
        sum(x.release[a]),
        round(a.mean() * 100, 2),
        round(np.average(a, weights=x.release) * 100, 2),
        round(np.average(a, weights=w) * 100, 2),
        x.family[a].nunique(),
    )
print("fams", x.family.nunique(), x[x.release.eq(1)].family.nunique())
print("tot", x.groupby("scheme").family.nunique().eq(1).sum())
print("ESS", w.sum() ** 2 / sum(w * w))
cases = []
for omit in [None, "Gelechiids", "Moths"]:
    keep = x.scheme.ne(omit)
    z = x[keep]
    for model in ["full", "no_scheme"]:
        features = X[keep] if model == "full" else X[keep].iloc[:, :7]
        pr = cross_val_predict(
            LogisticRegression(max_iter=500),
            features,
            z.release,
            groups=z.family,
            cv=GroupKFold(5),
            method="predict_proba",
        )[:, 1]
        weights = z.release / pr.clip(0.05, 0.95)
        cases.append(
            [
                str(omit),
                model,
                len(z),
                sum(z.release),
                z.occ.mean(),
                np.average(z.occ, weights=z.release),
                np.average(z.occ, weights=weights),
            ]
        )
out = pd.DataFrame(cases, columns="excluded model n events target raw weighted".split())
print(out)
out.to_csv("sensitivity_editor.csv", index=False)


def sh(q):
    return pd.Series(q, index=x.index).groupby(x.scheme).sum() / sum(q)


pd.concat(
    [sh(np.ones(len(x))), sh(x.release), sh(w)], axis=1, keys=["pool", "release", "weighted"]
).to_csv("balance_editor.csv")
