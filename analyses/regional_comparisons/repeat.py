exec(open("ml.py").read().split("rows=[]")[0])
tr = pd.concat([get(i) for i in [2018, 2020, 2022]], ignore_index=True)
te = get(2024)
r = np.random.default_rng(7)
ix, unique = pd.factorize(tr.family)
rows = []
for i in range(20):
    w = r.multinomial(len(unique), np.ones(len(unique)) / len(unique))[ix]
    v = tr.iloc[np.repeat(np.arange(len(ix)), w)]
    scores = [
        ap(te.y, alg("Cat", 2026 + i).fit(v[cols], v.y).predict_proba(te[cols])[:, 1])
        for cols in [base, base + N]
    ]
    rows.append([i, *scores, scores[1] - scores[0]])
    pd.DataFrame(rows, columns=["iteration", "base", "full", "delta"]).to_csv(
        "refit.csv", index=False
    )
