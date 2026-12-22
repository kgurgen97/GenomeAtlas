from models import *

out = []
for t in [2024, 2020, 2022]:
    tr = pd.concat([get(i) for i in range(2018, t, 2)], ignore_index=True)
    te = get(t)
    for k in ["LR", "XGB", "Cat", "RF"]:
        pred = [
            alg(k, 2026).fit(tr[cols], tr.y).predict_proba(te[cols])[:, 1]
            for cols in [base, base + N]
        ]
        for label, mask in [
            ("all", np.ones(len(te), bool)),
            ("omit", ~(te.y.eq(1) & te.cat.eq("dtol")).values),
        ]:
            y = te.y.values[mask]
            b, a = [ap(y, s[mask]) for s in pred]
            out.append([t, k, label, len(y), sum(y), b, a, a - b])
        pd.DataFrame(out, columns="start method subset n events base full delta".split()).to_csv(
            "compare.csv", index=False
        )
        print(out[-1], flush=True)
