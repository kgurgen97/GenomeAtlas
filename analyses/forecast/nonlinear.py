import pandas as pd, numpy as np, effects_checks as E
from scipy.stats import chi2

d = pd.read_csv("cohort.csv.gz").query("cl==50557").copy()
groups = {}
for term, x, cuts in [("occ", d.nat, [0, 1, 4, 8, 50]), ("lit", d.pub / np.log(2), [0, 1, 3, 50])]:
    groups[term] = []
    for j, (u, v) in enumerate(zip(cuts, cuts[1:])):
        k = term + str(j)
        d[k] = (x - u).clip(0, v - u)
        groups[term].append(k)
a = E.annual(d)
out = []
for label in ["all", "dtol", "outside", "matched"]:
    b = a.copy()
    if label == "matched":
        b = b[b.gmiss.eq(0)]
    elif label != "all":
        b.event = b.event & b.cat.eq(label)
    spec = groups.copy()
    if label == "dtol":
        b["to255"] = b.nat.clip(upper=8)
        spec["occ"] = ["to255", "occ3"]
    fit = E.fit(
        b,
        label,
        ["common", "alt", "synonyms", "pest"]
        + ([] if label == "matched" else ["gmiss"])
        + spec["occ"]
        + spec["lit"],
    )
    for term, cols in spec.items():
        beta = np.array([fit[x][0] for x in cols])
        U = pd.concat([fit[x][1] for x in cols], axis=1).fillna(0).values
        for test, D in [
            ("equal", np.diff(np.eye(len(cols)), axis=0)),
            ("last_vs_prior", np.diff(np.eye(len(cols)), axis=0)[-1:]),
        ]:
            u = U @ D.T
            q = D @ beta
            stat = q @ np.linalg.pinv(u.T @ u) @ q
            out.append(
                [
                    label,
                    term,
                    test,
                    stat,
                    len(q),
                    chi2.sf(stat, len(q)),
                    all(fit[x][2] for x in cols),
                ]
            )
pd.DataFrame(out, columns="sample variable test Wald df p reliable".split()).to_csv(
    "wald.csv", index=False
)
pd.DataFrame(
    E.rows, columns="cl model term ratio lo hi events mixed families condition reliable".split()
).to_csv("segments.csv", index=False)
