from design import *
import effects_checks as E

d["first"] = d.cat
d["chr"] = d.chrday.fillna(False).astype(bool)
train = pd.concat([at(k) for k in [2018, 2020, 2022]], ignore_index=True).query("cl==50557")
test = at(2024)
base = histcols + ["synonyms", "alt", "common", "pub"]
N = ["nat", "natBI", "natEU", "natRest", "natH", "natS", "gmiss"]
out = []
for key in ["original", "dedup", "old"]:
    z = d.copy()
    if key != "original":
        z[N] = (
            pd.read_csv(key + ".csv.gz", float_precision="round_trip")
            .set_index("id")
            .loc[z.id, N]
            .to_numpy()
        )
    A = E.annual(z[z.cl == 50557])
    for chrom in [False, True]:
        results = {}
        for prog in ["dtol", "outside", "erga"]:
            h = A.copy()
            h.event = h.event & h["first"].eq(prog)
            if chrom:
                h.event = h.event & h.chr
            results[prog] = E.fit(
                h,
                key + ("_chrom_" if chrom else "_all_") + prog,
                ["common", "pub", "alt", "synonyms", "pest"] + ["nat", "gmiss"],
            )
        E.contrast(
            50557, key + ("_chrom" if chrom else "_all"), results["dtol"], results["outside"]
        )
    for u in [train, test]:
        for k in N:
            u[k] = u.id.map(z.set_index("id")[k])
    model = CatBoostClassifier(
        depth=5,
        iterations=140,
        learning_rate=0.05,
        l2_leaf_reg=4,
        random_seed=2026,
        thread_count=2,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(train[base + N], train.y)
    test["score"] = model.predict_proba(test[base + N])[:, 1]
    for c, h in test.groupby("cl"):
        out.append([key, c, ap(h.y, h.score), auc(h.y, h.score)])
pd.DataFrame(out, columns=["variant", "class", "ap", "auc"]).to_csv("sensitivity.csv", index=False)
for v, names, name in [
    (
        E.rows,
        "cl model term ratio lo hi events mixed families condition reliable",
        "strict_effects",
    ),
    (E.tests, "cl model term ratio lo hi p reliable", "strict_tests"),
]:
    w = pd.DataFrame(v, columns=names.split())
    w.to_csv(name + ".csv", index=False)
    print(w[w.term.isin(["nat", "pub"]) & w.reliable].round(3).to_string(index=False))
