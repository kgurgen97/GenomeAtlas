import os, sys, pandas as pd, numpy as np, zipfile
from pathlib import Path

os.environ["GBIF_SNAP"] = "1"
import attention as t
from design import at, histcols, CatBoostClassifier, ap, auc

E = t.E
src = Path(sys.argv[1])
d = t.load()
a = pd.concat(
    [
        pd.read_csv(src / f, sep="\t", encoding="latin1", skiprows=1, usecols=[0, 6, 11, 14])
        for f in ["a", "hist"]
    ]
).rename(columns={"#assembly_accession": "acc", "species_taxid": "id"})
with zipfile.ZipFile(src.parent / "otchety/GenomeAtlas_checks.zip") as z:
    s = pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith("reference/sources.csv"))))
s = s[s.earliest].merge(a[["acc", "assembly_level"]], on="acc", validate="one_to_one")
s["chr"] = s.assembly_level.isin(["Chromosome", "Complete Genome"])
s["other"] = s[["psyche", "ebp", "sanger_tree", "i5k", "ag100", "gaga", "loewe", "butterfly"]].any(
    axis=1
)
s["cat"] = np.select(
    [s.dtol, s.erga, s.other, s.known], ["dtol", "erga", "otherprog", "outside"], "none"
)
v = s.groupby("id").agg(n=("cat", "nunique"), first=("cat", "first"), chr=("chr", "max"))
v.loc[v.n > 1, "first"] = "ambiguous"
d["first"] = d.id.map(v["first"]).fillna("none")
d["chr"] = d.id.isin(v[v.chr].index)
ins = d[(d.cl == 50557) & d.year.between(2018, 2025)]
print("all vs same year chrom vs day", len(ins), (ins.year == ins.chrom).sum(), ins.chr.sum())
print(pd.crosstab(ins.prog, ins["first"]))
print("later in year by program", ins[(ins.year == ins.chrom) & ~ins.chr].prog.value_counts())
ins[["id", "name", "year", "prog", "first", "chrom", "chr"]].to_csv("first_day.csv", index=False)
g = pd.read_json("gbif/match.jsonl", lines=True).drop_duplicates("id").set_index("id")
cl = d.set_index("id").cl.map({6854: "Arachnida", 50557: "Insecta"})
good = (
    g.match.eq("EXACT")
    & g.gclass.eq(cl.reindex(g.index))
    & g["rank"].eq("SPECIES")
    & g.skey.notna()
    & ~g.skey.duplicated(False)
)
old = pd.read_csv("gbif/datasets_meta.csv")
old = set(old[old.pubDate.str[:4] < "2018"].datasetKey)
tab = {}
for k in ["all", "bi", "europe", "human"]:
    b = pd.read_csv("gbif/snap_" + k + ".csv").drop_duplicates()
    for key, b1 in [("dedup", b), ("old", b[b.datasetKey.isin(old)])]:
        tab[key, k] = d.id.map(g.skey).map(b1.groupby("skey").n.sum()).fillna(0)
train = pd.concat([at(k) for k in [2018, 2020, 2022]], ignore_index=True).query("cl==50557")
test = at(2024)
base = histcols + ["synonyms", "alt", "common", "pub"]
N = ["nat", "natBI", "natEU", "natRest", "natH", "natS", "gmiss"]
out = []
for key in ["original", "dedup", "old"]:
    z = d.copy()
    if key != "original":
        n, bi, eu, h = [tab[key, k] for k in ["all", "bi", "europe", "human"]]
        z["gmiss"] = (~z.id.isin(g[good].index)).astype(int)
        for k, c in zip(N, [n, bi, eu - bi, n - eu, h, n - h]):
            z[k] = np.log2(1 + c.clip(lower=0)).where(z.gmiss == 0, 0)
        print("zero share", key, z.nat.eq(0).mean())
    A = E.annual(z[z.cl == 50557])
    for chrom in [False, True]:
        results = {}
        for prog in ["dtol", "outside", "erga"]:
            h = A.copy()
            h.event = h.event & h["first"].eq(prog)
            if chrom:
                h.event = h.event & h.chr
            results[prog] = E.fit(
                h, key + ("_chrom_" if chrom else "_all_") + prog, t.CORE + ["nat", "gmiss"]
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
