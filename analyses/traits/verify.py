from prep import *
import hashlib, pathlib

d = pd.read_csv("effects.csv")
b = pd.read_csv(f + "fin.csv").query("ABUNDANCE>0")
b["site"] = b.SAMPLE_DESC.str.split("_").str[1]
z = pd.read_csv("fin_matched.csv")
m = pd.crosstab(b.valid_name, b.site).gt(0).loc[z.name]
assert (m.sum(1).values == z.sites.values).all()
rows = []
for col in m:
    y = m.drop(columns=col).mean(1).values * 100
    for k, sel in [("fixed", np.ones(len(y), bool)), ("redetected", y > 0)]:
        rows.append([col, k, sel.sum(), y[sel & z.release.eq(1)].mean() - y[sel].mean()])
l = pd.DataFrame(rows, columns=["omitted", "cohort", "n", "shift_pp"])
l.to_csv("fin_sites.csv", index=False)
print(l.groupby("cohort").shift_pp.agg(["min", "max"]))
assert d.valid.min() > 4900
w = pd.read_csv("mix.csv")
t = x[x.specificity.notna() & x.year.between(2024, 2025) & x.cat.isin(["dtol", "erga"])]
assert np.isclose(
    w.query('0.66<DToL_share<0.69 and metric=="occupancy"').estimate.iloc[0], t.pp.mean()
)
assert np.isclose(
    w.query('0.66<DToL_share<0.69 and metric=="diet_contrast"').estimate.iloc[0],
    t.groupby("specificity").pp.mean()["Polyphagous"]
    - t.groupby("specificity").pp.mean()["Monophagous"],
)
print(d.query('test=="FI_common" or test=="FI_2011_15"').round(2))
print(pd.read_csv("groups.csv").query('test=="joint"')[["n", "released"]].min())
pathlib.Path("inputs.sha256").write_text(
    "".join(
        hashlib.sha256(p.read_bytes()).hexdigest() + "  " + str(p) + "\n"
        for p in sorted(pathlib.Path(f).glob("*"))
    )
)
