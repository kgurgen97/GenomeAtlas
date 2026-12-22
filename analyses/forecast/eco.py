import pandas as pd, numpy as np, zipfile, csv, io, os, effects_checks as E

if os.path.exists("occ.zip"):
    rows = []
    with zipfile.ZipFile("occ.zip") as z:
        for f in z.namelist():
            for r in csv.DictReader(io.StringIO(z.read(f).decode("latin1"))):
                if r["Region"] == "GB" and r["Year"] in ["2011", "2012", "2013", "2014", "2015"]:
                    rows.append([r[k] for k in ["Group", "Species", "Year", "Mean", "Rhat"]])
    pd.DataFrame(rows, columns=["scheme", "name", "year", "occ", "rhat"]).to_csv(
        "gb.csv.gz", index=False
    )
g = pd.read_csv("gb.csv.gz")
g = (
    g.groupby(["scheme", "name"])
    .agg(
        obs=("occ", "count"),
        ny=("year", "nunique"),
        nq=("rhat", "count"),
        quality=("rhat", "max"),
        occ=("occ", "mean"),
    )
    .reset_index()
)
g.occ = g.occ.round(9)
d = pd.read_csv("cohort.csv.gz").query("cl==50557 and year>=2018")
h = (
    d[~d.name.duplicated(False)]
    .merge(g[~g.name.duplicated(False)], on="name")
    .query("ny==5 and obs==5 and nq==5")
)
print(len(g), len(h), h.quality.describe())
rows = []
summ = []
for label, x in [
    ("strict", h[h.quality <= 1.1]),
    ("relaxed", h[h.quality <= 1.2]),
    ("unfiltered", h),
    ("noLep", h[(h.quality <= 1.1) & (h.order != 7088)]),
]:
    x = x.copy()
    x["release"] = x.year.le(2025)
    x["dtol"] = x.cat.eq("dtol")
    x["q"] = np.ceil(x.occ.rank(pct=True) * 4).astype(int)
    print(label, len(x), x.release.sum(), x.dtol.sum(), x.occ.min())
    for j, z in x.groupby("q"):
        rows.append([label, j, len(z), z.occ.min(), z.occ.max(), z.release.sum(), z.dtol.sum()])
    for j, z in [("no", x[~x.release]), ("yes", x[x.release]), ("dtol", x[x.dtol])]:
        summ.append([label, j, len(z), z.occ.median(), z.occ.mean()])
    if label == "strict":
        x.groupby("scheme").agg(n=("id", "size"), events=("release", "sum")).to_csv("schemes.csv")
    x = x[x.occ > 0].copy()
    x["occupancy"] = np.log2(x.occ)
    a = E.annual(x)
    for sub, cols in [("unadj", []), ("pub", ["pub"]), ("both", ["pub", "nat"])]:
        for outcome in ["all", "dtol"]:
            b = a.copy()
            if outcome == "dtol":
                b.event = b.event & b.dtol
            E.fit(b, label + "_" + sub + "_" + outcome, ["occupancy"] + cols)
pd.DataFrame(rows, columns="sample quartile n min max releases dtol".split()).to_csv(
    "quartiles.csv", index=False
)
pd.DataFrame(summ, columns="sample releases n median mean".split()).to_csv(
    "eco_summary.csv", index=False
)
pd.DataFrame(
    E.rows, columns="cl model term ratio lo hi events mixed families condition reliable".split()
).to_csv("eco_effects.csv", index=False)
