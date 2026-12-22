from common6 import *
from scipy.stats import mannwhitneyu
import zipfile, os

if os.path.exists("lady.zip"):
    with zipfile.ZipFile("lady.zip") as z:
        a = pd.read_csv(
            z.open("occurrence.txt"),
            sep="\t",
            usecols=[
                "eventDate",
                "decimalLatitude",
                "decimalLongitude",
                "scientificName",
                "taxonRank",
            ],
            low_memory=False,
        )
    a["year"] = pd.to_numeric(a.eventDate.str[:4], errors="coerce")
    a = a[
        a.taxonRank.str.lower().eq("species")
        & a.decimalLatitude.between(49, 52)
        & a.decimalLongitude.between(2, 7)
    ].copy()
    a["cell"] = np.floor(a.decimalLatitude * 10) * 1000 + np.floor(a.decimalLongitude / 0.15)
    out = []
    for t, u in [(1991, 2015), (1991, 2000), (2001, 2015)]:
        b = a[a.year.between(t, u)]
        for k, v in b.groupby("scientificName"):
            out.append([t, u, k, len(v), v.cell.nunique(), b.cell.nunique()])
    print(a.year.max())
    pd.DataFrame(out, columns="start end name records cells sampled".split()).to_csv(
        "lady.csv", index=False
    )
rows = []
for dataset in ["be", "lady"]:
    for (t, u), a in pd.read_csv(dataset + ".csv").groupby(["start", "end"]):
        b = a.merge(d, on="name")
        b["rel"] = b.year.le(2025)
        for lab, z in [
            ("all", b),
            ("nonGBsample", b[~b.id.isin(x.id)]),
            ("removeDToL", b[~b.cat.eq("dtol")]),
        ]:
            r = z[z.rel].cells
            o = z[~z.rel].cells
            if min(len(r), len(o)) < 2:
                continue
            test = mannwhitneyu(r, o, method="asymptotic")
            rows.append(
                [
                    dataset,
                    t,
                    u,
                    lab,
                    len(a),
                    len(z),
                    len(r),
                    sum(z.cat.eq("dtol")),
                    a.sampled.iloc[0],
                    r.median(),
                    o.median(),
                    test.statistic / (len(r) * len(o)),
                    test.pvalue,
                ]
            )
v = pd.DataFrame(
    rows,
    columns="group start end subset source n events dtol sampled release_cells other_cells AUC P".split(),
)
v.to_csv("belgium.csv", index=False)
print(v.query("start==1991 and end==2015").round(4).to_string(index=False))
