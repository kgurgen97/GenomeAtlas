import pandas as pd, numpy as np, zipfile, csv, io

with zipfile.ZipFile("be.zip") as z:
    a = pd.read_csv(
        z.open("occurrence.txt"),
        sep="\t",
        usecols=[
            "eventDate",
            "occurrenceStatus",
            "verbatimCoordinates",
            "scientificName",
            "taxonRank",
            "verbatimCoordinateSystem",
        ],
        dtype=str,
    )
print(
    a.verbatimCoordinateSystem.value_counts(),
    a.eventDate.str[:4].value_counts().head(),
    a.taxonRank.value_counts(),
)
a["year"] = pd.to_numeric(a.eventDate.str[:4], errors="coerce")
a = a[
    (a.occurrenceStatus == "present")
    & a.taxonRank.eq("species")
    & a.verbatimCoordinateSystem.eq("UTM 5km")
    & a.verbatimCoordinates.notna()
]
out = []
for t, u in [(1991, 2015), (1991, 2000), (2001, 2015)]:
    b = a[a.year.between(t, u)]
    for k, v in b.groupby("scientificName"):
        out.append(
            [t, u, k, len(v), v.verbatimCoordinates.nunique(), b.verbatimCoordinates.nunique()]
        )
pd.DataFrame(out, columns="start end name records cells sampled".split()).to_csv(
    "be.csv", index=False
)
rows = []
with zipfile.ZipFile("../four/occ.zip") as z:
    for f in z.namelist():
        for r in csv.DictReader(io.StringIO(z.read(f).decode("latin1"))):
            if r["Region"] == "GB" and r["Year"] in ["2011", "2012", "2013", "2014", "2015"]:
                rows.append(
                    [
                        r[k]
                        for k in [
                            "Group",
                            "Species",
                            "Year",
                            "Mean",
                            "Standard_deviation",
                            "Rhat",
                            "Lower_CI",
                            "Upper_CI",
                        ]
                    ]
                )
pd.DataFrame(rows, columns="scheme name year occ sd rhat lower upper".split()).to_csv(
    "gb_sd.csv.gz", index=False
)
