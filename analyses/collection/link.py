import pandas as pd, numpy as np, zipfile
from pathlib import Path

d = pd.read_csv("base.csv")


def match(names):
    return d.name.isin(names.str.strip()).astype(int)


uk = pd.read_csv("brit.csv", encoding="latin1")
d["uk"] = match(uk.Species)
d["uk_final"] = match(uk[uk.In_final_dataset == "Yes"].Species)
d["pest"] = match(pd.read_csv("pest.csv", skiprows=2, encoding="latin1").Species)
if Path("ireland").exists():
    z = zipfile.ZipFile("ireland")
    ie = pd.read_csv(
        z.open("BiodiversityRecordsFromIreland.txt"),
        encoding="latin1",
        sep="\t",
        usecols=["TaxonName", "EndDate", "ZeroAbundance"],
        quoting=3,
        low_memory=False,
    )
    ie = ie[
        (pd.to_datetime(ie.EndDate, format="%d/%m/%Y", errors="coerce").dt.year <= 2017)
        & (ie.ZeroAbundance.astype(str).str.lower() == "false")
    ]
    ie.TaxonName.dropna().drop_duplicates().sort_values().to_csv("ie_names.csv", index=False)
d["ireland"] = match(pd.read_csv("ie_names.csv").TaxonName)
countries = "be it lt pt ro si".split()
for c in countries:
    t = pd.read_csv(c + "_species_info.csv")
    x = (
        t[(t.kingdom == "Animalia") & (t["rank"] == "SPECIES")]
        .scientificName.str.replace(r"\s+\([A-Z][a-z]+\)\s+", " ", regex=True)
        .str.extract(r"^([A-Z][a-z]+ [a-z][a-z-]+)(?:\s|$)")[0]
    )
    d[c] = match(x)
d["eu"] = d[countries].sum(axis=1)
print(d.groupby("cl")[["uk", "uk_final", "ireland", "pest", "eu"] + countries].sum())
d.to_csv("linked.csv", index=False)
