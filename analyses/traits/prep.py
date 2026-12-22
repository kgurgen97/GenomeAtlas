import pandas as pd, numpy as np, zipfile

f = "inputs/"
a = pd.read_csv(
    zipfile.ZipFile(f + "traits.zip").open("data/ecological_traits_2024.csv"),
    skiprows=1,
    encoding="latin1",
)
a.columns = a.columns.str.strip()
a["name"] = a.scientific_name.str.strip()
a = a[~a.name.duplicated(False)].drop(columns=["family", "specificity"])
c = pd.read_csv(f + "cohort.csv.gz").query("cl==50557 and year>=2018")
c = c[~c.name.duplicated(False)]
x = (
    pd.read_csv(f + "moths.csv")
    .merge(c[["id", "cat", "year"]], on="id", validate="1:1")
    .merge(a, on="name", validate="1:1")
)
cols = x.columns[-21:]
h = pd.DataFrame(
    {
        i: x[[j for j in cols if j.startswith(str(i))]]
        .apply(pd.to_numeric, errors="coerce")
        .eq(1)
        .any(axis=1)
        for i in range(1, 7)
    }
)
x["breadth"] = h.sum(axis=1)
x["broad"] = x.breadth.clip(upper=2).replace(0, np.nan)
x["alt"] = (
    (x.breadth + x["7_montane_upland"].isin([1, 2]) + x["8_other"].notna())
    .clip(upper=2)
    .replace(0, np.nan)
)
x["months"] = x.filter(regex="^ad_").eq(1).sum(axis=1)
x["multi"] = np.where(
    x.obligate_multivoltine.eq(1), 1, np.where(x.obligate_univoltine.eq(1), 0, np.nan)
)
x["migrant"] = x.immigrant.fillna(0).replace(2, np.nan)
t = (
    x[["egg", "larva", "pupa", "adult"]]
    .replace("1c", "1")
    .apply(pd.to_numeric, errors="coerce")
    .eq(1)
)
x["winter"] = t.idxmax(axis=1).where(t.sum(axis=1) == 1)
x["ire"] = x["ireland_10_km_squares_(2000-2016)"]
g = (
    pd.read_csv(f + "gb_sd.csv.gz")
    .groupby("name")
    .sd.agg(sdmax="mean", sdmin=lambda v: np.linalg.norm(v) / 5, n="size")
)
x = x.join(g, on="name")
assert x.n.eq(5).all() and len(x) == 606
x[
    [
        "id",
        "name",
        "genus",
        "family",
        "release",
        "cat",
        "year",
        "specificity",
        "pp",
        "breadth",
        "broad",
        "alt",
        "months",
        "multi",
        "migrant",
        "winter",
        "ire",
        "sdmin",
        "sdmax",
    ]
].to_csv("traits_matched.csv", index=False)
