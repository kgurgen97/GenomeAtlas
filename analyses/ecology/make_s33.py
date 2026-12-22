"""Reconstruct the diet panel in runs/ecology without replacing Data S33."""

from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[2]
output = root / "runs/ecology"
output.mkdir(exist_ok=True, parents=True)
import numpy as np

m = pd.read_csv(root / "analyses/diet_breadth/moths.csv")
assert m.id.tolist() == pd.read_csv(root / "analyses/traits/inputs/moths.csv").id.tolist()
a = pd.read_csv(root / "analyses/diet_breadth/years.csv.gz")
a["start"] = 1991 + 5 * ((a.year - 1991) // 5)
v = (
    a.groupby(["name", "start"])
    .agg(occ=("occ", "mean"), n=("occ", "count"), nr=("rhat", "count"), r=("rhat", "max"))
    .query("n==5 and nr==5 and r<=1.1")
    .occ.unstack()
    * 100
)
m = m.dropna(subset=["specificity"])[
    ["id", "name", "genus", "family", "specificity", "release", "pp"]
].copy()
assert np.allclose(v.loc[m.name, 2011], m.pp)
for j in [1991, 1996, 2001, 2006]:
    m[f"occ_{j}"] = m.name.map(v[j])
m = m.rename(columns={"pp": "occ_2011", "specificity": "diet"})
s = pd.read_csv(root / "data/supplement/Data_S27.csv")
m["in_main"] = m.id.isin(s.id).astype(int)
assert m.in_main.sum() == 565 and len(m) == 578 and m.release.sum() == 374
z = m.merge(s, on=["id", "name"], validate="1:1")
assert np.allclose(z.occ_2011, z.pp) and (z.release == z["first"].notna()).all()
print(
    m.groupby("diet").release.agg(["size", "sum"]),
    m.genus.nunique(),
    m.family.value_counts().head(2),
)
d = m[m.diet.isin(["Monophagous", "Polyphagous"])]
print(d.dropna().shape, d.dropna().release.sum(), d.genus.nunique())
m.to_csv(output / "Data_S33.csv", index=False, float_format="%.12g")
