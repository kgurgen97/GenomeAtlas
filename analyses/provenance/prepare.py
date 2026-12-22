import os, sys
from pathlib import Path

out = Path(__file__).resolve().parent
os.environ["GBIF_SNAP"] = "1"
sys.path.insert(0, str(out.parent / "collection"))
os.chdir(out.parent / "collection")
import attention as T, numpy as np, pandas as pd

d = T.load()
fd = pd.read_csv(out / "first_day.csv").set_index("id")
d["cat"] = d.id.map(fd["first"])
d["chrday"] = d.id.map(fd["chr"])
v = pd.read_csv("wiki/views.csv").set_index("id").views
need = set(pd.read_csv("lit2/needed.csv").id)
assert set(v.dropna().index) == need & set(pd.read_csv("wiki/articles.csv").id)
d["eligible"] = d.id.isin(need)
d["wiki"] = np.log2(1 + d.id.map(v).fillna(0)).where(d.eligible)
d["positive"] = (d.wiki > 0).astype(int).where(d.eligible)
keep = "id name cl order family genus year cat chrday common pub alt synonyms pest nat gmiss natBI natEU natRest natH natS eligible wiki positive uk ukall".split()
d[keep].to_csv(out.parent / "forecast/cohort.csv.gz", index=False, float_format="%.17g")
print(d.groupby("cl").gmiss.agg(["size", "sum"]))
