from pathlib import Path
import numpy as np, pandas as pd, os

out = Path(__file__).resolve().parents[1] / "forecast"
d = pd.read_csv(out / "cohort.csv.gz")
os.chdir(out.parent / "collection")
N = ["nat", "natBI", "natEU", "natRest", "natH", "natS", "gmiss"]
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
for key in ["original", "dedup", "old"]:
    z = d.copy()
    if key != "original":
        n, bi, eu, h = [tab[key, k] for k in ["all", "bi", "europe", "human"]]
        z["gmiss"] = (~z.id.isin(g[good].index)).astype(int)
        for k, c in zip(N, [n, bi, eu - bi, n - eu, h, n - h]):
            z[k] = np.log2(1 + c.clip(lower=0)).where(z.gmiss == 0, 0)
        print("zero share", key, z.nat.eq(0).mean())
        z[["id"] + N].to_csv(out / (key + ".csv.gz"), index=False, float_format="%.17g")
pd.read_csv("gbif/snap_all.csv", usecols=["datasetKey"]).drop_duplicates().merge(
    pd.read_csv("gbif/datasets_meta.csv"), on="datasetKey", how="left"
).to_csv(out / "gbif_sources.csv", index=False)
