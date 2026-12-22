import numpy as np, pandas as pd

p = pd.read_csv("mentions.tsv", sep="\t", names=["pmid", "id"]).drop_duplicates()
yr = pd.read_csv("years.tsv", sep=" ", names=["pmid", "date"]).drop_duplicates("pmid")
p = p.merge(yr, how="left")
print(p.pmid.nunique(), p[p.date.isna()].pmid.nunique())
pub = p[p.date.between(1800, 2017)]
print("PMIDs through 2017", pub.pmid.nunique(), "records", len(pub))
d = pd.read_csv("linked.csv")
d["papers"] = d.id.map(pub.groupby("id").pmid.nunique()).fillna(0)
d["early"] = d.id.map(pub[pub.date <= 2010].groupby("id").pmid.nunique()).fillna(0)
d["pub"] = np.log1p(d.papers)
d["alt"] = np.log1p(d.other)
d["synonyms"] = np.log1p(d.syn)
print(d[d.papers > 0].groupby("cl").papers.agg(["size", "median", "max"]))
d.to_csv("data.csv", index=False)
