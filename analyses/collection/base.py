import pandas as pd, numpy as np, zipfile, re
from collections import Counter

z = zipfile.ZipFile("tax.zip")
parent = {}
rank = {}
for line in z.open("nodes.dmp"):
    i, p, r, *_ = line.split(b"\t|\t")
    parent[int(i)] = int(p)
    if r in (b"genus", b"family", b"order", b"species"):
        rank[int(i)] = r
from functools import lru_cache


@lru_cache(None)
def lineage(i):
    if i in (50557, 6854):
        return (i, 0, 0, 0)
    if i == 1:
        return None
    u = lineage(parent[i])
    if u is None:
        return None
    r = rank.get(i)
    if r == b"order":
        return u[0], i, 0, 0
    if r == b"family":
        return u[0], u[1], i, 0
    if r == b"genus":
        return u[0], u[1], u[2], i
    return u


co = {i: lineage(i) for i, r in rank.items() if r == b"species" and lineage(i)}
print("raw", Counter(i[0] for i in co.values()))
names = {}
aliases = Counter()
common = set()
syn = Counter()
nc = Counter()
for line in z.open("names.dmp"):
    i, n, _, c = line.rstrip(b"\t|\n").split(b"\t|\t")
    i = int(i)
    if i not in co:
        continue
    if c == b"scientific name":
        names[i] = n
    else:
        aliases[i] += 1
        if b"common name" in c:
            common.add(i)
            nc[i] += 1
        if b"synonym" in c:
            syn[i] += 1
sample = [
    (i, *v, aliases[i], int(i in common), syn[i])
    for i, v in co.items()
    if min(v) > 0 and re.fullmatch(b"[A-Z][a-z]+ [a-z][a-z-]+", names.get(i, b""))
]
df = pd.DataFrame(
    sample, columns=["id", "cl", "order", "family", "genus", "aliases", "common", "syn"]
).set_index("id")
df["name"] = [names[i].decode() for i in df.index]
df["other"] = df.aliases - np.array([nc[i] for i in df.index]) - df.syn
print(df.groupby("cl").size())


def read(f):
    return pd.read_csv(
        f,
        skiprows=1,
        sep="\t",
        encoding="latin1",
        usecols=[
            "species_taxid",
            "seq_rel_date",
            "version_status",
            "asm_submitter",
            "bioproject",
            "assembly_level",
        ],
    )


s = pd.concat([read("a"), read("hist")]).sort_values("seq_rel_date")
s["year"] = pd.to_numeric(s.seq_rel_date.str[:4], errors="coerce")
df["y26"] = s[s.seq_rel_date <= "2026-09-30"].groupby("species_taxid").year.min()
s = s[s.year <= 2025]
df["year"] = s.groupby("species_taxid").year.min()
df["sanger"] = (
    s[s.asm_submitter.str.contains("SANGER", case=False, na=False)]
    .groupby("species_taxid")
    .year.min()
)
df["chrom"] = (
    s[s.assembly_level.isin(["Chromosome", "Complete Genome"])].groupby("species_taxid").year.min()
)
df.to_csv("base.csv")
