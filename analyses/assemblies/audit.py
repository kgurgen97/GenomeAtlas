from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance, hypergeom

o = Path("assemblies")
a = pd.read_csv("Data_S26.csv", parse_dates=["seq_rel_date"])
a["end"] = pd.to_datetime(a.asm_not_live_date.replace("na", None), errors="raise")
assert a.end.isna().equals(a.version_status.eq("latest"))
v = a[a.assembly_level.isin(["Chromosome", "Complete Genome"])]
f = (
    pd.read_csv("data/traits_matched.csv")
    .dropna(subset=["specificity", "broad"])
    .sort_values(["pp", "id"])
    .set_index("id")
)
c = pd.read_csv("data/cohort.csv.gz").set_index("id")
for k, b in [("first", a), ("chrom", v)]:
    f[k] = b.groupby("species_taxid").seq_rel_date.min()
f["live"] = f.index.isin(v[v.end.isna() | (v.end > "2025-12-31")].species_taxid)
f["days"] = (f.chrom - f["first"]).dt.days
f["day0"] = f.days.eq(0)
assert (f.day0 == c.loc[f.index, "chrday"].eq(True)).all()
assert f["first"].dt.year.fillna(9999).eq(f.year).all()
starts = a[a.seq_rel_date.eq(a.species_taxid.map(f["first"]))]
f["alternate_only"] = f.index.isin(
    starts.assembly_type.eq("alternate-pseudohaplotype")
    .groupby(starts.species_taxid)
    .all()
    .loc[lambda x: x]
    .index
)
f["low"] = f.pp.le(f.pp.quantile(0.1))
f["name pp low first chrom days day0 alternate_only live".split()].to_csv("Data_S27.csv")
s = f[f.days > 0]
print(
    "n live",
    f.live.sum(),
    "delayed",
    len(s),
    "lag",
    s.days.describe(),
    "alt",
    s.alternate_only.sum(),
    "same year",
    (s["first"].dt.year == s.chrom.dt.year).sum(),
)
print(pd.crosstab(f["first"].dt.year, f.chrom.dt.year))
y = f.pp.values
N = len(y)
low = f.low.values
out = []
test = []
for key, dates in [
    ("any", f["first"]),
    ("first_day", f["first"].where(f.day0)),
    ("first_chrom", f.chrom),
]:
    t = dates.dt.year.fillna(9999).values
    for yr in range(2021, 2026):
        b = t <= yr
        w = wasserstein_distance(y, y[b])
        ix = np.flatnonzero(np.diff(y) > 0)
        diff = b.cumsum() / b.sum() - np.arange(1, N + 1) / N
        out.append(
            [
                key,
                yr,
                sum(t == yr),
                sum(b),
                sum(low & b),
                y[b].mean(),
                y[~b].mean(),
                y[b].mean() - y[~b].mean(),
                y[b].mean() - y.mean(),
                w,
                max(0, max(diff[ix])),
            ]
        )
    # first-day endpoint removes earlier failures from the new risk set
    old = t < 2024
    pool = np.where((f.year.values >= 2024) if key == "first_day" else (t >= 2024))[0]
    k = int(b.sum() - old.sum())
    rng = np.random.default_rng(419)
    ws = []
    for i in range(100):
        r = np.tile(old, (200, 1))
        r[
            np.arange(200)[:, None],
            pool[np.argpartition(rng.random((200, len(pool))), k, axis=1)[:, :k]],
        ] = 1
        ws.extend(abs(r.cumsum(axis=1)[:, :-1] / b.sum() - np.arange(1, N) / N) @ np.diff(y))
    hh = hypergeom(len(pool), low[pool].sum(), k)
    test.append(
        [
            key,
            old.sum(),
            len(pool),
            k,
            w,
            np.mean(ws),
            *np.quantile(ws, [0.025, 0.975]),
            (1 + sum(ws >= w)) / 20001,
            (low & b).sum(),
            (low & old).sum() + hh.mean(),
            hh.cdf((low & b & ~old).sum()),
        ]
    )
pd.DataFrame(
    out,
    columns="endpoint year added cumulative lowest mean_in mean_out gap excess W max_positive_cdf".split(),
).to_csv("Data_S28.csv", index=False)
pd.DataFrame(
    test,
    columns="endpoint old candidates added W expected lo hi upper_p lowest expected_low lower_p".split(),
).to_csv("Data_S29.csv", index=False)
for name, i in [("tail", 30), ("distances", 31)]:
    Path(f"Data_S{i}.csv").write_bytes((o / (name + ".csv")).read_bytes())
# Latest live qualifying assembly per species as of 31 Dec 2025. Break ties by accession.
L = (
    v[v.end.isna() | (v.end > "2025-12-31")]
    .sort_values(["species_taxid", "seq_rel_date", "accession"])
    .drop_duplicates("species_taxid", keep="last")
    .set_index("species_taxid")
)
assert (
    len(L) == 364
    and L.genome_size.ge(L.genome_size_ungapped).all()
    and L.genome_size_ungapped.gt(0).all()
)
L["contigs_per_100Mb"] = 1e8 * L.contig_count / L.genome_size_ungapped
L["gap_percent"] = 100 * (1 - L.genome_size_ungapped / L.genome_size)
L = L.join(f[["low", "pp"]])
L[["accession", "low", "pp", "contigs_per_100Mb", "gap_percent"]].to_csv("Data_S32.csv")
for key, b in [("all", L), ("low", L[L.low]), ("others", L[~L.low])]:
    print(
        key,
        b[["contigs_per_100Mb", "gap_percent", "scaffold_count"]]
        .quantile([0.25, 0.5, 0.75])
        .round(5),
    )
