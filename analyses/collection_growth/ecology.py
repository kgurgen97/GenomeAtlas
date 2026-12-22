from shared import *
import hashlib, urllib.request

url = "https://britishlepidoptera.weebly.com/uploads/5/9/8/4/5984437/british_lepidoptera_checklist_07022026.xlsx"
if not Path("brit.xlsx").exists():
    urllib.request.urlretrieve(url, "brit.xlsx")
print(url, hashlib.sha256(Path("brit.xlsx").read_bytes()).hexdigest())
u = pd.read_excel("brit.xlsx", skiprows=2, header=None).dropna(subset=[11])
u = u[u[2].str.strip().ne("Papilionoidea")].copy()
u["nm"] = u[11].str.replace(r"\(.*?\) ", "", regex=True).str.strip()
u["code"] = u[8].round(4)
A = a[
    ~a.family.isin(
        ["Papilionidae", "Hesperiidae", "Pieridae", "Nymphalidae", "Riodinidae", "Lycaenidae"]
    )
].copy()
A["wing"] = (A.forewing_minimum + A.forewing_maximum) / 2
A["atlas"] = A["gb_10_km_squares_(2000-2016)"]
A["hab"] = sum(
    A[[j for j in cols if j.startswith(str(i))]]
    .apply(pd.to_numeric, errors="coerce")
    .eq(1)
    .any(axis=1)
    .astype(int)
    for i in range(1, 7)
)
A["mono"] = A.specificity.eq("Monophagous").astype(float).where(A.specificity.notna())
A["single"] = A.hab.eq(1).astype(float).where(A.hab.gt(0))
A["months"] = A.filter(regex="^ad_").eq(1).sum(axis=1)
A["genus"] = A.name.str.split().str[0]
A["study"] = A.name.isin(z.name)
A["released"] = A.name.isin(z[z.release == 1].name)
A["ncbi"] = A.name.isin(c[c.year >= 2018].name)
A["match606"] = A.name.isin(x.name)
A["code"] = A.abh_number.round(4)
A["exact"] = A.name.isin(u.nm)
A["listed"] = A.exact | A.code.isin(u.code)
A["residentGB"] = (
    A.resident.eq(1) & A.extinct_gb.ne(1) & A[["england", "scotland", "wales"]].eq(1).any(axis=1)
)
A["recordedGB"] = A.atlas.gt(0)
print(
    "list",
    len(u),
    u.nm.nunique(),
    u.nm.isin(z.name).sum(),
    u.code.isin(A[A.study].code).sum(),
    len(A),
)
print(A[A.study & ~A.exact][["name", "code", "listed"]])
A[
    [
        "name",
        "family",
        "code",
        "exact",
        "listed",
        "residentGB",
        "recordedGB",
        "atlas",
        "wing",
        "mono",
        "single",
        "months",
        "ncbi",
        "match606",
        "study",
        "released",
    ]
].to_csv(O / "inclusion.csv", index=False)
rows = []
fam = []
dec = []
for key, f in [
    ("all", A),
    ("resident", A[A.residentGB]),
    ("recorded", A[A.recordedGB]),
    ("strict", A[A.residentGB & A.exact & A.recordedGB]),
    ("classified", A[A.residentGB & A.mono.notna() & A.single.notna()]),
]:
    print(key, len(f), f[["ncbi", "match606", "study", "released"]].sum().values)
    for family, g in f.groupby("family"):
        fam.append([key, family, len(g), g.study.sum(), g.released.sum()])
    for q, g in f.groupby(pd.qcut(f.atlas, 4, labels=False, duplicates="drop")):
        dec.append(
            [key, q + 1, len(g), g.atlas.min(), g.atlas.max(), g.study.sum(), g.released.sum()]
        )
    for col in ["atlas", "wing", "mono", "single", "months"]:
        g = f.dropna(subset=[col])
        w = weights(g, 42, 4999)
        s = g.study.values
        y = g[col].values

        def avg(b):
            return div(w @ (y * b), w @ b)

        rows.append(
            [
                key,
                col,
                len(g),
                s.sum(),
                y[s].mean(),
                y[~s].mean(),
                np.median(y[s]),
                np.median(y[~s]),
                *stat(avg(s) - avg(~s)),
            ]
        )
pd.DataFrame(
    rows,
    columns="frame variable n included mean_in mean_out median_in median_out delta lo hi reps".split(),
).to_csv(O / "represent.csv", index=False)
pd.DataFrame(fam, columns="frame family n included releases_in_study".split()).to_csv(
    O / "families.csv", index=False
)
pd.DataFrame(dec, columns="frame quartile n min max included releases_in_study".split()).to_csv(
    O / "quartiles.csv", index=False
)
# Temporal trajectories
y = z.pp.values
t = z.year.values
tail = y <= np.quantile(y, 0.1)
W = weights(z, 852, 4999)


def mean(mask):
    return div(W @ (mask * y), W @ mask)


def dist(mask):
    if not mask.any():
        return np.nan
    return wasserstein_distance(y, y[mask])


def edge(year):
    return len(set().union(*(p[i] for i in d.id[d.year <= year])) - prior18)


prior18 = set().union(*(p[i] for i in c[c.year < 2018].id if i in p))
rows = []
pr = []
rng = np.random.default_rng(331)
allmean = mean(t > 0)
for yr in range(2018, 2026):
    curr = t <= yr
    new = t == yr
    risk = t >= yr
    rows.append(
        [
            yr,
            risk.sum(),
            y[risk].mean(),
            new.sum(),
            y[new].mean() if new.any() else np.nan,
            curr.sum(),
            y[curr].mean() if curr.any() else np.nan,
            dist(curr),
            tail[curr].sum(),
            tail.sum(),
            y[~curr].mean(),
            edge(yr),
            0,
        ]
    )
    for cat in ["all", "dtol", "erga", "none"]:
        mask = new if cat == "all" else new & z.cat.eq(cat).values
        if not mask.any():
            continue
        sim = np.array([rng.choice(y[risk], mask.sum(), replace=False).mean() for _ in range(4999)])
        pr.append(
            [
                yr,
                cat,
                mask.sum(),
                y[mask].mean(),
                tail[mask].sum(),
                *stat(mean(mask) - mean(risk)),
                *np.quantile(sim, [0.025, 0.975]),
            ]
        )
    if curr.any():
        rows[-1] = rows[-1][:-1] + stat(mean(curr) - allmean)[:3]
    else:
        rows[-1] = rows[-1][:-1] + [np.nan] * 3
pd.DataFrame(
    rows,
    columns="year risk risk_mean new new_mean total cumulative W low_n low_total remaining edges563 shift lo hi".split(),
).to_csv(O / "annual.csv", index=False)
pd.DataFrame(
    pr, columns="year programme n mean low_n delta_risk lo hi reps random_lo random_hi".split()
).to_csv(O / "annual_programmes.csv", index=False)
rows = []
for y0, y1 in [(2021, 2025), (2023, 2025)]:
    m = t <= y0
    l = t <= y1

    def wd(b):
        j = np.argsort(y)
        q = W[:, j] * b[j]
        q = q.cumsum(1)
        return div(q[:, :-1], q[:, [-1]])

    base = wd(t > 0)

    def r(b):
        return np.abs(wd(b) - base) @ np.diff(np.sort(y))

    rows.extend([[y0, y1, "mean", *stat(mean(l) - mean(m))], [y0, y1, "W", *stat(r(l) - r(m))]])
pd.DataFrame(rows, columns="from to metric change lo hi reps".split()).to_csv(
    O / "change.csv", index=False
)
rows = []
for mask, name in [
    (t < 2024, "2023"),
    (t <= 2025, "2025"),
    ((t < 2024) | z.cat.eq("dtol").values, "2023_plus_dtol"),
    ((t < 2024) | z.cat.eq("erga").values, "2023_plus_erga"),
]:
    rows.append([name, mask.sum(), y[mask].mean(), dist(mask), tail[mask].sum()])
pd.DataFrame(rows, columns="scenario n mean W low_n".split()).to_csv(
    O / "composition.csv", index=False
)
# Matched ecological effects
g = z.merge(A[["name", "wing"]], on="name", validate="1:1")
rows = []
for out, xvar in [
    ("pp", "wing"),
    ("pp", "months"),
    ("pp", "breadth"),
    ("pp", "poly"),
    ("atlas", "poly"),
    ("atlas", "wing"),
]:
    f = g.dropna(subset=[out, xvar])
    if xvar == "poly":
        f = f[f.specificity.isin(["Monophagous", "Polyphagous"])]
    w = weights(f, 18, 4999)
    X = f[xvar].values
    Y = f[out].values

    def slope(B):
        n = B.sum(1)
        sx = B @ X
        return div((B @ (X * Y)) * n - sx * (B @ Y), (B @ (X**2)) * n - sx**2)

    total = slope(w)
    subset = slope(w * f.release.values)
    rows.append([out, xvar, len(f), f.release.sum(), total[0], subset[0], *stat(subset - total)])
pd.DataFrame(
    rows, columns="outcome predictor n releases full subset change lo hi reps".split()
).to_csv(O / "effects.csv", index=False)
# Held-out genera, four repeated ties per rule
v = pd.read_csv(D / "independent_splits.csv")
s = v.groupby(["split", "model"]).W.mean().unstack()
rows = []
for k in s:
    diff = s[k] - s.nonlocal_RF
    rows.append([k, s[k].mean(), diff.mean(), (diff > 0).sum(), *diff.quantile([0.1, 0.5, 0.9])])
pd.DataFrame(rows, columns="rule W advantage_RF wins_RF p10 median p90".split()).to_csv(
    O / "ml.csv", index=False
)
