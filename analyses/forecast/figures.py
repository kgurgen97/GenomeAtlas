import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from matplotlib.ticker import NullLocator

plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 9.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "lines.linewidth": 1.1,
    }
)
ink = "#202020"
blue = "#235783"


def save(n):
    for f in ["png", "pdf", "svg"]:
        plt.savefig(f"Fig{n}.{f}", bbox_inches="tight", pad_inches=0.09, dpi=500)
    plt.close()


df = pd.read_csv("cohort.csv.gz")
h = df[(df.cl == 50557) & df.year.between(2018, 2025)]
c = pd.crosstab(h.year.astype(int), h.cat)
c["unresolved"] = c["ambiguous"] + c["none"]
c.to_csv("annual.csv")
labels = ["DToL", "ERGA excl. DToL", "Other projects", "Comparison", "Unresolved"]
keys = ["dtol", "erga", "otherprog", "outside", "unresolved"]
fig, ax = plt.subplots(figsize=(7.5, 4.6))
fig.subplots_adjust(left=0.23, bottom=0.36, right=0.99, top=0.99)
bottom = np.zeros(8)
ax.set(
    xlim=(2017.5, 2025.5), ylim=(0, 1000), xticks=c.index, ylabel="Species with a first assembly"
)
ax.tick_params(axis="x", length=0, pad=6)
for i, (k, lab, col) in enumerate(zip(keys, labels, [blue, "#a9c5de", "#fff", "#555", "#ccc"])):
    ax.bar(c.index, c[k], bottom=bottom, color=col, edgecolor=ink, linewidth=0.5, width=0.63)
    bottom += c[k].values
    trans = ax.get_xaxis_transform()
    y = -0.17 - 0.084 * i
    ax.text(2017.32, y, lab, ha="right", va="center", transform=trans)
    ax.plot(2017.46, y, "s", ms=7, mfc=col, mec=ink, mew=0.55, transform=trans, clip_on=False)
    for year, v in c[k].items():
        ax.text(year, y, str(v), transform=trans, ha="center", va="center")
for t, n in zip(c.index, bottom):
    ax.text(t, n + 17, str(int(n)), ha="center", fontsize=9)
save("S1")
e = pd.read_csv("effects.csv").set_index(["model", "term"])
fig, axs = plt.subplots(1, 2, figsize=(7.5, 4.7))
fig.subplots_adjust(left=0.26, right=0.99, wspace=0.12)
for j, (ax, term, title) in enumerate(
    zip(axs, ["nat", "pub"], ["Occurrence records", "Publications"])
):
    ax.set_title(title, fontsize=11, pad=10)
    ax.axvline(1, c=".48", lw=0.8, ls=(0, (3, 3)))
    ax.spines["left"].set_visible(False)
    ax.set(xscale="log", xlim=(0.82, 2.33), ylim=(-0.55, 9.8), yticks=[])
    ax.set_xticks([0.9, 1, 1.25, 1.5, 2], ["0.9", "1", "1.25", "1.5", "2"])
    ax.xaxis.set_minor_locator(NullLocator())
    for y0, heading, names, mods in [
        (9.25, "A   Programme", labels[:4], ["main_" + k for k in keys[:4]]),
        (
            4.25,
            "B   Period",
            ["2018–19", "2020–21", "2022–23", "2024–25"],
            [f"{t}_all" for t in range(2018, 2026, 2)],
        ),
    ]:
        if not j:
            ax.text(
                -0.64, y0, heading, transform=ax.get_yaxis_transform(), weight="bold", va="center"
            )
        for i, (lab, k) in enumerate(zip(names, mods)):
            y = y0 - i - 1
            s = e.loc[k, term]
            assert s.reliable and s.lo > 0.82 and s.hi < 2.33
            ax.plot([s.lo, s.hi], [y, y], c=ink)
            ax.plot(s.ratio, y, "o" if not j else "s", color=blue if not j else ink, ms=5)
            if not j:
                ax.text(-0.025, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center")
fig.text(0.62, -0.01, "Hazard ratio per doubling of (count + 1)", ha="center")
save("S2")
q = pd.read_csv("quartiles.csv").iloc[:4]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.5, 3.7), gridspec_kw={"width_ratios": [1, 1.05]})
fig.subplots_adjust(left=0.09, right=0.98, bottom=0.19, top=0.85, wspace=0.62)


def heading(ax, t):
    ax.set_title(t, loc="left", fontsize=10.3, pad=11, weight="bold")


heading(a, "A   British occupancy")
x = np.arange(4)
for w, m, l, col in [
    (q.dtol, 0, "DToL", blue),
    (q.releases - q.dtol, q.dtol, "Other releases", ".76"),
]:
    a.bar(x, 100 * w / q.n, bottom=100 * m / q.n, color=col, width=0.64, label=l)
for i, v in enumerate(100 * q.releases / q.n):
    a.text(i, v + 1.5, f"{v:.1f}", ha="center", size=9)
a.set(
    ylim=(0, 73),
    xticks=x,
    xticklabels=["1", "2", "3", "4"],
    ylabel="Species with a first release (%)",
    xlabel="Occupancy quartile",
)
a.legend(frameon=False, loc="upper left", fontsize=8.4, handlelength=1)


def data(name):
    return pd.read_csv("../regional_comparisons/" + name + ".csv")


heading(b, "B   Occupancy distribution")
v = data("weights").sort_values("occ")
for values, col, style, name in [
    (np.ones(len(v)), ink, "-", "All 1,717 species"),
    (v.release, blue, "-", "644 with releases"),
    (v.weight, "#964819", "--", "After weighting"),
]:
    y = np.cumsum(np.array(values)) / sum(values)
    b.step(
        np.r_[0, v.occ * 100, 100],
        np.r_[0, y, 1] * 100,
        where="post",
        lw=1.35,
        color=col,
        ls=style,
        label=name,
    )
b.set(
    xlim=(0, 100),
    ylim=(0, 101),
    xlabel="Occupied sites (%)",
    ylabel="Cumulative share of species (%)",
)
b.legend(frameon=False, loc="lower right", fontsize=8.4)
save(1)
fig, (a, b) = plt.subplots(2, 1, figsize=(7.55, 7.25))
fig.subplots_adjust(hspace=0.72, left=0.25, right=0.96, bottom=0.10, top=0.93)
heading(a, "A   Newly represented edges in insects")
v = data("decomp")
a.axvline(0, c=".5", ls=":", lw=1)
for tree, dy, c, m, label in [
    ("grafted_solution", 0.10, blue, "o", "Core"),
    ("labelled_supertree", -0.10, "k", "s", "Expanded"),
]:
    s = v[(v.tree == tree) & (v.level != "familyUK")]
    for i, z in enumerate(s.pct):
        y = 3 - i + dy
        a.plot([0, z], [y, y], lw=1, color=c)
        a.plot(z, y, m, color=c, ms=4.6)
        a.text(
            z + (-0.65 if z < 0 else 0.65),
            y,
            f"{z:+.1f}",
            va="center",
            ha="right" if z < 0 else "left",
            size=8.3,
        )
a.set(
    yticks=[3, 2, 1, 0],
    yticklabels=["Total only", "Order", "Family", "Genus"],
    xlabel="Difference from expected edge count (%)",
    ylim=(-0.49, 3.5),
    xlim=(-32, 6),
)
a.legend(
    [plt.Line2D([], [], marker=m, color=c, ls="none") for m, c in [("o", blue), ("s", ink)]],
    ["Core", "Expanded"],
    loc="lower left",
    frameon=False,
    fontsize=8.5,
)
heading(b, "B   Newly represented branch length")
v = data("dated").query("sample=='all'")
e = (
    pd.read_csv("phylo.csv")
    .query("tree=='butterflies' and null=='family'")
    .rename(columns={"null_mean": "expected"})
)
other = (
    pd.read_csv("../diet_breadth/adjusted.csv")
    .query("sample=='world'")
    .rename(columns={"low": "lo", "high": "hi"})
)
b.axvline(0, ls=":", color=ink, lw=1)
for i, g in enumerate(
    [v, e] + [other[other.tree == k] for k in ["bee", "ants", "odonata", "odonata2"]]
):
    for j, k in enumerate(["family", "genus"]):
        if i == 1 and j:
            continue
        r = g.iloc[0] if i == 1 else g[g.match == k].iloc[0]
        y = 5 - i + (0.16 - 0.32 * j if i != 1 else 0)
        b.plot(
            100 * (np.array([r.lo, r.hi]) / r.expected - 1),
            [y, y],
            c=".72",
            lw=2.3,
            solid_capstyle="butt",
        )
        b.plot(
            100 * (r.gain / r.expected - 1),
            y,
            ["s", "o"][j],
            mec=ink if j else blue,
            mfc="white" if j else blue,
            ms=4.8,
        )
b.set(
    yticks=range(5, -1, -1),
    yticklabels=[
        "Butterflies, global",
        "Butterflies, Europe",
        "Bees",
        "Ants",
        "Odonata, 2017",
        "Odonata, 2026",
    ],
    xlim=(-33, 16),
    ylim=(-0.55, 5.55),
    xlabel="Difference from expected branch length (%)",
)
b.legend(
    [
        plt.Line2D([], [], marker="s", c=blue, ls="none"),
        plt.Line2D([], [], marker="o", c=ink, mfc="white", ls="none"),
    ],
    ["Family", "Genus"],
    loc="lower left",
    frameon=False,
    fontsize=8.4,
)
save(4)
fig, (a, b, cx) = plt.subplots(3, 1, figsize=(7.5, 9.15))
fig.subplots_adjust(left=0.238, right=0.97, hspace=0.87, top=0.95, bottom=0.07)
heading(a, "A   CatBoost across test periods")
r = pd.read_csv("rolling.csv")
for k, dy, m, l in [
    ("all", 0.11, "s", "All releases"),
    ("omit_DToL", -0.11, "o", "Excluding DToL"),
]:
    s = r[r["sample"] == k]
    a.errorbar(
        s.delta,
        np.arange(3)[::-1] + dy,
        xerr=[s.delta - s.lo, s.hi - s.delta],
        fmt=m,
        color=blue if k == "all" else "k",
        mfc=blue if k == "all" else "white",
        lw=1,
        capsize=2,
        label=l,
    )
a.axvline(0, c=".4", ls=":", lw=0.9)
a.set(
    yticks=[2, 1, 0],
    yticklabels=["2020–21", "2022–23", "2024–25"],
    ylim=(-0.43, 2.48),
    xlim=(-0.075, 0.18),
    xlabel="Average precision with GBIF minus baseline",
)
a.legend(frameon=False, fontsize=9, loc="upper right")
heading(b, "B   Recovery in the top 5% of the 2024–25 ranking")
r = pd.read_csv("retrieval.csv").query("cl==50557 and pct==5")
for i, k in enumerate(["all"] + keys[:4]):
    s = r[r.category == k].set_index("model")
    u, v = (100 * s.hits / s.cases).loc[["base", "full"]]
    b.plot([u, v], [4 - i] * 2, c=".4")
    b.plot(u, 4 - i, "o", mfc="white", mec=ink, label="Baseline" if not i else None)
    b.plot(v, 4 - i, "s", color=blue, ms=5, label="With GBIF" if not i else None)
b.set(
    yticks=range(4, -1, -1),
    yticklabels=["All releases"] + labels[:4],
    xlim=(0, 100),
    ylim=(-0.6, 4.5),
    xlabel="First releases recovered (%)",
)
b.legend(loc="lower right", frameon=False, fontsize=9)
heading(cx, "C   Models retrained without DToL releases, 2024–25")
cx.axvline(0, c=".4", ls=":", lw=0.9)
for j, file in enumerate(["noD", "rolling_noD"]):
    q = (
        pd.read_csv("../diet_breadth/" + file + ".csv")
        .query("start==2024")
        .set_index("method")
        .loc[["LR", "RF", "XGB", "Cat"]]
    )
    cx.errorbar(
        q.delta,
        np.arange(3, -1, -1) + 0.14 - 0.28 * j,
        xerr=[q.delta - q.lo, q.hi - q.delta],
        fmt=["s", "o"][j],
        color=ink if j else blue,
        mfc="white" if j else blue,
        ms=4.6,
        capsize=2,
        label=["All years", "From release block"][j],
    )
cx.set(
    yticks=[3, 2, 1, 0],
    yticklabels=["Logistic regression", "Random forest", "XGBoost", "CatBoost"],
    xlim=(-0.038, 0.027),
    ylim=(-0.55, 3.55),
    xlabel="Average precision with GBIF minus baseline",
)
cx.legend(loc="upper left", fontsize=8, frameon=False)
save(5)
fig, d = plt.subplots(figsize=(6.8, 4))
heading(d, "Associations within count intervals")
e = pd.read_csv("segments.csv").query('model=="all"').set_index("term")
for i, k in enumerate(["occ0", "occ1", "occ2", "occ3", "lit0", "lit1", "lit2"]):
    y = [7, 6, 5, 4, 2, 1, 0][i]
    s = e.loc[k]
    d.plot([s.lo, s.hi], [y, y], color="k", lw=1)
    d.plot(s.ratio, y, "o" if i < 4 else "s", color=blue if i < 4 else "k")
d.axvline(1, c=".4", ls=":", lw=0.9)
d.set(
    yticks=[7, 6, 5, 4, 2, 1, 0],
    yticklabels=["GBIF   0–1", "1–15", "15–255", "≥255", "Papers   0–1", "1–7", "≥7"],
    xlabel="Hazard ratio per doubling of (count + 1)",
    ylim=(-0.7, 7.7),
    xlim=(0.77, 2.21),
)
save("S3")
fig, aa = plt.subplots(1, 2, figsize=(7.35, 3.6), sharey=True)
fig.subplots_adjust(bottom=0.18, top=0.84)
db = pd.read_csv("cohort.csv.gz").query("cl==50557 and year>=2018")
for ax, t, f in zip(aa, ["A   Butterflies", "B   Ladybirds"], ["be", "lady"]):
    heading(ax, t)
    m = data(f).query("start==1991 and end==2015").merge(db[~db.name.duplicated(False)], on="name")
    names = []
    for i, flag in enumerate([False, True]):
        s = m[m.year.le(2025) == flag].cells / m.sampled.iloc[0] * 100
        ax.scatter(
            i + np.random.default_rng(i).uniform(-0.23, 0.23, len(s)),
            s,
            color=blue if flag else ".45",
            s=12,
            alpha=0.8,
        )
        ax.plot([i - 0.29, i + 0.29], [s.median()] * 2, "k-", lw=1.6)
        names.append(("Release" if flag else "No release") + f" ({len(s)})")
    ax.set(xticks=[0, 1], xticklabels=names, xlim=(-0.48, 1.48))
aa[0].set_ylabel("Recorded grid cells (%)")
save("S4")
fig, (a, b) = plt.subplots(1, 2, figsize=(7.55, 3.9))
fig.subplots_adjust(wspace=0.43, top=0.86, bottom=0.20)
heading(a, "A   Ranking")
heading(b, "B   Calibration in 2024–25")
r = data("ml").pivot(index=["start", "method"], columns="features", values="AP")
z = data("deciles").query("start==2024 and features=='full'")
a.axhline(0, c=".45", lw=0.8, ls=":")
b.plot([0, 18], [0, 18], ls=":", lw=0.85, c="k")
for i, (key, name, mark) in enumerate(
    zip(["Cat", "RF", "XGB", "LR"], ["CatBoost", "RF", "XGBoost", "Logistic"], ["o", "s", "^", "D"])
):
    h = r.xs(key, level=1)
    c = blue if i % 2 == 0 else ink
    fc = "white" if i >= 2 else c
    a.plot(
        np.arange(3) + (i - 1.5) * 0.13,
        h.full - h.base,
        marker=mark,
        mec=c,
        mfc=fc,
        ls="none",
        label=name,
        ms=5,
    )
    u = z[z.method == key]
    b.plot(u.predicted * 100, u.observed * 100, color=c, mfc=fc, marker=mark, lw=0.7, ms=4)
a.set(
    xticks=range(3),
    xticklabels=["2020–21", "2022–23", "2024–25"],
    ylabel="Change in average precision",
    xlim=(-0.45, 2.42),
    ylim=(-0.025, 0.15),
)
a.legend(frameon=False, loc="upper left", fontsize=8, handletextpad=0.2)
b.set(
    xlabel="Predicted releases (%)",
    ylabel="Observed releases (%)",
    xlim=(-0.4, 14),
    ylim=(-0.4, 16),
)
save("S5")

import shutil

for name, k in [("Occupancy_tree", "3"), ("Balance", "S6")]:
    for ext in ["png", "svg", "pdf"]:
        shutil.copy("../phylogeny/" + name + "." + ext, "Fig" + k + "." + ext)


def read5(k):
    return pd.read_csv("../diet_breadth/" + k + ".csv")


def axes(ax, l):
    ax.set_yticks(range(len(l))[::-1], l)
    ax.set_ylim(-0.55, len(l) - 0.45)
    ax.tick_params(axis="y", length=0, pad=5)


def ci(ax, y, r, c=blue):
    ax.plot([r.lo, r.hi], [y, y], lw=1.4, c=c)
    ax.plot(r.point, y, "o", ms=5, c=c)


fig, (a, b) = plt.subplots(2, 1, figsize=(7.65, 6.85))
fig.subplots_adjust(left=0.298, right=0.97, top=0.93, bottom=0.1, hspace=0.71)
heading(a, "A   Site occupancy by larval host breadth")
g = read5("groups").iloc[[0, 2, 1, 3]]
axes(a, ["One species", "One genus", "One family", "Several families"])
for i, r in enumerate(g.itertuples()):
    a.plot([r.occ, r.occ_release], [3 - i] * 2, c=".5")
    a.plot(r.occ, 3 - i, "o", mec=ink, mfc="white", label="All eligible moths" if i == 0 else None)
    a.plot(r.occ_release, 3 - i, "s", color=blue, ms=5, label="With releases" if i == 0 else None)
    for val, dx in [(r.occ, -1.1), (r.occ_release, 1.1)]:
        a.text(
            val + dx,
            3 - i,
            f"{val:.1f}",
            va="center",
            ha="right" if dx < 0 else "left",
            fontsize=8.5,
        )
a.legend(frameon=False, loc="upper right", fontsize=8.8)
a.set(xlim=(5, 46), xlabel="Mean site occupancy (%)")
heading(b, "B   Change when an assembly is required")
axes(
    b,
    [
        "Monophages",
        "Polyphages",
        "Change in contrast",
        "Within diet categories",
        "Category composition",
    ],
)
v = read5("ratios").query("subset=='main' and cluster=='genus'").set_index("metric")
u = read5("decomposition").set_index("metric")
b.axvline(0, c=".45", ls=":")
b.axhline(1.5, c=".75", lw=0.65)
for i, k in enumerate(["mono_gap", "poly_gap", "absolute_change", "within", "composition"]):
    r = (v if i < 3 else u).loc[k]
    ci(b, 4 - i, r, "#964819" if i == 2 else blue)
    b.text(r.hi + 0.35, 4 - i, f"{r.point:+.2f}", va="center", fontsize=8.5)
b.set(xlim=(-5, 12.8), xlabel="Change in mean occupancy (percentage points)")
save(2)
fig, (a, b) = plt.subplots(1, 2, figsize=(7.5, 3.7), sharey=True)
fig.subplots_adjust(left=0.135, bottom=0.21, right=0.97, top=0.84, wspace=0.19)
for ax, k, tt, xl in [
    (a, "delta_pp", "A   Difference of means", "Change (percentage points)"),
    (b, "relative_change_pct", "B   Ratio of means", "Relative change (%)"),
]:
    heading(ax, tt)
    axes(ax, ["1991–95", "1996–00", "2001–05", "2006–10", "2011–15"])
    ax.axvline(0, c=".5", ls=":")
    for j, sample in enumerate(["common", "available"]):
        q = read5("periods")
        q = q[(q["sample"] == sample) & (q.metric == k)]
        for i, r in enumerate(q.itertuples()):
            y = 4 - i + 0.13 - 0.26 * j
            ax.plot([r.lo, r.hi], [y, y], c=ink if j else blue)
            ax.plot(
                r.point, y, ["s", "o"][j], mfc="white" if j else blue, mec=ink if j else blue, ms=4
            )
    ax.set_xlabel(xl)
save("S7")
fig, (a, b) = plt.subplots(2, 1, figsize=(7.45, 6.5))
fig.subplots_adjust(left=0.28, right=0.96, top=0.93, bottom=0.105, hspace=0.75)
heading(a, "A   British insects under family matching")
axes(a, ["Core", "Core, internal", "Expanded", "Expanded, internal"])
a.axvspan(-5, 5, color="#e8eff3")
a.axvline(0, c=".42", ls=":")
for i, r in enumerate(read5("eq").query("margin==5").itertuples()):
    a.plot([r.lo90, r.hi90], [3 - i] * 2, c=blue, lw=1.5)
    a.plot(r.deviation, 3 - i, "o", c=blue, mfc="white" if r.internal else blue)
a.set(xlim=(-10, 7), xlabel="Deviation from expected edges (%)")
heading(b, "B   Worldwide coverage after excluding one taxon")
axes(b, ["Core, order", "Core, family", "Expanded, order", "Expanded, family"])
for i, (k, l) in enumerate(
    [
        ("grafted_solution", "order"),
        ("grafted_solution", "family"),
        ("labelled_supertree", "order"),
        ("labelled_supertree", "family"),
    ]
):
    q = read5("loo").query("sample=='world' and tree==@k")
    v = q[q.omitted == l].pct.values
    b.scatter(
        v, 3 - i + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), s=9, c=blue, alpha=0.6
    )
    b.plot(q[q.omitted == "none"].pct.iloc[0], 3 - i, "D", ms=6, c="#964819")
b.set(xlim=(-16, -3), xlabel="Deviation from expected edges (%)")
save("S8")
