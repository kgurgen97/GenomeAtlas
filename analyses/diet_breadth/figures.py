import pandas as pd, numpy as np, matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

mpl.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 9.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "lines.linewidth": 1.1,
    }
)
navy = "#24547a"
red = "#a44220"
ink = "#2b3239"


def start():
    f, ax = plt.subplots(2, 2, figsize=(10, 7.4))
    f.subplots_adjust(top=0.915, bottom=0.095, left=0.165, right=0.974, hspace=0.74, wspace=0.62)
    return ax.ravel()


def head(a, s):
    a.set_title(s, loc="left", weight="bold", fontsize=10.6, pad=12)


def save(n):
    for ext in ["pdf", "svg", "png"]:
        plt.savefig(n + "." + ext, dpi=360, bbox_inches="tight", pad_inches=0.17)
    plt.savefig(n + "_small.jpg", dpi=92, bbox_inches="tight", pad_inches=0.17)
    plt.close()


def bar(a, y, v, l, h, col=navy, m="o"):
    a.plot([l, h], [y, y], c=col, lw=1.45)
    a.plot(v, y, m, ms=5, c=col, mfc="white" if m == "o" else col)


def vert(a):
    a.axvline(0, color=".5", linestyle=":", lw=0.8)


def labels(a, l):
    a.set_yticks(range(len(l))[::-1], l)
    a.set_ylim(-0.52, len(l) - 0.48)
    a.tick_params(axis="y", length=0, pad=5)


a, b, c, d = start()
head(a, "A   Larval diet and site occupancy")
g = pd.read_csv("groups.csv").iloc[[0, 2, 1, 3]]
labels(a, ["One species", "One genus", "One family", "Several families"])
for i, r in enumerate(g.itertuples()):
    a.plot([r.occ, r.occ_release], [3 - i] * 2, c=".55")
    a.plot(r.occ, 3 - i, "o", mec=ink, mfc="white", label="All" if not i else None)
    a.plot(r.occ_release, 3 - i, "s", color=navy, ms=5, label="With releases" if not i else None)
a.legend(frameon=False, loc="upper right", fontsize=8.3)
a.set(xlim=(0, 45), xlabel="Mean site occupancy (%)")
head(b, "B   Change after restricting the sample")
q = pd.read_csv("ratios.csv").query("subset=='main' and cluster=='genus'").set_index("metric")
labels(b, ["One species", "Several families", "Difference\nin contrasts"])
vert(b)
for i, k in enumerate(["mono_gap", "poly_gap", "absolute_change"]):
    r = q.loc[k]
    bar(b, 2 - i, r.point, r.lo, r.hi, navy if i < 2 else red, "s")
b.set(xlim=(-6, 11), xlabel="Change (percentage points)")
p = pd.read_csv("periods.csv")
for a, title, metric, xl in [
    (c, "C   Absolute contrast", "delta_pp", "Change (percentage points)"),
    (d, "D   Ratio of mean occupancies", "relative_change_pct", "Relative change (%)"),
]:
    head(a, title)
    vert(a)
    labels(a, ["1991–95", "1996–00", "2001–05", "2006–10", "2011–15"])
    for i, r in enumerate(p[(p["sample"] == "common") & (p.metric == metric)].itertuples()):
        bar(a, 4 - i, r.point, r.lo, r.hi)
    a.set_xlabel(xl)
save("Moths")
a, b, c, d = start()
head(a, "A   British branch coverage")
q = pd.read_csv("eq.csv").query("margin==5")
labels(a, ["Core", "Core, internal", "Expanded", "Expanded, internal"])
a.axvspan(-5, 5, color="#e6edf0")
vert(a)
for i, r in enumerate(q.itertuples()):
    bar(a, 3 - i, r.deviation, r.lo90, r.hi90, navy, "o" if r.internal else "s")
a.set(xlabel="Deviation from expected edges (%)", xlim=(-10, 7))
head(b, "B   Worldwide branch length")
labels(b, ["Bees", "Ants", "Odonata (2017)", "Odonata (2026)"])
vert(b)
for i, k in enumerate(["bee", "ants", "odonata", "odonata2"]):
    r = (
        pd.read_csv("independent.csv")
        .query("sample=='world' and match=='family' and tree==@k")
        .iloc[0]
    )
    b.plot(
        [100 * (r.low / r.expected - 1), 100 * (r.high / r.expected - 1)],
        [3 - i] * 2,
        color=".68",
        lw=4,
    )
    b.plot(r.pct, 3 - i, "D", ms=5, c=navy)
b.set(xlim=(-33, 16), xlabel="Deviation from expected length (%)")
for a, title, file in [
    (c, "C   DToL excluded throughout", "noD"),
    (d, "D   Earlier negative records retained", "rolling_noD"),
]:
    head(a, title)
    vert(a)
    labels(a, ["Logistic", "Random forest", "XGBoost", "CatBoost"])
    for i, k in enumerate(["LR", "RF", "XGB", "Cat"]):
        r = pd.read_csv(file + ".csv").query("start==2024 and method==@k").iloc[0]
        bar(a, 3 - i, r.delta, r.lo, r.hi, navy, "s")
    a.set(xlim=(-0.035, 0.026), xlabel="Change in average precision, 2024–25")
save("Checks")
