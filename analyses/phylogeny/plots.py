import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np, pandas as pd

plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)
blue = "#235783"
rust = "#9a3b13"


def save(n):
    for f in ["svg", "pdf", "png"]:
        plt.savefig(n + "." + f, bbox_inches="tight", pad_inches=0.15, dpi=500)
    plt.close()


def head(a, t):
    a.set_title(t, loc="left", fontsize=11, weight="bold", pad=11)


l = pd.read_csv("link.csv").query("sample=='all'")
j = pd.read_csv("joint.csv")
fig, aa = plt.subplots(2, 2, figsize=(9.7, 7.1))
fig.subplots_adjust(left=0.11, bottom=0.13, hspace=0.57, wspace=0.39, right=0.98, top=0.91)
for i, f in enumerate(["grafted_solution", "labelled_supertree"]):
    a, b = aa[:, i]
    r = j[(j.tree == f) & (j.constraint == "family")].iloc[0]
    s = pd.read_csv(f + "_family.csv.gz")
    head(a, ["A   Core tree, 157 releases", "B   Expanded tree, 642 releases"][i])
    a.scatter(
        100 * s.occupancy, s.edges, c=blue, alpha=0.09, s=2.4, edgecolors="none", rasterized=True
    )
    a.scatter(r.occObs * 100, r.obs, marker="D", color=rust, s=38)
    a.set(xlabel="Mean site occupancy (%)", ylabel="New edges", xlim=[(20, 34.5), (22, 33)][i])
    a.text(0.96, 0.91, "Observed", color=rust, transform=a.transAxes, ha="right")
    a.annotate(
        "",
        xy=(r.occObs * 100, r.obs),
        xytext=(0.90, 0.87),
        textcoords="axes fraction",
        arrowprops=dict(arrowstyle="-", color=rust, shrinkB=6, lw=0.7),
    )
    head(b, ["C   Core tree", "D   Expanded tree"][i])
    q = l[l.tree == f].set_index("null")
    b.axvline(0, c=".5", ls=":", lw=0.9)
    for h, k in enumerate(["total", "occ4", "family", "family4", "genus"]):
        r = q.loc[k]
        y = 4 - h
        b.plot(100 * (np.array([r.low, r.high]) / r.expectation - 1), [y, y], lw=3, c=".77")
        b.plot(r.pct, y, "D", ms=5, color=rust)
    b.set(
        yticks=np.arange(4, -1, -1),
        yticklabels=["Total only", "Occupancy", "Family", "Family + occupancy", "Genus"],
        xlabel="Deviation from expected edges (%)",
        ylim=(-0.55, 4.55),
        xlim=(-11, 7),
    )
fig.legend(
    handles=[
        Line2D([], [], marker="D", c=rust, ls="none", label="Observed"),
        Line2D([], [], marker=".", c=blue, ls="none", label="Family-matched draws"),
        Line2D([], [], lw=3, c=".77", label="Central 95% of draws"),
    ],
    loc="lower center",
    ncol=3,
    frameon=False,
)
save("Occupancy_tree")
v = pd.read_csv("refit_balance.csv")
fig, a = plt.subplots(figsize=(7.5, 8))
names = [
    "GBIF, Britain and Ireland",
    "GBIF, rest of world",
    "GBIF, rest of Europe",
    "Publications",
    "Common name",
    "Synonyms",
    "Other names",
] + list(v.term.iloc[7:])
import re

names = [re.sub(r"(?<=[a-z])(?=[A-Z])", " ", n) for n in names]
for t in [-0.1, 0.1]:
    a.axvline(t, ls=":", c=".55", lw=0.8)
a.axvline(0, c="k", lw=0.6)
for i, r in v.iterrows():
    a.plot([r.std_before, r.std_after], [i, i], c=".65", lw=1)
    a.plot(r.std_before, i, "o", mfc="white", mec="k", ms=5, label="Unweighted" if i == 0 else None)
    a.plot(r.std_after, i, "s", color=blue, ms=4, label="Weighted" if i == 0 else None)
a.set(
    yticks=range(len(v)),
    yticklabels=names,
    ylim=(len(v) - 0.3, -0.8),
    xlabel="Difference from the full sample (standard deviations)",
)
a.tick_params(axis="y", labelsize=9)
a.legend(frameon=False, loc="lower right")
a.axhline(6.5, c=".7", lw=0.7)
save("Balance")
