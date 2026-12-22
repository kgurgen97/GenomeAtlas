import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd, numpy as np

plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)
fig, axs = plt.subplots(3, 2, figsize=(10, 11))
fig.subplots_adjust(hspace=0.66, wspace=0.4, top=0.94, bottom=0.07, left=0.09, right=0.97)
a, b, c, d, e, f = axs.flat
blue = "#255578"
for ax, title in zip(
    axs.flat,
    [
        "A   British occupancy",
        "B   New edges on the insect tree",
        "C   Belgian records",
        "D   Global butterfly branch lengths",
        "E   Adding GBIF to four models",
        "F   Uncertainty in British occupancy",
    ],
):
    ax.set_title(title, loc="left", fontsize=11, weight="bold", pad=12)
v = pd.read_csv("impact.csv").iloc[:3]
a.bar(range(3), v.occ * 100, width=0.58, color=[".6", blue, ".3"])
for i, x in enumerate(v.occ):
    a.text(i, x * 100 + 1, f"{x:.1%}", ha="center")
a.set(
    xticks=range(3),
    xticklabels=["All species", "With release", "Weighted"],
    ylim=(0, 38),
    ylabel="Mean occupancy (%)",
)
z = pd.read_csv("decomp.csv").query("level!='familyUK'")
b.axhline(0, color=".6", ls=":")
for t, l, m, col in [
    ("grafted_solution", "Core", "o", blue),
    ("labelled_supertree", "Expanded", "s", "k"),
]:
    b.plot(range(4), z[z.tree == t].pct, marker=m, color=col, label=l)
b.set(
    xticks=range(4),
    xticklabels=["None", "Order", "Family", "Genus"],
    ylabel="Deviation from expected (%)",
    xlabel="Taxonomic constraint",
)
b.legend(loc="lower right", frameon=False, fontsize=8)
for j, file in enumerate(["be", "lady"]):
    from common6 import d as db

    m = pd.read_csv(file + ".csv").query("start==1991 and end==2015").merge(db, on="name")
    for i, flag in enumerate([False, True]):
        s = m[m.year.le(2025) == flag].cells / m.sampled.iloc[0] * 100
        u = j * 2.6 + i
        c.scatter(
            u + np.random.default_rng(i).uniform(-0.24, 0.24, len(s)),
            s,
            color=blue if flag else ".48",
            s=12,
            alpha=0.72,
        )
        c.plot([u - 0.31, u + 0.31], [s.median()] * 2, "k-", lw=1.5)
c.set(
    xticks=[0, 1, 2.6, 3.6],
    xticklabels=["No", "Yes", "No", "Yes"],
    ylabel="Sampled cells with records (%)",
    xlabel="Butterflies                 Ladybirds",
)
q = pd.read_csv("dated.csv").iloc[:3]
for i, r in q.iterrows():
    d.plot([r.lo, r.hi], [i, i], lw=5, c=".75")
    d.plot(r.expected, i, "|", ms=12, c="k")
d.axvline(q.gain.iloc[0], c=blue, ls="--", label="Observed")
d.set(
    yticks=range(3),
    yticklabels=["None", "Family", "Genus"],
    ylim=(2.5, -0.55),
    xlabel="Additional branch length (Myr)",
)
d.legend(loc="lower right", frameon=False)
m = pd.read_csv("ml.csv").pivot(index=["start", "method"], columns="features", values="AP")
e.axhline(0, color=".6", ls=":")
for i, (lab, name, mark) in enumerate(
    zip(["Cat", "RF", "XGB", "LR"], ["CatBoost", "RF", "XGBoost", "Logistic"], ["o", "s", "^", "D"])
):
    h = m.xs(lab, level=1)
    e.scatter(
        np.arange(3) + (i - 1.5) * 0.11,
        h.full - h.base,
        label=name,
        marker=mark,
        c=blue if i % 2 == 0 else "k",
        s=25,
    )
e.set(
    xticks=range(3),
    xticklabels=["2020–21", "2022–23", "2024–25"],
    ylabel="Change in average precision",
    xlim=(-0.38, 2.38),
)
e.legend(fontsize=8, frameon=False)
r = pd.read_csv("uncertainty.csv")
for i, lab in enumerate(["sdmin", "sdmax"]):
    l, m, h = r[r.scenario == lab].ratio.quantile([0.025, 0.5, 0.975])
    f.plot([l, h], [i, i], c="k")
    f.plot(m, i, "o", color=blue)
f.axvline(1, ls=":", c=".4")
f.axvline(r.ratio.iloc[0], ls="--", c=blue)
f.set(
    yticks=[0, 1],
    yticklabels=["Independent", "Correlated"],
    ylim=(1.55, -0.55),
    xlim=(0.94, 2.1),
    xlabel="Occupancy HR ratio (DToL / remaining)",
)
for fmt in ["pdf", "svg", "png"]:
    plt.savefig("Six_checks." + fmt, bbox_inches="tight", dpi=350)
