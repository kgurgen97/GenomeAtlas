from common import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 0.7,
    }
)
blue = "#164C73"
red = "#9a4020"


def save(f, k):
    for ext in ["png", "svg", "pdf"]:
        f.savefig(O / (k + "." + ext), dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(f)


q = pd.read_csv(O / "rerank.csv")
fig, ax = plt.subplots(figsize=(7.7, 3.7))
fig.subplots_adjust(left=0.38)
for i, tag in enumerate(["GBIF", "atlas", "Finland"]):
    for j, v in enumerate(q[q.test == tag].iloc[:2].itertuples()):
        y = 7 - 3 * i - j
        ax.plot([v.lo, v.hi], [y, y], color="#333333", lw=1)
        ax.plot(v.gap, y, "o", mec=blue, mfc="white" if j else blue, ms=6)
ax.axvline(0, ls="--", color="grey", lw=0.7)
ax.set(
    yticks=[7, 6, 4, 3, 1, 0],
    yticklabels=[
        "UK records",
        "26 European countries",
        "British atlas squares",
        "Irish atlas squares",
        "British occupancy",
        "Finnish trap incidence",
    ],
    ylim=(-0.65, 7.65),
    xlim=(-6, 41),
    xlabel="DToL minus ERGA (percentile points)",
)
save(fig, "Geography")
m = pd.read_csv(O / "strategies.csv").query("fold=='pooled' and k==135").set_index("method")
fig, axes = plt.subplots(1, 3, figsize=(9.4, 4), sharey=True)
fig.subplots_adjust(left=0.26, wspace=0.21)
names = [
    "Observed",
    "Random",
    "Release model",
    "Family quotas",
    "Ecological quotas",
    "Tree coverage",
    "GBIF balance",
    "ML balance",
    "GBIF + traits + tree",
    "ML + traits + tree",
]
order = [
    "actual",
    "random",
    "ML_release",
    "taxonomy",
    "traits",
    "phylo",
    "GBIF",
    "ML_balance",
    "simple_combo",
    "combo",
]
for ax, col, scale, title in zip(
    axes,
    ["wasserstein", "bottom10_coverage", "new_edges"],
    [1, 100, 1],
    [
        "Occupancy error\n(points, lower is better)",
        "Bottom decile\ncovered (%)",
        "New tree edges\n(count)",
    ],
):
    for i, k in enumerate(order):
        val = m.loc[k, col] * scale
        ax.plot([0, val], [9 - i] * 2, lw=0.9, color="#aaaaaa")
        ax.plot(val, 9 - i, "o", color=red if k == "ML_release" else blue, ms=5)
    ax.set_xlim(left=0)
    ax.set_title(title, fontsize=10, pad=12)
    ax.set_yticks(range(9, -1, -1), names)
save(fig, "Selection")
