from common import *
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def save(k):
    for f in ["png", "pdf", "svg"]:
        plt.savefig(O / (k + "." + f), bbox_inches="tight", pad_inches=0.15, dpi=350)
    plt.close()


blue = "#16547b"
red = "#a33f18"
h = pd.read_csv(O / "frontier.csv")
s = pd.read_csv(O / "strict_frontier.csv").query("mult==1")
fig, aa = plt.subplots(1, 2, figsize=(9.1, 4.15), sharey=True)
fig.subplots_adjust(wspace=0.18)
for i, (a, f, tit) in enumerate(
    zip(
        aa,
        [h[h.proxy.isin(["ML", "GBIF"])], s],
        ["(a)   Regional records included", "(b)   Local datasets excluded"],
    )
):
    a.scatter(f.W, f.edges, facecolors="white", edgecolors="#969696", s=16, lw=0.7)
    v = f[f.front].sort_values("W")
    a.plot(v.W, v.edges, ".-", color=blue, lw=1, ms=5, label="Non-dominated")
    r = f.query("eco==rec==phy==1")
    if not i:
        r = r[r.proxy == "ML"]
    a.plot(r.W, r.edges, marker="D", color=red, ms=5, ls="none", label="Equal weights")
    a.scatter(5.023, 225.904, c="black", marker="x", s=35)
    a.text(5.02, 232, "Random", ha="center")
    a.scatter(6.593, 236, c="black", marker="s", s=18)
    a.text(6.6, 242, "Observed", ha="center")
    a.set(xlim=(1.42, 7.1), ylim=(205, 340), xlabel="Occupancy distance (percentage points)")
    a.set_title(tit, loc="left", fontsize=10)
aa[0].set_ylabel("New tree edges")
aa[1].legend(frameon=False, loc="center right", bbox_to_anchor=(1, 0.45))
save("Pareto")
u = pd.read_csv(O / "accuracy.csv")
u = u[u.fold == "all"].set_index("scenario")
keys = ["original", "remove_NMRS", "countries_1999", "EU26_2017", "no_BI_dataset", "no_GBIF"]
names = [
    "Original predictors",
    "Without NMRS dataset",
    "Records through 1999",
    "26 countries outside UK and Ireland",
    "No datasets with local records",
    "No GBIF predictors",
]
fig, ax = plt.subplots(figsize=(7.8, 3.4))
fig.subplots_adjust(left=0.43)
for i, j in enumerate(keys):
    value = u.loc[j, "rho"]
    ax.plot([0, value], [5 - i] * 2, color="#aaa", lw=1)
    ax.plot(value, 5 - i, "o", color=blue, ms=6)
    ax.text(value + 0.025, 5 - i, f"{value:.3f}", va="center")
ax.set(
    xlim=(0, 1.1),
    ylim=(-0.6, 5.6),
    yticks=range(5, -1, -1),
    yticklabels=names,
    xlabel="Spearman correlation with observed occupancy",
)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
save("Sources")
