"""Draw the seven main figures and 21 supplementary figures from archived tables."""

from pathlib import Path
import os, re, sys
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np, pandas as pd
from matplotlib import font_manager

root = Path(__file__).resolve().parent
os.chdir(root)
out = root.parent / "charts"
out.mkdir(exist_ok=True)
blue = "#185675"
rust = "#994323"
ink = "#20272B"
face = (
    "Arial"
    if any(t.name == "Arial" for t in font_manager.fontManager.ttflist)
    else "Liberation Sans"
)
plt.rcParams.update(
    {
        "font.family": face,
        "font.size": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.titlelocation": "left",
        "axes.titlepad": 11,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "axes.labelpad": 6,
        "lines.linewidth": 1.05,
        "text.color": ink,
        "axes.edgecolor": ink,
        "axes.labelcolor": ink,
        "axes.unicode_minus": True,
        "legend.frameon": False,
    }
)
made = set()


def finish(name, fig):
    if re.fullmatch("Fig[1-6]", name):
        name = "Fig" + str(int(name[3:]) + 1)
    elif name == "Flow":
        name = "Fig1"
    if name in made:
        raise ValueError(name)
    made.add(name)
    if name == "Graphical_Abstract":
        plt.close(fig)
        return
    if len(sys.argv) > 1 and name not in sys.argv[1:]:
        plt.close(fig)
        return
    for a in fig.axes:
        for loc in ["left", "center", "right"]:
            title = a.get_title(loc=loc)
            if title:
                a.set_title("", loc=loc)
                title = re.sub(r"^([ABCD])\s+", lambda m: "(" + m[1].lower() + ")  ", title)
                a.set_title(title, loc="left", pad=11)
                break
        for l in a.lines:
            if 0.74 <= l.get_linewidth() < 1.4:
                l.set_linewidth(1.05)
            if l.get_marker() in ["o", "s", "D", "^"] and 3.7 < l.get_markersize() <= 5.6:
                l.set_markersize(4.8)
        for s in a.spines.values():
            s.set_linewidth(0.65)
        for t in a.texts:
            t.set_text(re.sub(r"^([ABCD])   ", lambda m: "(" + m[1].lower() + ")  ", t.get_text()))
    for item in fig.findobj(Text):
        item.set_fontfamily(face)
    fig.canvas.draw()
    for iteration in range(3):
        width = fig.get_tightbbox(fig.canvas.get_renderer()).width + 0.20
        scale = width / (165 / 25.4)
        for obj in fig.findobj(Text):
            obj.set_fontsize(8.0 * scale)
        for a in fig.axes:
            for item in (a.xaxis.label, a.yaxis.label):
                item.set_fontsize(8.35 * scale)
            a.tick_params(axis="both", labelsize=8.0 * scale)
            a._left_title.set_fontsize(8.9 * scale)
            a._left_title.set_fontweight("bold")
            for t in a.texts:
                if name in ("Fig2", "FigS1", "FigS12", "FigS13", "Fig7", "FigS17"):
                    t.set_fontsize(8.0 * scale)
        fig.canvas.draw()
    print(name, round(width, 2), flush=True)
    for ext, dpi in [("png", 450), ("pdf", 650), ("svg", 650)]:
        fig.savefig(out / (name + "." + ext), dpi=dpi, bbox_inches="tight", pad_inches=0.10)
    if name != "Fig5":
        import io

        stream = io.BytesIO()
        fig.savefig(stream, format="eps", dpi=800, bbox_inches="tight", pad_inches=0.10)
        (out / (name + ".eps")).write_bytes(stream.getvalue())
    else:
        from PIL import Image, ImageCms
        from io import BytesIO

        stream = BytesIO()
        fig.savefig(
            stream,
            format="png",
            dpi=round(650 * (165 / 25.4) / width),
            bbox_inches="tight",
            pad_inches=0.10,
        )
        stream.seek(0)
        pic = Image.open(stream).convert("RGB")
        pic.save(out / (name + ".tif"), compression="tiff_lzw", dpi=(650, 650))
    plt.close(fig)


from matplotlib.ticker import NullLocator
from matplotlib.lines import Line2D


def trees():
    os.chdir("phylogeny")

    def save(k):
        finish({"Occupancy_tree": "Fig4", "Balance": "FigS6"}[k], plt.gcf())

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
            100 * s.occupancy,
            s.edges,
            c=blue,
            alpha=0.09,
            s=2.4,
            edgecolors="none",
            rasterized=True,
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
    names = [n.replace("&", " and ") for n in names]
    for t in [-0.1, 0.1]:
        a.axvline(t, ls=":", c=".55", lw=0.8)
    a.axvline(0, c="k", lw=0.6)
    for i, r in v.iterrows():
        a.plot([r.std_before, r.std_after], [i, i], c=".65", lw=1)
        a.plot(
            r.std_before, i, "o", mfc="white", mec="k", ms=5, label="Unweighted" if i == 0 else None
        )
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


trees()
os.chdir(root)


def cohort():
    os.chdir("forecast")

    def save(k):
        finish("Fig" + {1: "S17", 2: "S7", 4: "S12", 5: "S13"}.get(k, k), plt.gcf())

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
        xlim=(2017.5, 2025.5),
        ylim=(0, 1000),
        xticks=c.index,
        ylabel="Species with a first assembly",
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
                    -0.64,
                    y0,
                    heading,
                    transform=ax.get_yaxis_transform(),
                    weight="bold",
                    va="center",
                )
            for i, (lab, k) in enumerate(zip(names, mods)):
                y = y0 - i - 1
                s = e.loc[k, term]
                assert s.reliable and s.lo > 0.82 and s.hi < 2.33
                ax.plot([s.lo, s.hi], [y, y], c=ink)
                ax.plot(s.ratio, y, "o" if not j else "s", color=blue if not j else ink, ms=5)
                if not j:
                    ax.text(
                        -0.025, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center"
                    )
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
        m = (
            data(f)
            .query("start==1991 and end==2015")
            .merge(db[~db.name.duplicated(False)], on="name")
        )
        names = []
        for i, flag in enumerate([False, True]):
            s = m[m.year.le(2025) == flag].cells / m.sampled.iloc[0] * 100
            ax.scatter(
                i + np.random.default_rng(i).uniform(-0.23, 0.23, len(s)),
                s,
                color=blue if flag else ".45",
                s=12,
                alpha=1,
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
        zip(
            ["Cat", "RF", "XGB", "LR"],
            ["CatBoost", "RF", "XGBoost", "Logistic"],
            ["o", "s", "^", "D"],
        )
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

    def read5(k):
        return pd.read_csv("../diet_breadth/" + k + ".csv")

    def axes(ax, l):
        ax.set_yticks(range(len(l))[::-1], l)
        ax.set_ylim(-0.55, len(l) - 0.45)
        ax.tick_params(axis="y", length=0, pad=5)

    def ci(ax, y, r, c=blue):
        ax.plot([r.lo, r.hi], [y, y], lw=1.4, c=c)
        ax.plot(r.point, y, "o", ms=5, c=c)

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
                    r.point,
                    y,
                    ["s", "o"][j],
                    mfc="white" if j else blue,
                    mec=ink if j else blue,
                    ms=4,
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
            v, 3 - i + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), s=9, c="#648da2"
        )
        b.plot(q[q.omitted == "none"].pct.iloc[0], 3 - i, "D", ms=6, c=rust)
    b.set(xlim=(-16, -3), xlabel="Deviation from expected edges (%)")
    save("S8")


cohort()
os.chdir(root)


def traits():
    def save(k, f):
        finish("FigS11" if k == "Fig3" else k, f)

    d = pd.read_csv("traits/effects.csv")
    g = pd.read_csv("figure3_groups.csv").rename(
        columns={
            "eligible": "n",
            "with_assembly": "released",
            "all_mean_pct": "all",
            "assembly_mean_pct": "subset",
            "low95": "low",
            "high95": "high",
        }
    )

    def dot(ax, y, v, fill=True):
        ax.plot([v.low, v.high], [y, y], color=ink, lw=1)
        ax.plot(v.estimate, y, "o", mfc=blue if fill else "white", mec=blue, ms=5)

    def hd(ax, s):
        ax.set_title(s, loc="left", fontsize=10, pad=12, fontweight="bold")

    def forest(a):
        a.axvline(0, color="#777777", lw=0.7, ls="--", zorder=-1)

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 4.65), gridspec_kw={"width_ratios": [1.28, 1]})
    fig.subplots_adjust(left=0.31, wspace=0.21)
    labs = []
    ys = []
    for i, (key, lab) in enumerate(
        zip(
            ["Monophagous", "Oligophagous (Genus)", "Oligophagous (Family)", "Polyphagous"],
            ["Monophagous", "One host genus", "One host family", "Polyphagous"],
        )
    ):
        y = 10 - i * 3.15
        a.text(-0.79, y + 0.73, lab, transform=a.get_yaxis_transform(), weight="bold", fontsize=9)
        for j in range(2):
            v = g[(g.diet == key) & (g.habitats == ["One", "Several"][j])].iloc[0]
            u = y - j
            labs.append(("One" if not j else "Several") + f"    {v.released}/{v.n}")
            ys.append(u)
            a.plot([v["all"], v.subset], [u, u], color="#555555", lw=1)
            a.plot(v["all"], u, "o", mfc="white", mec=ink, ms=5)
            a.plot(v.subset, u, "o", color=blue, ms=5)
            dot(b, u, v)
    for ax in [a, b]:
        ax.set_ylim(-1.25, 11.2)
    a.set(
        yticks=ys,
        yticklabels=labs,
        xticks=[10, 20, 30, 40],
        xlim=(7, 45),
        xlabel="Mean occupancy (%)",
    )
    b.set(yticks=[], xticks=[0, 5, 10, 15], xlim=(-3, 17), xlabel="Difference (percentage points)")
    forest(b)
    hd(a, "(a)   Mean site occupancy")
    hd(b, "(b)   Excess occupancy")
    a.text(-0.79, 1.04, "Habitats      n/N", transform=a.transAxes, fontsize=9)
    save("Fig2", fig)
    fig, ax = plt.subplots(figsize=(6.95, 3.5))
    fig.subplots_adjust(left=0.41)
    for i, k in enumerate(["specificity", "broad", "multi", "migrant", "winter"]):
        for j, m in enumerate(["shift", "within"]):
            v = d[(d.test == k) & (d.metric == m)].iloc[0]
            dot(ax, 4 - i + 0.13 - j * 0.26, v, j == 1)
    ax.set(
        yticks=range(4, -1, -1),
        yticklabels=[
            "Larval diet",
            "Breeding habitat breadth",
            "Generations per year",
            "Immigration status",
            "Overwintering stage",
        ],
        xlim=(0, 9),
        ylim=(-0.48, 4.57),
        xlabel="Excess mean occupancy (percentage points)",
    )
    for j, txt in enumerate(["Observed", "Standardised"]):
        ax.plot([], [], "o", mfc=blue if j else "white", mec=blue, label=txt, ms=5)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False)
    save("Fig3", fig)
    fig, ax = plt.subplots(figsize=(7.1, 3.2))
    fig.subplots_adjust(left=0.43)
    for i, k in enumerate(["FI", "FI_common", "FI_2011_15", "FI_nonGB", "FI_nonDToL"]):
        dot(ax, 4 - i, d[(d.test == k) & (d.metric == "shift")].iloc[0])
    ax.set(
        yticks=range(4, -1, -1),
        yticklabels=[
            "All 14 sites",
            "Eight long-running sites",
            "2011–2015 only",
            "No British study species",
            "No DToL releases",
        ],
        xticks=[-10, -5, 0, 5, 10],
        xlim=(-11, 12),
        ylim=(-0.5, 4.5),
        xlabel="Excess site incidence (percentage points)",
    )
    forest(ax)
    save("FigS9", fig)
    m = pd.read_csv("traits/mix.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.4), sharey=True)
    fig.subplots_adjust(wspace=0.18)
    for ax, k, t in zip(
        axes,
        ["occupancy", "diet_contrast"],
        ["(a)   Mean occupancy (%)", "(b)   Diet contrast (points)"],
    ):
        z = m[m.metric == k]
        p = z.DToL_share * 100
        ax.errorbar(
            p,
            z.estimate,
            yerr=[z.estimate - z.low, z.high - z.estimate],
            fmt="o",
            ms=4,
            color=ink,
            mfc="white",
            lw=0.9,
            capsize=2,
        )
        ax.plot(p.iloc[3], z.estimate.iloc[3], "o", color=blue, ms=5, zorder=6)
        ax.set(xticks=[0, 25, 50, 75, 100], xlabel="DToL share (%)", ylim=(0, 35))
        ax.spines["left"].set_visible(True)
        hd(ax, t)
    save("FigS10", fig)


traits()
os.chdir(root)


def strategies():
    save = finish
    r = Path("geography/results")
    s = pd.read_csv(r / "strategies.csv").query("fold=='pooled' and k==135").set_index("method")
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 4.3), sharey=True)
    fig.subplots_adjust(left=0.32, wspace=0.23)
    for a, k, m, h, lim, ticks in zip(
        axes,
        ["wasserstein", "bottom10_coverage", "new_edges"],
        [1, 100, 1],
        [
            "(a)   Distance\n(points)",
            "(b)   Lowest decile\ncovered (%)",
            "(c)   New edges\n(count)",
        ],
        [12, 70, 350],
        [[0, 4, 8, 12], [0, 20, 40, 60], [0, 100, 200, 300]],
    ):
        for i, name in enumerate(
            [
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
        ):
            y = [11, 10, 9, 7.5, 6.5, 5.5, 4, 3, 1.5, 0.5][i]
            v = s.loc[name, k] * m
            a.plot([0, v], [y] * 2, color="#999999", lw=0.8)
            a.plot(v, y, "D" if i == 0 else "o", color=ink if i < 2 else blue, ms=4.6)
        a.set(
            xlim=(-0.01 * lim, lim),
            xticks=ticks,
            yticks=[11, 10, 9, 7.5, 6.5, 5.5, 4, 3, 1.5, 0.5],
            yticklabels=[
                "Observed",
                "Random",
                "Release propensity",
                "Family quotas",
                "Ecological quotas",
                "Branch gain",
                "Record counts",
                "Predicted occupancy",
                "Counts + groups + tree",
                "Prediction + groups + tree",
            ],
            ylim=(-0.3, 11.8),
        )
        a.set_title(h, fontsize=9, pad=8)
    save("Fig5", fig)
    u = pd.read_csv(r / "holdout.csv").groupby(["split", "combined", "model"]).W.mean().unstack()
    fig, aa = plt.subplots(1, 2, figsize=(7, 3.65), sharey=True)
    fig.subplots_adjust(bottom=0.2, wspace=0.21)
    for j, a in enumerate(aa):
        v = u.xs(j, level="combined")
        lim = max(u.max()) + 0.25
        a.plot([0, lim], [0, lim], ls="--", color=ink, lw=0.7)
        a.scatter(v.GBIF, v.ML, s=14, edgecolor=blue, facecolor="white")
        a.set(xlim=(0, lim), ylim=(0, lim), xlabel="Record counts (points)")
        a.spines["left"].set_visible(True)
        a.set_title(["(a)   Balance alone", "(b)   With groups and tree"][j], fontsize=9.5)
    aa[0].set_ylabel("Predicted occupancy (points)")
    save("FigS14", fig)


strategies()
os.chdir(root)


def regional():
    save = finish

    def r(k):
        return pd.read_csv("sensitivity/results/" + k + ".csv")

    f, axes = plt.subplots(1, 2, figsize=(7.65, 4.25), sharey=True)
    f.subplots_adjust(left=0.295, wspace=0.17, top=0.83)
    geo = pd.read_csv("geography/audit_geo.csv").query(
        "start==2018 and source!='prior_datasets' and variable!='paired_difference'"
    )
    g = pd.read_csv("geography/results/rerank.csv").query(
        "test!='legacy' and measure!='difference'"
    )
    Y = [7, 6, 4, 3, 1, 0]
    for j, (ax, df, hd) in enumerate(
        zip(
            axes,
            [geo, g],
            ["(a)   Released minus eligible\n2018–2025", "(b)   DToL minus ERGA\n2024–2025"],
        )
    ):
        ax.axvline(0, color="#777", ls="--", lw=0.7)
        for i, (_, v) in enumerate(df.iterrows()):
            y = Y[i]
            ax.plot([v.lo, v.hi], [y, y], color=ink, lw=1)
            ax.plot(v.iloc[-4], y, "o", ms=5.5, mec=blue, mfc="white" if i % 2 else blue)
        ax.set(
            yticks=Y,
            yticklabels=[
                "UK records",
                "26 other countries",
                "British atlas squares",
                "Irish atlas squares",
                "British occupancy",
                "Finnish trap incidence",
            ],
            ylim=(-0.65, 7.65),
            xlabel="Percentile points",
            xlim=[(-1, 12), (-5, 42)][j],
            xticks=[[0, 3, 6, 9, 12], [0, 10, 20, 30, 40]][j],
        )
        ax.set_title(hd, fontsize=9.5, pad=9)
    save("Fig3", f)
    h = r("frontier")
    s = r("strict_frontier").query("mult==1")
    f, aa = plt.subplots(1, 2, figsize=(7.7, 3.65), sharey=True)
    f.subplots_adjust(wspace=0.14, left=0.12)
    for i, (a, t, lab) in enumerate(
        zip(
            aa,
            [h[h.proxy.isin(["ML", "GBIF"])], s],
            ["(a)   Regional data included", "(b)   Local datasets excluded"],
        )
    ):
        a.scatter(t.W, t.edges, edgecolor="#888", facecolor="white", lw=0.6, s=14)
        v = t[t.front].sort_values("W")
        a.plot(v.W, v.edges, ".-", lw=0.8, ms=4, color=blue)
        b = t.query("eco==rec==phy==1")
        if not i:
            b = b[b.proxy == "ML"]
        a.scatter(b.W, b.edges, marker="D", s=20, color=rust, zorder=4)
        a.scatter([5.023], [225.904], marker="x", s=28, color=ink)
        a.scatter([6.593], [236], marker="s", s=20, color=ink)
        a.text(5.02, 232, "Random", ha="center", fontsize=8)
        a.text(6.55, 242, "Observed", ha="center", fontsize=8)
        a.set(
            xlim=(1.4, 7.3),
            ylim=(207, 340),
            xlabel="Occupancy distance (points)",
            xticks=[2, 3, 4, 5, 6, 7],
        )
        a.set_title(lab, fontsize=9.5)
    aa[0].set_ylabel("New tree edges")
    save("Fig6", f)
    f, aa = plt.subplots(1, 2, figsize=(7.5, 4.2), sharey=True)
    f.subplots_adjust(left=0.37, wspace=0.16)
    z = (
        r("accuracy")
        .query("fold=='all'")
        .set_index("scenario")
        .loc[
            [
                "original",
                "remove_NMRS",
                "no_BI_dataset",
                "countries_2017",
                "countries_1999",
                "EU26_2017",
                "EU26_1999",
                "no_GBIF",
            ]
        ]
    )
    for a, col, lab in zip(
        aa, ["rho", "MAE"], ["(a)   Spearman correlation", "(b)   Mean absolute error"]
    ):
        for i, val in enumerate(z[col]):
            a.plot([0, val], [7 - i] * 2, lw=0.7, color="#999")
            a.plot(val, 7 - i, "o", ms=5, color=blue)
        a.set(
            xlim=(0, 1 if col == "rho" else 21),
            yticks=list(range(7, -1, -1)),
            yticklabels=[
                "Original",
                "Without NMRS dataset",
                "Without local datasets",
                "Country counts to 2017",
                "Country counts to 1999",
                "Other 26 countries to 2017",
                "Other 26 countries to 1999",
                "Without GBIF",
            ],
            xlabel="Correlation" if col == "rho" else "Percentage points",
        )
        a.set_title(lab, fontsize=9)
    save("FigS15", f)
    f, aa = plt.subplots(1, 2, figsize=(7.5, 3.75))
    f.subplots_adjust(wspace=0.32, bottom=0.31)
    cost = r("costs").query("basis=='true_tail'")
    for i, (name, lab, col, mark) in enumerate(
        [
            ("random", "Random", ink, "x"),
            ("ML", "Original forest", blue, "o"),
            ("strict", "Forest without local datasets", rust, "s"),
        ]
    ):
        if i == 2:
            t = s2 = r("strict_frontier").query("eco==rec==phy==1")
        else:
            t = pd.concat([h, cost]).query("proxy==@name and eco==rec==phy")
        for a, k, hd in zip(
            aa, ["W", "added"], ["(a)   Occupancy distance (points)", "(b)   Species added"]
        ):
            a.plot(range(4), t[k].values, marker=mark, ms=4.5, lw=1, color=col, label=lab)
            a.set(xticks=range(4), xticklabels=["1×", "2×", "5×", "10×"], xlabel="Relative cost")
            a.set_title(hd, fontsize=9)
            a.spines["left"].set_visible(True)
            a.tick_params(axis="y", length=3)
    f.legend(
        *aa[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=8.5
    )
    save("FigS16", f)


regional()
os.chdir(root)


def frontiers():
    def save(f, k):
        finish(k, f)

    def read(k):
        return pd.read_csv("collection_growth/results/" + k + ".csv")

    f, aa = plt.subplots(1, 3, figsize=(7.7, 3))
    f.subplots_adjust(wspace=0.48)
    h = read("trees")
    for i, (ax, k, lab) in enumerate(
        zip(
            aa,
            ["expanded", "taxonomy", "core_partial"],
            ["(a)  Expanded tree", "(b)  Taxonomy", "(c)  Partial core tree"],
        )
    ):
        r = h[h.tree == k]
        u = r[r[k + "_front"]].sort_values("W")
        ax.scatter(r.W, r[k], facecolor="white", edgecolor="#888", lw=0.5, s=12)
        ax.plot(u.W, u[k], ".-", color=blue, lw=0.8, ms=4)
        for ref, marker, col in [("actual", "s", rust), ("random", "x", ink)]:
            b = h[h.proxy == ref]
            ax.scatter(b.W, b[k], color=col, marker=marker, s=18)
        ax.set(xlabel="Distance (points)", xticks=[2, 4, 6])
        ax.set_title(lab, fontsize=9)
    aa[0].set_ylabel("New units represented")
    save(f, "FigS18")
    f, (x, y) = plt.subplots(1, 2, figsize=(7.5, 3.2), sharey=True)
    f.subplots_adjust(wspace=0.16, left=0.34)
    o = (
        read("oracle_summary")
        .set_index("rule")
        .loc[
            [
                "actual",
                "excluded_combined",
                "excluded_swap",
                "forest_combined",
                "forest_swap",
                "oracle_combined",
                "oracle_swap",
                "exact_W",
            ]
        ]
    )
    for ax, k, lab in [(x, "W", "(a)   Distance (points)"), (y, "edges", "(b)   New edges")]:
        ax.set_title(lab, fontsize=9)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.scatter(o[k], range(8), color=[ink, blue, blue, blue, blue, rust, rust, rust], s=17)
        ax.set_ylim(7.55, -0.55)
    x.set(
        yticks=range(8),
        yticklabels=[
            "Observed",
            "Forest, local sources removed",
            "Same forest with exchanges",
            "Original forest",
            "Original with exchanges",
            "Known occupancy",
            "Known with exchanges",
            "Minimum distance",
        ],
        xlim=(0, 7),
    )
    y.set_xlim(190, 330)
    save(f, "FigS19")


frontiers()
os.chdir(root)


def timing():
    def save(f, k):
        finish(k, f)

    def get(n):
        return pd.read_csv(f"../data/supplement/Data_S{n}.csv")

    q = pd.read_csv("collection_growth/results/funnel.csv")
    a = get(16).tail(5)
    g = get(21).query("baseline==2023 and metric=='W'")
    f, ((x, y), (z, t)) = plt.subplots(2, 2, figsize=(7.45, 5.9))
    f.subplots_adjust(wspace=0.36, hspace=0.64)
    for ax, r, n, title, co in [
        (x, q.study, q.name, "(a)   Included in the study", ink),
        (y, q.released, q.study, "(b)   Assembly among those included", blue),
    ]:
        v = 100 * r / n
        ax.plot(q.q, v, "o", color=co)
        ax.vlines(q.q, 0, v, color=co, lw=1)
        for j, h, b, c in zip(q.q, v, r, n):
            ax.text(j, h + 5, f"{b}/{c}", ha="center", fontsize=7.5)
        ax.set(
            xticks=[1, 2, 3, 4],
            xticklabels=["I", "II", "III", "IV"],
            ylim=(0, 105),
            xlim=(0.5, 4.5),
            ylabel="Species (%)",
            xlabel="Atlas range quartile",
        )
        ax.set_title(title, fontsize=9.3)
    for label, key, co, marker in [
        ("With assemblies", "mean_in", blue, "o"),
        ("Without assemblies", "mean_out", rust, "s"),
    ]:
        z.plot(
            a.year,
            get(28).query("endpoint=='any'")[key],
            color=co,
            marker=marker,
            label=label,
            ms=4,
            lw=1.1,
        )
    z.axhline(27.3288, color="#666666", ls=":", lw=0.9)
    z.legend(frameon=False, fontsize=7.4, loc="upper right")
    z.set(
        xticks=a.year,
        ylim=(10, 62),
        xlim=(2020.6, 2025.4),
        xlabel="End of year",
        ylabel="Mean site occupancy (%)",
    )
    z.set_title("(c)   Species with and without genomes", fontsize=9.1)
    t.plot([0], [g.observed.iloc[0]], "s", color=rust)
    t.errorbar(
        [1, 2, 3],
        g["mean"],
        yerr=[g["mean"] - g.lo, g.hi - g["mean"]],
        ls="none",
        marker="o",
        color=blue,
        capsize=3,
        lw=1,
    )
    t.set(
        xticks=range(4),
        xticklabels=["Observed", "Random", "Family", "Ecology"],
        ylim=(3.85, 7),
        xlim=(-0.55, 3.55),
        xlabel="Choice of 135 additions",
        ylabel="Occupancy distance (points)",
    )
    t.set_title("(d)   Distance from the species pool", fontsize=9.1)
    save(f, "Fig1")
    f, (x, y) = plt.subplots(1, 2, figsize=(7.45, 3.0))
    f.subplots_adjust(wspace=0.42)
    v = get(28)
    for key, n, co, sty in [
        ("any", "Any assembly", ink, "o-"),
        ("first_chrom", "First chromosome assembly", blue, "x--"),
        ("first_day", "Chromosome on day one", rust, "s-"),
    ]:
        b = v[v.endpoint == key]
        x.plot(b.year, b.cumulative, sty, color=co, ms=4, lw=1.1, label=n)
    x.set(
        xticks=range(2021, 2026), xlabel="End of year", ylabel="Cumulative species", ylim=(0, 410)
    )
    x.set_title("(a)   Timing of releases", fontsize=9)
    x.legend(loc="upper left", bbox_to_anchor=(-0.16, -0.24), frameon=False, fontsize=7.5)
    b = get(29).iloc[[0, 2, 1]]
    y.errorbar(
        np.arange(3) - 0.08,
        b.expected,
        yerr=[b.expected - b.lo, b.hi - b.expected],
        color=blue,
        capsize=3,
        marker="o",
        ms=4,
        ls="none",
        label="Random additions",
    )
    y.plot(np.arange(3) + 0.08, b.W, "s", color=rust, ms=4, label="Observed")
    y.set(
        xlim=(-0.42, 2.42),
        xticks=range(3),
        xticklabels=["Any", "First chrom.", "Day one"],
        ylabel="Occupancy distance (points)",
        ylim=(3.8, 8),
    )
    y.set_title("(b)   Collection in 2025", fontsize=9)
    y.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.03, -0.24), fontsize=7.5)
    save(f, "FigS20")
    f, aa = plt.subplots(1, 2, figsize=(7.65, 3.35))
    f.subplots_adjust(wspace=0.37, left=0.18)
    for j, (ax, key, lab) in enumerate(
        zip(aa, ["pp", "atlas"], ["(a)   Site occupancy", "(b)   Atlas squares"])
    ):
        b = get(31).query("metric==@key")
        i = np.arange(len(b))[::-1]
        ax.errorbar(
            b.expected,
            i,
            xerr=[b.expected - b.low, b.high - b.expected],
            color=blue,
            capsize=2,
            fmt="o",
            ms=4,
            lw=1,
        )
        ax.plot(b.observed, i, "s", color=rust, ms=4)
        ax.set(
            yticks=i,
            yticklabels=[str(k) for k in b.N],
            ylim=(-0.6, len(b) - 0.4),
            xlabel=["Distance (percentage points)", "Distance (squares)"][j],
        )
        ax.set_title(lab, fontsize=9)
    aa[0].set_ylabel("Species in pool")
    save(f, "FigS21")
    f, b = plt.subplots(figsize=(6.4, 2.55))
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y", length=0)
    r = get(31).iloc[0]
    b.plot(r.observed, 1, "s", color=rust, ms=7)
    b.errorbar(
        r.expected,
        0,
        xerr=[[r.expected - r.low], [r.high - r.expected]],
        color=blue,
        capsize=4,
        fmt="o",
        ms=7,
    )
    for k, val in [(1, r.observed), (0, r.expected)]:
        b.text(val, k + 0.23, f"{val:.2f}", ha="center", fontsize=10)
    b.set(
        yticks=[1, 0],
        yticklabels=["Observed additions", "Random additions"],
        xticks=[4, 4.5, 5, 5.5, 6, 6.5, 7],
        xlim=(3.8, 7.05),
        ylim=(-0.45, 1.62),
        xlabel="Distance from the study pool (occupancy percentage points)",
    )
    b.set_title("Genome coverage of British moths after 135 additions", fontsize=10)
    save(f, "Graphical_Abstract")


timing()
os.chdir(root)

from sample_diagram import draw

finish("Flow", draw())
assert made == {"Fig" + k for k in "1234567"} | {"FigS" + str(i) for i in range(1, 22)} | {
    "Graphical_Abstract"
}, made
