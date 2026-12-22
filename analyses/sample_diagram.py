"""Figure 1. Study samples and their overlap."""

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd


def draw():
    residents = pd.read_csv("../data/supplement/Data_S12.csv")
    diets = pd.read_csv("../data/supplement/Data_S33.csv")
    assert residents.residentGB.sum() == 741 and residents.match606.sum() == 606
    assert (residents.residentGB & residents.match606).sum() == 590
    assert (residents.residentGB & residents.study).sum() == 560
    assert diets.in_main.sum() == 565 and diets.query("in_main==1").release.sum() == 364
    assert residents.loc[residents.match606, "single"].notna().sum() == 589
    assert len(diets) == 578 and diets.release.sum() == 374
    blue, rust, grey = "#185675", "#994323", "#44535b"
    fig = plt.figure(figsize=(6.4, 5.85))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")

    def box(x, y, width, label, detail, color=blue):
        ax.add_patch(
            Rectangle(
                (x - width / 2, y - 5.6), width, 11.2, facecolor="white", edgecolor=color, lw=0.85
            )
        )
        ax.text(x, y + 1.95, label, ha="center", va="center", color=color, weight="bold")
        ax.text(x, y - 2.05, detail, ha="center", va="center")

    def line(x, y, X, Y):
        ax.plot([x, X], [y, Y], lw=0.85, color=grey)

    def down(x, y, end):
        ax.annotate(
            "",
            (x, end),
            (x, y),
            arrowprops=dict(arrowstyle="-|>", color=grey, shrinkA=0, shrinkB=0, lw=0.9),
        )

    box(
        50,
        93,
        74,
        "895 British macromoths in the trait dataset",
        "741 residents and 154 outside the residency definition",
        grey,
    )
    down(50, 87.4, 80.6)
    box(
        50,
        75,
        74,
        "606 with occupancy estimates and a trait match",
        "590 residents and 16 other species",
        grey,
    )

    line(50, 69.4, 50, 66)
    line(24.5, 66, 75.5, 66)
    for x in (24.5, 75.5):
        down(x, 66, 62.6)
    box(24.5, 57, 47, "589 with habitat data", "277 in one habitat, 312 in several")
    box(75.5, 57, 47, "578 with diet data", "374 with assemblies", rust)
    down(24.5, 51.4, 41.6)
    line(63, 51.4, 63, 46.5)
    line(63, 46.5, 38, 46.5)
    down(38, 46.5, 41.6)
    down(75.5, 51.4, 41.6)
    box(24.5, 36, 47, "565 with both traits", "560 residents and 5 others")
    box(75.5, 36, 47, "391 monophages or polyphages", "82 monophages and 309 polyphages", rust)
    for x in (24.5, 75.5):
        down(x, 30.4, 21.6)
    box(24.5, 16, 47, "563 on the expanded tree", "227 with genomes by 2023, 336 candidates")
    box(75.5, 16, 47, "383 with estimates in all five periods", "259 with assemblies", rust)
    ax.text(
        24.5, 5, "Collection growth and species selection", ha="center", weight="bold", color=blue
    )
    ax.text(75.5, 5, "Diet contrasts through time", ha="center", weight="bold", color=rust)
    return fig
