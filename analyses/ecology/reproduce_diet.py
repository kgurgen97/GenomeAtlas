"""Reproduce British moth diet comparisons. Run python reproduce_diet.py next to Data_S33.csv."""

from pathlib import Path
from statistics import NormalDist
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
df = pd.read_csv(root / "Data_S33.csv")
classes = ["Monophagous", "Oligophagous (Genus)", "Oligophagous (Family)", "Polyphagous"]
ends = [classes[0], classes[-1]]
periods = ["occ_" + str(y) for y in range(1991, 2012, 5)]
assert df.id.is_unique and len(df) == 578 and df.genus.nunique() == 313
assert df.release.isin([0, 1]).all() and df.release.sum() == 374
assert set(df.diet) == set(classes) and df.occ_2011.between(0, 100).all()
output = []


def summary(sample, metric, values):
    """First row is the original sample. Percentile limits exclude that row."""
    low, high = np.nanpercentile(values[1:], [2.5, 97.5])
    output.append([sample, metric, values[0], low, high])


def estimates(data, labels, column="occ_2011", draws=3999, seed=860, cluster="genus"):
    # Paired bootstrap: use the same genus multiplicity in both collections.
    codes, units = pd.factorize(data[cluster], sort=False)
    n = len(units)
    rng = np.random.default_rng(seed)
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), draws)])
    groups = (data.diet.to_numpy()[:, None] == np.array(labels)).astype(float)

    def aggregate(mask):
        count = np.zeros((n, len(labels)))
        total = np.zeros_like(count)
        np.add.at(count, codes, groups * mask)
        np.add.at(total, codes, groups * mask * data[column].to_numpy()[:, None])
        sizes = weights @ count
        with np.errstate(invalid="ignore", divide="ignore"):
            return sizes, (weights @ total) / sizes

    return aggregate(1) + aggregate(data.release.to_numpy()[:, None])


def contrasts(data, tag, column="occ_2011", cluster="genus"):
    _, a, _, b = estimates(data, ends, column, cluster=cluster)
    summary(tag, "difference_change_pp", (b[:, 1] - b[:, 0]) - (a[:, 1] - a[:, 0]))
    r, s = a[:, 1] / a[:, 0], b[:, 1] / b[:, 0]
    summary(tag, "ratio_change_percent", 100 * (s / r - 1))
    if tag == "main":
        summary(tag, "ratio_all", r)
        summary(tag, "ratio_released", s)


n, a, k, b = estimates(df, classes)
for j, label in enumerate(classes):
    print(label, int(n[0, j]), int(k[0, j]), round(a[0, j], 3), round(b[0, j], 3))
    summary(label, "all_pp", a[:, j])
    summary(label, "released_pp", b[:, j])
    summary(label, "shift_pp", b[:, j] - a[:, j])
p = n / n.sum(axis=1, keepdims=True)
q = k / k.sum(axis=1, keepdims=True)
summary("four classes", "composition_pp", ((q - p) * (a + b) / 2).sum(axis=1))
summary("four classes", "within_pp", ((q + p) * (b - a) / 2).sum(axis=1))

pair = df[df.diet.isin(ends)]
fixed = pair.dropna(subset=periods)
assert (len(pair), pair.release.sum(), pair.genus.nunique()) == (391, 259, 232)
assert len(fixed) == 383 and fixed.release.sum() == 259
contrasts(pair, "main")
contrasts(pair, "family bootstrap", cluster="family")
for family in [7100, 82593]:
    contrasts(pair[pair.family != family], "omit " + str(family))
for col in periods:
    for tag, data in [("available", pair.dropna(subset=[col])), ("common", fixed)]:
        contrasts(data, f"{tag} {col[4:]} n={len(data)}", col)
results = pd.DataFrame(output, columns=["sample", "metric", "estimate", "low95", "high95"])
print(results[results["sample"].isin(["main", "four classes"])].round(4).to_string(index=False))
results.to_csv(root / "diet_estimates.csv", index=False)

# Table S27 uses the full four-class resampling frame and a normal approximation.
_, a, _, b = estimates(df, classes, draws=9999, seed=4878)
delta = (b[:, -1] - b[:, 0]) - (a[:, -1] - a[:, 0])
se = delta[1:].std(ddof=1)
tests = []
for margin in [2, 3, 5]:
    lower = NormalDist().cdf((-margin - delta[0]) / se)
    upper = NormalDist().cdf((delta[0] - margin) / se)
    tests.append([margin, delta[0], se, lower, upper, max(lower, upper)])
test = pd.DataFrame(tests, columns=["margin_pp", "estimate", "se", "p_lower", "p_upper", "p_TOST"])
print(test.round(5).to_string(index=False))
test.to_csv(root / "diet_equivalence.csv", index=False)
