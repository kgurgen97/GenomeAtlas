"""Recreate Fig. 3 values and the eight-group standardisation from Data S12 and S33.
Run with Python, NumPy and pandas. Outputs are separate from the input files.
"""

from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
traits = pd.read_csv(root / "Data_S12.csv")
diet = pd.read_csv(root / "Data_S33.csv")
matched = traits.loc[traits.match606]
assert len(matched) == 606 and matched.single.notna().sum() == 589
assert len(diet) == 578 and diet.name.is_unique
# S12 released is defined only within the main sample. Use S33 for release status.
moths = diet.merge(
    matched[["name", "single", "study"]], how="left", on="name", validate="one_to_one", sort=False
)
assert moths.study.notna().all() and moths.study.eq(moths.in_main).all()
assert moths.single.notna().eq(moths.study).all()
moths = moths[moths.study].copy()
assert len(moths) == 565 and moths.release.sum() == 364 and moths.genus.notna().all()
assert moths.occ_2011.between(0, 100).all() and moths.single.isin([0, 1]).all()
diets = ["Monophagous", "Oligophagous (Genus)", "Oligophagous (Family)", "Polyphagous"]
groups = [(diet_name, flag) for diet_name in diets for flag in [1, 0]]
membership = np.column_stack([(moths.diet == k) & (moths.single == f) for k, f in groups]).astype(
    float
)
assert (membership.sum(axis=1) == 1).all()
occupancy = moths.occ_2011.to_numpy()
released = moths.release.to_numpy()

# Restore the PCG64 state at the start of the joint analysis. The original
# pipeline used seed 27049 for a series of trait analyses before this step.
rng = np.random.Generator(np.random.PCG64(27049))
rng.bit_generator.state = dict(
    bit_generator="PCG64",
    has_uint32=0,
    uinteger=0,
    state=dict(
        state=229311410744124688425975609603747673822, inc=179837927763747464568735433726560631181
    ),
)
codes, labels = pd.factorize(moths.genus, sort=False)
n_genera = len(labels)
draws = rng.multinomial(n_genera, np.full(n_genera, 1 / n_genera), 4999)
# Row zero is the original sample. Pair each resampled genus across subsets.
genus_weights = np.vstack([np.ones(n_genera), draws])[:, codes]


def means(weights):
    counts = weights @ membership
    sums = weights @ (membership * occupancy[:, None])
    group_means = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
    return counts, group_means, (weights @ occupancy) / weights.sum(axis=1)


counts, all_means, all_mean = means(genus_weights)
subset, assembly_means, assembly_mean = means(genus_weights * released)
delta = assembly_means - all_means
raw = assembly_mean - all_mean
shares = counts / counts.sum(axis=1, keepdims=True)
standardised = (shares * delta).sum(axis=1)
retained = 100 * standardised / raw


def summary(x):
    valid = x[1:][np.isfinite(x[1:])]
    return [x[0], *np.percentile(valid, [2.5, 97.5]), len(valid)]


stats = ["estimate", "low95", "high95", "valid_draws"]
rows = []
for i, (category, flag) in enumerate(groups):
    rows.append(
        [
            category,
            "One" if flag else "Several",
            int(counts[0, i]),
            int(subset[0, i]),
            all_means[0, i],
            assembly_means[0, i],
            *summary(delta[:, i]),
        ]
    )
fig = pd.DataFrame(
    rows,
    columns=[
        "diet",
        "habitats",
        "eligible",
        "with_assembly",
        "all_mean_pct",
        "assembly_mean_pct",
        *stats,
    ],
)
result = pd.DataFrame(
    [
        [name, *summary(x)]
        for name, x in [
            ("raw_excess_pp", raw),
            ("standardised_excess_pp", standardised),
            ("retained_percent", retained),
        ]
    ],
    columns=["metric", *stats],
)
fig.to_csv(root / "figure3_groups.csv", index=False)
result.to_csv(root / "ecological_bias.csv", index=False)
print(fig.round(3).to_string(index=False))
print(result.round(4).to_string(index=False))
