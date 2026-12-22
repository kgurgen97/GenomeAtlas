"""Appendix S42. Run beside Data_S27.csv. The output is separate from Data S34."""

from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
frame = pd.read_csv(root / "Data_S27.csv").sort_values("pp", kind="quicksort")
assert frame.id.is_unique and len(frame) == 565
x = frame.pp.to_numpy()
assert np.isfinite(x).all() and x.min() >= 0 and x.max() <= 100
year = pd.to_datetime(frame["first"]).dt.year.fillna(9999).to_numpy()
final = year <= 2025
assert final.sum() == 364
steps = np.diff(x)
pool_cdf = np.arange(1, len(x)) / len(x)


def distance(mask):
    # Integral of the absolute empirical CDF difference in occupancy percentage points.
    cdf = mask.cumsum(axis=1)[:, :-1] / mask.sum(axis=1)[:, None]
    return np.abs(cdf - pool_cdf) @ steps


observed = distance(final[None, :])[0]
rng = np.random.default_rng(732)
rows = []
for start in range(2021, 2025):
    old = year <= start
    candidates = np.flatnonzero(~old)
    k = int(final.sum() - old.sum())
    simulated = []
    for _ in range(40):
        # Independent random ranks give uniform subsets without replacement.
        scores = rng.random((500, len(candidates)))
        chosen = np.argpartition(scores, k - 1, axis=1)[:, :k]
        mask = np.tile(old, (500, 1))
        mask[np.arange(500)[:, None], candidates[chosen]] = True
        simulated.append(distance(mask))
    w = np.concatenate(simulated)
    low, high = np.quantile(w, [0.025, 0.975])
    tail = int((w >= observed).sum())
    rows.append(
        [
            start,
            old.sum(),
            len(candidates),
            k,
            observed,
            w.mean(),
            low,
            high,
            observed - w.mean(),
            len(w),
            tail,
            (tail + 1) / (len(w) + 1),
        ]
    )
result = pd.DataFrame(
    rows,
    columns=[
        "baseline",
        "retained",
        "eligible",
        "added",
        "observed_W",
        "mean_W",
        "low95",
        "high95",
        "excess_W",
        "draws",
        "upper_count",
        "p_upper",
    ],
)
print(result.to_string(index=False))
result.to_csv(root / "baseline_results.csv", index=False)
