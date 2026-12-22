"""Compare field counts and forest predictions on genera excluded from training."""

from common import *
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from scipy.stats import wasserstein_distance

tree_paths = paths("labelled_supertree")
moths = z[z.id.isin(tree_paths)].copy().sort_values("id").reset_index(drop=True)
features = ["natBI", "natEU", "natRest", "pub", "common", "altname", "synonyms"]
prior = set().union(*(tree_paths[taxon] for taxon in c[c.year < 2024].id if taxon in tree_paths))
rows = []
for split_id, (train_rows, test_rows) in enumerate(
    GroupShuffleSplit(n_splits=50, test_size=0.4, random_state=307).split(moths, groups=moths.genus)
):
    train = moths.iloc[train_rows]
    held_out = moths.iloc[test_rows].reset_index(drop=True)
    assert not set(train.genus) & set(held_out.genus)
    held_out["ML"] = (
        RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=5,
            max_features=0.8,
            random_state=50 + split_id,
            n_jobs=1,
        )
        .fit(train[features], train.pp)
        .predict(held_out[features])
    )
    represented = np.where(held_out.year < 2024)[0]
    candidates = np.where(held_out.year >= 2024)[0]
    budget = round(0.4 * len(candidates))
    new_branches = [tree_paths[t] - prior for t in held_out.id]
    ecological_groups = pd.get_dummies(held_out.grp, dtype=float).values
    for tag, col in [("GBIF", "natBI"), ("ML", "ML")]:
        deciles = pd.get_dummies(pd.qcut(held_out[col], 10, duplicates="drop"), dtype=float).values
        for combined in [0, 1]:
            indicators = np.column_stack([deciles, ecological_groups]) if combined else deciles
            # Share tie-breaking seeds across strategies within a split.
            for repeat in range(4):
                rng = np.random.default_rng(119 * split_id + repeat)
                available = np.zeros(len(held_out), bool)
                available[candidates] = True
                seen = set()
                counts = indicators[represented].sum(0)
                target = indicators.mean(0)
                chosen = []
                for j in range(budget):
                    gain = np.array([len(q - seen) for q in new_branches]) if combined else 0
                    priority = indicators @ ((len(represented) + j + 1) * target - counts) + gain
                    priority[~available] = -np.inf
                    choice = rng.choice(np.where(np.abs(priority - priority.max()) < 1e-7)[0])
                    chosen.append(choice)
                    available[choice] = False
                    seen.update(new_branches[choice])
                    counts += indicators[choice]
                collection = np.r_[represented, chosen]
                rare = held_out.pp.values <= held_out.pp.quantile(0.1)
                rows.append(
                    [
                        split_id,
                        tag,
                        combined,
                        repeat,
                        budget,
                        wasserstein_distance(held_out.pp, held_out.pp.values[collection]),
                        len(seen),
                        rare[collection].sum() / rare.sum(),
                        np.abs(
                            ecological_groups[collection].mean(0) - ecological_groups.mean(0)
                        ).sum()
                        / 2,
                    ]
                )
out = pd.DataFrame(rows, columns="split model combined repetition k W edges coverage TV".split())
out.to_csv(O / "holdout.csv", index=False)
for b in [0, 1]:
    t = out[out.combined == b].groupby(["model", "split"])[["W", "edges", "coverage", "TV"]].mean()
    print(b, t.groupby(level=0).mean(), (t.loc["ML"].W < t.loc["GBIF"].W).sum())
