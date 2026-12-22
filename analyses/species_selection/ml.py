"""Measure how much the occupancy predictions depend on shared recording sources."""

from shared import *
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import spearmanr
import json

s = pd.read_csv(D / "facets.csv.gz").merge(
    pd.read_csv(D / "matches.csv")[["id", "skey"]], validate="m:1"
)
meta = pd.read_csv(D / "source_meta.csv").set_index("datasetKey")
s = s[s.id.isin(d.id)]
key = "a86201a4-fa20-44e5-ade2-68ea3563cfa8"
pub = meta.loc[key, "publisher"]
bi = s.groupby("datasetKey").bi.sum()
r = meta.loc[bi.index, ["title", "publisher", "pubDate"]].copy()
r["BI"] = bi
r.sort_values("BI", ascending=False).to_csv(O / "dataset_audit.csv")
print(len(bi), sum(bi > 0), bi[key], bi.sum(), bi[key] / bi.sum(), flush=True)


def totals(a):
    return (
        a.groupby("id")[["all", "bi", "europe"]]
        .sum()
        .reindex(d.id, fill_value=0)
        .reset_index(drop=True)
    )


def features(a):
    t = totals(a)
    return np.log2(
        1
        + np.stack(
            [t.bi, np.maximum(0, t.europe - t.bi), np.maximum(0, t["all"] - t.europe)], axis=1
        )
    )


base = features(s)
assert np.allclose(base, d[["natBI", "natEU", "natRest"]])
bi_codes = ["GB", "IE", "IM", "GG", "JE"]
eu = "AT BE BG CH CZ DE DK EE ES FI FR GR HR HU IT LT LU LV NL NO PL PT RO SE SI SK".split()


def counts(path):
    t = pd.DataFrame({i["id"]: i["country"] for i in map(json.loads, open(D / path))}).T
    assert len(t) == 606
    t = t.reindex(index=d.id, columns=bi_codes + eu).fillna(0)
    return np.log2(1 + np.stack([t[bi_codes].sum(1), t[eu].sum(1)], axis=1))


current = counts("country.jsonl")
early = counts("early.jsonl")
C = d[["pub", "common", "altname", "synonyms"]].to_numpy()
S = {
    "original": base,
    "remove_NMRS": features(s[s.datasetKey != key]),
    "remove_publisher": features(s[~s.datasetKey.isin(meta.index[meta.publisher == pub])]),
    "no_BI_dataset": features(s[~s.datasetKey.isin(bi[bi > 0].index)])[:, 1:],
    "no_BI_column": base[:, 1:],
    "pre2018_published": features(
        s[s.datasetKey.isin(meta.index[meta.pubDate.str[:4].fillna("9999") < "2018"])]
    ),
    "countries_2017": current,
    "countries_1999": early,
    "EU26_2017": current[:, 1:],
    "EU26_1999": early[:, 1:],
    "no_GBIF": np.zeros((N, 0)),
}
rows = []
scores = []
preds = d[["id", "name", "fold", "pp"]].copy()
for tag, arr in S.items():
    F = np.column_stack([arr, C])
    pred = np.zeros(N)
    for fold in [0, 7100, 82593]:
        te = d.fold.values == fold
        model = RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, max_features=0.8, random_state=51, n_jobs=1
        )
        pred[te] = model.fit(F[~te], pp[~te]).predict(F[te])
        scores.append(
            [
                tag,
                str(fold),
                te.sum(),
                spearmanr(pp[te], pred[te]).statistic,
                abs(pp[te] - pred[te]).mean(),
            ]
        )
    if tag == "original":
        assert np.allclose(pred, pd.read_csv(O / "oof.csv").prediction)
    preds[tag] = pred
    scores.append([tag, "all", N, spearmanr(pp, pred).statistic, abs(pp - pred).mean()])
    for key1, wt in [("balanced", (0, 1, 0)), ("combined", (1, 1, 1))]:
        for i in range(40):
            t = order(bins(pred), wt, 100 + i)
            rows.append([tag, key1, i, *metrics(t)])
pd.DataFrame(scores, columns="scenario fold n rho MAE".split()).to_csv(
    O / "accuracy.csv", index=False
)
pd.DataFrame(rows, columns=["scenario", "strategy", "tie"] + labels).groupby(
    ["scenario", "strategy"]
)[labels].mean().reset_index().to_csv(O / "ablations.csv", index=False)
preds.to_csv(O / "predictions.csv", index=False)
