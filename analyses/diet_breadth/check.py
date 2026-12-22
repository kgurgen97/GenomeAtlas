import pandas as pd, numpy as np

read = lambda n: pd.read_csv(n + ".csv")
for name in ["noD", "rolling_noD"]:
    h = read(name)
    assert len(h) == 12 and np.allclose(h.full - h.base, h.delta)
    assert h.query("start==2024").events.eq(1077).all()
r = read("ratios")
p = read("periods")
assert np.allclose(
    p.query("start==2011 and sample=='available'").point,
    r.query(
        "subset=='main' and cluster=='genus' and metric in ['absolute_change','relative_change_pct']"
    ).point,
)
a = read("independent")
for k in ["p", "p_upper"]:
    v = a[k].dropna().sort_values()
    a.loc[v.index, "holm_" + k] = np.minimum(
        1, np.maximum.accumulate(v.values * np.arange(len(v), 0, -1))
    )
a.to_csv("adjusted.csv", index=False)
print(
    a[a.holm_p.lt(0.05) | a.holm_p_upper.lt(0.05)][
        ["tree", "sample", "match", "holm_p", "holm_p_upper"]
    ]
)
assert len(read("drop_contrast")) == 152
assert read("loo").query("sample=='world'").pct.max() < 0
assert read("loo").query("sample=='GB'").occ_gap_pp.min() > 6
print("OK")
