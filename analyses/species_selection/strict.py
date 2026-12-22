"""Recompute the frontier without datasets that contain local records."""

from shared import *
import itertools, math

t = pd.read_csv(O / "predictions.csv")
q = bins(t.no_BI_dataset)
rows = []
for wt in itertools.product(range(5), repeat=3):
    if math.gcd(*wt) != 1:
        continue
    for rep in range(25):
        seq = order(q, wt, 100 + rep)
        for m in [1, 2, 5, 10]:
            ids, spent = pay(seq, m, low)
            if spent < 135:
                extra = np.random.default_rng(34 + rep).permutation(np.setdiff1d(cand, seq))
                ids, spent = pay(np.r_[seq, extra], m, low)
            assert spent == 135
            rows.append([*wt, m, rep, *metrics(ids)])
q = pd.DataFrame(rows, columns=["eco", "rec", "phy", "mult", "rep"] + labels)
S = q.groupby(["mult", "eco", "rec", "phy"])[labels].mean().reset_index()


def dom(f):
    a = f[["W", "edges"]].values.copy()
    a[:, 1] *= -1
    return [not ((a <= v).all(1) & (a < v).any(1)).any() for v in a]


S["front"] = sum([dom(f) for _, f in S.groupby("mult")], [])
S.to_csv(O / "strict_frontier.csv", index=False)
print(S.query("eco==rec==phy==1").round(3).to_string(index=False))
