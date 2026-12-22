"""Compare non-dominated strategies at a fixed budget, including unequal collection costs."""

from shared import *
import math, itertools

v = pd.read_csv(O / "oof.csv")
assert np.array_equal(v.id, d.id)
ml = bins(v.prediction)
raw = bins(d.natBI)
cheap = d.natBI.values <= d.natBI.quantile(0.1)
rng = np.random.default_rng(154)
wts = [r for r in itertools.product(range(5), repeat=3) if math.gcd(*r) == 1]
rows = []
costs = []


def run(key, wt, rep, t):
    base = metrics(t)
    rows.append([key, *wt, rep, *base])
    for basis, rare in [("true_tail", low), ("record_tail", cheap)]:
        for m in [2, 5, 10]:
            # Part of priority order after 135 can be needed. At most 58 candidates expensive. Extend priority for cost scenarios below.
            u, spent = pay(t, m, rare)
            if spent < 135:
                assert len(t) == 135
                # affordable reserves drawn from unranked pool; not needed unless final balance remains
                extra = rng.permutation(np.setdiff1d(cand, t))
                u, spent = pay(np.r_[t, extra], m, rare)
            costs.append([key, *wt, rep, basis, m, spent, *metrics(u)])


for key, q in [("ML", ml), ("GBIF", raw)]:
    for wt in wts:
        if key == "GBIF" and not wt[1]:
            continue
        for rep in range(25):
            run(key, wt, rep, order(q, wt, 100 + rep))
for rep in range(500):
    run("random", (0, 0, 0), rep, rng.permutation(cand)[:135])
for rep in range(40):
    run("taxonomy", (0, 0, 0), rep, order(ml, "taxonomy", 100 + rep))
run("release", (0, 0, 0), 0, cand[np.argsort(-v.score.values[cand])[:135]])
cols = ["proxy", "eco", "rec", "phy"]
F = pd.DataFrame(rows, columns=cols + ["rep"] + labels)
F.to_csv(O / "frontier_draws.csv.gz", index=False)
H = F.groupby(cols)[labels].mean().reset_index()


def nd(u):
    a = u.to_numpy()
    a[:, 1] *= -1
    return np.array([not np.any((a <= row).all(1) & (a < row).any(1)) for row in a])


H["front"] = nd(H[["W", "edges"]].copy())
H["front3"] = nd(H[["W", "edges", "TV"]].copy())
H.to_csv(O / "frontier.csv", index=False)
t = np.flatnonzero(d.year.between(2024, 2025))
pd.DataFrame([metrics(t)], columns=labels).to_csv(O / "observed.csv", index=False)
cost = pd.DataFrame(costs, columns=cols + ["rep", "basis", "mult", "spent"] + labels)
cost.groupby(cols + ["basis", "mult"])[["spent"] + labels].mean().reset_index().to_csv(
    O / "costs.csv", index=False
)
print(len(wts), len(H), H.front.sum(), H.front3.sum())
