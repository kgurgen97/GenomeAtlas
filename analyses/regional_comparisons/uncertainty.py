from common6 import *
import effects_checks as E

rng = np.random.default_rng(2018)
rows = []
for col in ["fixed", "sdmin", "sdmax"]:
    mu = x.occ.values
    if col != "fixed":
        sd = x[col].values
        print(col, sd.min(), sd.max(), sum(sd**2 >= mu * (1 - mu)), flush=True)
        assert np.all(sd**2 < mu * (1 - mu))
        k = mu * (1 - mu) / np.maximum(sd**2, 1e-14) - 1
    for j in range(1 if col == "fixed" else 250):
        v = mu if col == "fixed" else rng.beta(mu * k, (1 - mu) * k)
        x["occupancy"] = np.log2(v.clip(1e-12))
        a = E.annual(x)
        out = []
        for label in ["all", "dtol", "rest"]:
            b = a.copy()
            if label != "all":
                b.event = b.event & b.dtol.eq(label == "dtol")
            f = E.fit(b, label, ["occupancy", "pub", "natBI", "natEU", "natRest"])
            if label == "dtol":
                ref = f
            out.append(np.exp(f["occupancy"][0]))
        E.contrast(50557, col, ref, f)
        rows.append([col, j, *out, *E.tests[-5][3:6], E.tests[-5][-1]])
        E.rows.clear()
        E.tests.clear()
        if (j + 1) % 50 == 0:
            print(col, j + 1, flush=True)
    pd.DataFrame(
        rows, columns="scenario draw allHR dtolHR restHR ratio lo hi reliable".split()
    ).to_csv("uncertainty.csv", index=False)
