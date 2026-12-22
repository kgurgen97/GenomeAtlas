# DToL reanalysis with the full UK Species Inventory (UKSI) as the eligible pool.
# Inputs: data.csv (cohort), programs_checks.csv (programme attribution of first assemblies, from
# GenomeAtlas_checks.zip reference run), uksi/uksi_species.csv (uksi_fetch.py).
# The old 'uk' flag marks species in the UKCEH recording-scheme dataset only (brit.csv), not all UK species.
# Model: conditional Poisson within genus for first assemblies in 2024-25 (effects_checks.fit), insects only.
import numpy as np, pandas as pd
import effects_checks as E

d = pd.read_csv("data.csv").drop(
    columns=["other", "sanger"]
)  # 'other' = count of other names, 'sanger' = Sanger year; replaced by programme flags below
u = pd.read_csv("uksi/uksi_species.csv")
names = set(u.name.dropna().str.strip())
acc = set(u[u.status == "ACCEPTED"].name.dropna().str.strip())
d["ukall"] = d.name.isin(names).astype(int)
d["ukacc"] = d.name.isin(acc).astype(int)
p = pd.read_csv("programs_checks.csv").set_index("id")
ins = d[(d.cl == 50557)].copy()
f = ins[ins.year.isna() | (ins.year >= 2024)].copy()
f["start"] = 2024
f["event0"] = f.year.between(2024, 2025)
f = f.join(p[["dtol", "other", "sanger", "erga", "psyche"]], on="id")
for k in ["dtol", "other", "sanger", "erga", "psyche"]:
    f[k] = f[k].fillna(False).astype(bool)
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


ev = f[f.event0]
say(
    "UKSI insect names",
    int((u["class"] == "Insecta").sum()),
    "| cohort at risk",
    len(f),
    "| on UKSI",
    int(f.ukall.sum()),
    "| on recording-scheme list",
    int(f.uk.sum()),
    "| recording-scheme species also on UKSI",
    int((f.uk & f.ukall).sum()),
)
for k in ["dtol", "other"]:
    e = ev[ev[k]]
    say(
        k,
        "events",
        len(e),
        "on UKSI",
        round(e.ukall.mean(), 3),
        "on recording-scheme list",
        round(e.uk.mean(), 3),
    )
# descriptive: among UK species at risk, who sequenced them, by prior publications
uk = f[f.ukall == 1].copy()
uk["pubs"] = pd.cut(uk.papers, [-1, 0, 4, 10**6], labels=["0", "1-4", "5+"])
tab = uk.groupby("pubs", observed=True).agg(
    n=("id", "size"), any_first=("event0", "sum"), dtol=("dtol", "sum"), other=("other", "sum")
)
tab["dtol_rate_%"] = (100 * tab.dtol / tab.n).round(2)
tab["other_rate_%"] = (100 * tab.other / tab.n).round(2)
say(tab.to_string())
non = f[f.ukall == 0]
say(
    "non-UK species: n",
    len(non),
    "other-programme first assemblies",
    int(non.other.sum()),
    "dtol",
    int(non.dtol.sum()),
)
# models
core = ["common", "pub", "alt", "synonyms"]
E.rows.clear()
E.tests.clear()
res = {}
for label, data, cols, k in [
    ("dtol_allUKSI", f, core + ["ukall", "ireland", "eu", "pest"], "dtol"),
    ("other_allUKSI", f, core + ["ukall", "ireland", "eu", "pest"], "other"),
    ("dtol_withinUK", uk, core + ["uk", "ireland", "eu", "pest"], "dtol"),
    ("other_withinUK", uk, core + ["uk", "ireland", "eu", "pest"], "other"),
    ("other_nonUK", non, core + ["ireland", "eu", "pest"], "other"),
    ("dtol_withinUK_core", uk, core, "dtol"),
    ("other_withinUK_core", uk, core, "other"),
]:
    w = data.copy()
    w["event"] = w.event0 & w[k]
    res[label] = E.fit(w, label, cols)
E.contrast(50557, "withinUK dtol/other", res["dtol_withinUK"], res["other_withinUK"])
E.contrast(50557, "withinUK core dtol/other", res["dtol_withinUK_core"], res["other_withinUK_core"])
eff = pd.DataFrame(
    E.rows, columns="cl model term ratio lo hi events mixed families condition reliable".split()
)
tst = pd.DataFrame(E.tests, columns="cl model term ratio lo hi p reliable".split())
eff.to_csv("uksi_dtol_effects.csv", index=False)
tst.to_csv("uksi_dtol_tests.csv", index=False)
say(eff[eff.term.isin(["pub", "common", "ukall", "uk"])].round(3).to_string(index=False))
say(tst.round(4).to_string(index=False))
open("uksi_dtol_summary.txt", "w").write("\n".join(lines) + "\n")
