# Literature attention vs naturalist attention as drivers of first genome assemblies, by sequencing programme.
# Inputs: data.csv, programs_checks.csv, gbif/gbif_raw.jsonl (gbif_fetch.py), uksi/uksi_species.csv.
# Design: annual risk sets 2018-2025 (species leave at first assembly), conditional Poisson within genus x year
# (effects_checks.fit = stratified Cox, Breslow ties), family-clustered sandwich SE.
# Programme-specific models are cause-specific: assemblies by other programmes count as exits without the event.
# HR for pub is per doubling of (1 + papers to 2017); HR for nat* is per doubling of (1 + GBIF records with year <= 2017).
import json, os, numpy as np, pandas as pd

SNAP = (
    os.environ.get("GBIF_SNAP") == "1"
)  # 1 = counts only from datasets registered before 2018 (gbif_snapshot.py)
SUF = "_snap" if SNAP else ""
import effects_checks as E


def gbif():
    m = pd.read_json("gbif/match.jsonl", lines=True).drop_duplicates("id").set_index("id")
    ok = (
        m.match.isin(["EXACT", "FUZZY"])
        & m["rank"].isin(["SPECIES", "SUBSPECIES", "VARIETY"])
        & m.skey.notna()
    )
    g = pd.DataFrame({"skey": m.skey.where(ok)})
    if SNAP:
        for f in [
            "all",
            "bi",
            "europe",
            "human",
        ]:  # gbif_snapshot.py: pre-2018 datasets only, records with year<=2017
            c = pd.read_csv(f"gbif/snap_{f}.csv").groupby("skey").n.sum()
            g[f] = g.skey.map(c).fillna(0).where(ok, 0)
        g["spec"] = (g["all"] - g["human"]).clip(lower=0)  # snapshot: all non-observation records
    else:
        for f in ["all", "bi", "europe", "human", "spec"]:
            c = pd.read_csv(f"gbif/facet_{f}.csv").set_index("skey").n
            g[f] = g.skey.map(c).fillna(0).where(ok, 0)
    g["matched"] = ok
    g["shared"] = ok & g.skey.duplicated(keep=False)
    g = g.rename(columns={"all": "n"})
    g["eur"] = (g.europe - g.bi).clip(lower=0)
    g["rest"] = (g.n - g.europe).clip(lower=0)
    return g


def load():
    d = pd.read_csv("data.csv").drop(columns=["other", "sanger"])
    d["year"] = d.year.fillna(9999)
    g = gbif().reindex(d.id)
    d["gmiss"] = (~g.matched.fillna(False).astype(bool)).astype(int).values
    d["gshared"] = g.shared.fillna(False).astype(bool).astype(int).values
    l2 = lambda v: np.log2(1 + v.fillna(0).values)
    d["nat"] = l2(g.n)
    d["natH"] = l2(g.human)
    d["natS"] = l2(g.spec)
    d["natBI"] = l2(g.bi)
    d["natEU"] = l2(g.eur)
    d["natRest"] = l2(g.rest)
    u = pd.read_csv("uksi/uksi_species.csv")
    d["ukall"] = d.name.isin(set(u.name.dropna().str.strip())).astype(int)
    p = pd.read_csv("programs_checks.csv").set_index("id")
    cat = pd.Series("none", index=p.index)
    cat[p.known] = "outside"
    cat[p.known & ~p.outside] = "otherprog"
    cat[p.erga & ~p.dtol] = "erga"
    cat[p.dtol] = "dtol"
    d["prog"] = d.id.map(cat).fillna("none")
    return d


CORE = ["common", "pub", "alt", "synonyms", "pest"]
if __name__ == "__main__":
    d = load()
    ins = d[d.cl == 50557]
    print("matched to GBIF", 1 - d.gmiss.mean(), "shared key", d.gshared.mean())
    print(d.groupby("cl")[["nat", "natBI", "natEU", "natRest"]].describe().T.round(2))
    print("corr pub~nat", d[["pub", "nat", "natH", "natS", "uk", "ukall"]].corr().round(2))
    ev = ins[ins.year.between(2018, 2025)]
    print(pd.crosstab(ev.year, ev.prog))
    print(ev.groupby("prog")[["pub", "nat", "natBI", "natEU", "natRest", "ukall"]].mean().round(2))
    A = E.annual(ins)
    res = {}
    specs = {
        "main": CORE + ["nat", "gmiss"],
        "region": CORE + ["natBI", "natEU", "natRest", "gmiss"],
        "basis": CORE + ["natH", "natS", "gmiss"],
        "litonly": CORE,
    }
    for prog in ["dtol", "erga", "otherprog", "outside", "any"]:
        h = A.copy()
        if prog != "any":
            h["event"] = h.event & (h.id.map(d.set_index("id").prog) == prog)
        for s, cols in specs.items():
            res[prog, s] = E.fit(h, prog + "_" + s, cols)
    for s in ["main", "region"]:
        for a, b in [
            ("dtol", "outside"),
            ("erga", "outside"),
            ("dtol", "erga"),
            ("otherprog", "outside"),
        ]:
            E.contrast(50557, f"{s} {a}/{b}", res[a, s], res[b, s])
    # trend: any first assembly, by two-year window
    for w in [2018, 2020, 2022, 2024]:
        h = A[A.start.between(w, w + 1)]
        res["win", w] = E.fit(h, f"any_{w}", specs["main"])
    E.contrast(50557, "any 2024/2018", res["win", 2024], res["win", 2018])
    E.contrast(50557, "any 2024/2020", res["win", 2024], res["win", 2020])
    # arachnids: pooled
    ar = d[d.cl == 6854]
    B = E.annual(ar)
    # pest and gmiss are too sparse among arachnids (ill-conditioned), so the arachnid model drops them
    AR = ["common", "pub", "alt", "synonyms"]
    for s, cols in [("main", AR + ["nat"]), ("litonly", AR), ("basis", AR + ["natH", "natS"])]:
        E.fit(B, "arach_any_" + s, cols)
    # sensitivity: drop species sharing a GBIF key, and the 2024-25 single-window version
    h = A[A.id.isin(d[d.gshared == 0].id)]
    E.fit(h, "any_noshared", specs["main"])
    t = E.pd.DataFrame(
        E.rows, columns="cl model term ratio lo hi events mixed families condition reliable".split()
    )
    t.loc[~t.reliable, ["ratio", "lo", "hi"]] = np.nan
    t.to_csv(f"attention_effects{SUF}.csv", index=False)
    c = E.pd.DataFrame(E.tests, columns="cl model term ratio lo hi p reliable".split())
    c.to_csv(f"attention_tests{SUF}.csv", index=False)
    pd.set_option("display.width", 200)
    print(
        t[
            t.term.isin(
                ["pub", "nat", "natBI", "natEU", "natRest", "natH", "natS", "common", "pest"]
            )
        ]
        .drop(columns=["cl", "condition"])
        .to_string()
    )
    print(c[c.term.isin(["pub", "nat", "natBI", "natEU", "natRest"])].to_string())
