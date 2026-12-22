import more as m
from more import pd, np, x, h, E

print(
    "excluded",
    len(h) - len(x),
    h[h.quality > 1.1].year.le(2025).sum(),
    h[h.quality > 1.1].occ.median(),
)
for l, v in [
    ("all", x),
    ("noLep", x[x.order != 7088]),
    ("relaxed", h[h.quality <= 1.2]),
    ("allR", h),
]:
    v = v.copy()
    v["occupancy"] = np.log2(v.occ)
    z = v[v.year <= 2025].copy()
    z["link"] = z.cat.eq("dtol")
    both = z.groupby("genus").link.nunique().eq(2)
    gy = z.groupby(["genus", "year"]).link.nunique().eq(2)
    print(
        l,
        len(v),
        z.genus.nunique(),
        both.sum(),
        gy.sum(),
        z[z.genus.isin(both[both].index)].link.value_counts().to_dict(),
    )
    a = E.annual(v)
    for k in [True, False]:
        b = a.copy()
        b.event = b.event & b.cat.eq("dtol").eq(k)
        f = E.fit(b, l + str(k), ["occupancy", "pub", "natBI", "natEU", "natRest"])
        if k:
            ref = f
    E.contrast(50557, l, ref, f)
    print(E.tests[-5], [q for q in E.rows[-10:] if q[2] == "occupancy"])
z = x[x.year <= 2025].copy()
z["link"] = z.cat.eq("dtol")
both = z.groupby("genus").link.nunique().eq(2)
a = E.annual(x[x.genus.isin(both[both].index)])
for k in [True, False]:
    b = a.copy()
    b.event = b.event & b.cat.eq("dtol").eq(k)
    f = E.fit(b, str(k), ["occupancy", "pub", "natBI", "natEU", "natRest"])
    if k:
        ref = f
E.contrast(50557, "shared", ref, f)
print("shared", E.tests[-5], [q for q in E.rows[-10:] if q[2] == "occupancy"])
