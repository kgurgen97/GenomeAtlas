import pandas as pd, re, tarfile, collections

d = pd.read_csv("base.csv")
dups = set(d.name[d.name.duplicated()])
names = {k.replace(" ", "_"): i for k, i in zip(d.name, d.id) if k not in dups}
f = tarfile.open("tree.tgz")
for mode in ["grafted_solution", "labelled_supertree"]:
    s = f.extractfile(f"opentree16.1_tree/{mode}/{mode}_ottnames.tre").read().decode()
    # retain paths of named species under the matching high-level clade; drop ambiguous names
    print(mode, len(s))
    stack = []
    parent = {}
    matched = collections.defaultdict(list)
    nodes = {}
    i = 0
    last = None
    for obj in re.finditer(r"[(),;]|(?:'(?:[^']|'')*'|[^(),;']+)", s):
        w = obj[0]
        if w == "(":
            i += 1
            stack.append(i)
            last = None
        elif w == ")":
            last = stack.pop()
        elif w == "," or w == ";":
            last = None
        else:
            if last is None:
                i += 1
                last = i
            name = w.strip().strip("'").rsplit("_ott", 1)[0].replace(" ", "_")
            if name in ("Insecta", "Arachnida", "Arthropoda"):
                nodes[name] = last
            if name in names:
                matched[names[name]].append((last, stack.copy()))
    print(nodes, len(matched))
    keep = set(nodes.values())
    with open(mode + ".tsv", "w") as out:
        for k, v in matched.items():
            if len(v) != 1:
                continue
            node, path = v[0]
            if not keep.intersection(path):
                continue
            out.write(str(k) + "\t" + " ".join(map(str, path + [node])) + "\n")
