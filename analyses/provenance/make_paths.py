import gzip, pandas as pd

d = set(pd.read_csv("cohort.csv.gz").query("cl==50557").id)
for f, root in [("grafted_solution", 225379), ("labelled_supertree", 913577)]:
    with gzip.open(f + ".gz", "wt") as out:
        for l in open("../collection/" + f + ".tsv"):
            i, *p = map(int, l.split())
            if i in d and root in p:
                print(i, *p[p.index(root) :], file=out)
