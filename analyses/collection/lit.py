from pathlib import Path
import gzip, csv, sys

# exact binomial mentions only, filter to IDs without prior public assembly in 2018
ids = {
    d["id"].encode(): d["name"].lower().encode()
    for d in csv.DictReader(open("base.csv"))
    if not d["year"] or float(d["year"]) >= 2018
}
with gzip.open("species.gz", "rb") as file, open("mentions.tsv", "wb") as out:
    for line in file:
        p = line.split(b"\t", 4)
        if (
            len(p) > 3
            and p[2] in ids
            and ids[p[2]] in p[3].lower().split(b"|")
            and p[0].isdigit()
            and int(p[0]) < 30000000
        ):
            out.write(p[0] + b"\t" + p[2] + b"\n")
