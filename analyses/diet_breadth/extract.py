import pandas as pd, zipfile, csv, io, sys

z = zipfile.ZipFile(sys.argv[1])
out = []
for f in z.namelist():
    if "_Moths_" in f:
        for r in csv.DictReader(io.StringIO(z.read(f).decode("latin1"))):
            if r["Region"] == "GB" and 1991 <= int(r["Year"]) <= 2015:
                out.append([r[k] for k in ["Species", "Year", "Mean", "Rhat"]])
pd.DataFrame(out, columns=["name", "year", "occ", "rhat"]).to_csv("years.csv.gz", index=False)
