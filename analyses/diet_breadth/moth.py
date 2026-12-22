from common6 import *
import zipfile

a = pd.read_csv(
    zipfile.ZipFile("traits.zip").open("data/ecological_traits_2024.csv"),
    skiprows=1,
    encoding="latin1",
)
a.columns = a.columns.str.strip()
a["name"] = a.scientific_name.str.strip()
a["specificity"] = a.specificity.str.strip()
v = x.merge(
    a[~a.name.duplicated(False)][
        ["name", "specificity", "forewing_minimum", "forewing_maximum", "number_hostplants"]
    ],
    on="name",
    validate="1:1",
)
print(v.scheme.value_counts(), v.groupby("specificity").release.agg(["size", "sum"]))
print(v[["number_hostplants", "forewing_minimum"]].describe())
