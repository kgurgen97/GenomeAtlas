from pathlib import Path
import pandas as pd, sys

# Optional. Arguments are the paired GenBank Invertebrate assembly summaries.
ids = pd.read_csv("data/traits_matched.csv").dropna(subset=["specificity", "broad"]).id
files = []
for key, file in zip(["current", "historical"], sys.argv[1:]):
    x = pd.read_csv(file, sep="\t", skiprows=1, low_memory=False).rename(
        columns={"#assembly_accession": "accession"}
    )
    x = x[x.species_taxid.isin(ids) & (x.seq_rel_date <= "2025-12-31")].copy()
    x["source"] = key
    files.append(x)
a = pd.concat(files).sort_values(["species_taxid", "seq_rel_date", "accession"])
assert len(files) == 2 and not a.accession.duplicated().any()
a[
    "accession species_taxid organism_name seq_rel_date assembly_level version_status asm_not_live_date assembly_type genome_rep asm_name source genome_size genome_size_ungapped scaffold_count contig_count".split()
].to_csv("Data_S26.csv", index=False)
