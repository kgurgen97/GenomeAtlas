# Analysis notes

## Which species enter each analysis?

The ecological comparison uses 565 macromoths with both larval diet and habitat data. The two species missing from the expanded tree already had assemblies in 2023. This leaves 227 represented species and 336 candidates for the selection experiments. The wider insect cohort supplies the release forecasts and the baseline for counting previously represented branches.

The [runner](../reproduce.py) copies inputs to a working directory before executing each analysis. Keep the row order of the archived tables when comparing bootstrap draws. Random seeds are fixed in the individual scripts. Comparisons allow small differences in floating-point arithmetic.

## Reading the results

- [Diet and habitat](ecology/reproduce_ecological_bias.py). Each bootstrap sample draws genera once and uses the same multiplicities for the full set and the subset with assemblies. The first row of weights gives the observed estimates. The retained percentage can exceed 100 when standardisation increases the difference.
- [Selection](species_selection/selection.py). The three held-out blocks are Noctuidae, Geometridae and all other families. The [genus analysis](species_selection/holdout.py) uses 50 overlapping splits. The same recording scheme contributes to site occupancy estimates and GBIF counts. [Source exclusions](species_selection/ml.py) show how the predictions change when those records are removed.
- [Sampling costs](species_selection/frontier.py). Priorities are computed before costs are applied. The two cost definitions use either measured occupancy or the number of local records. A point on the frontier refers to the strategies tested.
- [Tree comparisons](phylogeny/joint.py). The baseline for the joint analysis is the set of branches represented before 2018. The selection experiments use branches represented before 2024. Each analysis counts distinct edges on its own tree.
- [Forecasts](forecast/forecast_test.py). Training windows begin in 2018, 2020 and 2022. The last test covers 2024–2025. Wikipedia coverage was collected in a subset defined by release history and is excluded from prediction.

## Scope of the archive

The workflow starts from [frozen inputs](../data/inputs) and [supplementary tables](../data/supplement). Run `python analyses/ecology/make_s33.py` to reconstruct the diet panel separately. The original annual values and species matches are in [diet_breadth](diet_breadth).

The remaining directories retain code for [traits](traits), [geographic comparisons](geography), [regional datasets](regional_comparisons), [collection growth](collection_growth), [sensitivity analyses](sensitivity) and [cross-checks](cross_checks). These modules document additional analyses outside the five automated runs. Some require source spreadsheets, archives or intermediate files from the original working directories.

The [collection](collection) and [provenance](provenance) scripts document historical database queries and matching. Public databases change over time. Rebuilding the raw extracts requires the corresponding source snapshots. The archive does not include individual GBIF observations or a complete copy of the source databases.
