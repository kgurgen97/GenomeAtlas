# GenomeAtlas

How representative are the moths with public genome assemblies? This repository accompanies *Widespread species are overrepresented in British macromoth genome collections across larval diets and breeding habitats* by Gurgen Karapetyan and Gevorg Karapetyan.

Start with the 565 species with both traits. The mean proportion of sites occupied in 2011–2015 was 6.63 percentage points higher among species with assemblies by 2025 than among all 565 moths. Matching the proportions of eight diet and habitat groups left a difference of 5.91 points. The selection experiments ask how a different choice of species might have changed that difference and the number of branches represented.

## Run the analyses

Use a clean checkout, Python 3.12 and a CPU. The analysis runs offline after installation. The forecasting module uses CatBoost. The scripts write to separate subdirectories under `runs/` and replace earlier results from the same task.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py all
```

For the main ecological result alone, install NumPy and pandas at the versions in requirements.txt and run `python reproduce.py ecology`. Inspect `runs/ecology/ecological_bias.csv` and `figure3_groups.csv` in the same output directory. Keep the input row order for paired bootstrap resampling.

| Command | Question and outputs |
| --- | --- |
| `python reproduce.py ecology` | Standardisation, diet contrasts and four starting years. Check Data S34 and the three main estimates. |
| `python reproduce.py selection` | Train family-held-out forests, withhold genera, remove local GBIF datasets, trace trade-offs and vary collecting costs. Check Data S3, S4 and S7–S10. |
| `python reproduce.py phylogeny` | Recompute occupancy and new edges on two trees under matched sampling. Check the joint results against analysis/expected_joint.csv. |
| `python reproduce.py forecast` | Refit release rankings on the wider cohort. Compare performance with analysis/expected_forecast.csv. |
| `python reproduce.py assemblies` | Reconstruct release and quality endpoints and check Data S27–S32 from the frozen extract in S26. |
| `python figures_final.py` | Draw all seven main and 21 supporting figures from archived numerical tables into charts/. Use Arial or Liberation Sans. |

The figure script reads the supplied tables in their original locations. To draw a particular figure, append its name, for example `python figures_final.py Fig3`. The checks in reproduce.py allow small floating-point differences. Library changes can affect tied choices and tree fits.

## Where to look

- [Data guide](Data_guide.md) describes the tables in Online Resource 2. GBIF_sources.csv is Data S1. The three stand-alone scripts at the root can also run alongside the extracted supplement.
- [analysis](analysis) contains the portable selection experiments and shared inputs. The family folds separate Noctuidae, Geometridae and the other families. The 50 genus splits overlap. The splits measure performance within this regional sample. The forests and the occupancy estimates can share underlying recording effort.
- [kit](kit) holds the wider cohort models, [link](link) the joint tree analysis and [quality](quality) the assembly audit. The directories five, six, EE, review6, sensitivity, sixnew and spot retain additional study analyses in their original working groups. They include source modules for regional comparisons, alternate trait definitions, reweighting and optimisation.
- [atlas](atlas) and [provenance](provenance) document collection, matching and historical preprocessing. These reference scripts and additional analyses may require separate downloads, source files and their original directory layout. The offline runner starts with derived snapshots. It does not fetch live records or recreate every supplementary analysis from raw databases. Never use Wikipedia coverage or its missingness to predict release. The species selected for that analysis depended on release history.

## Citation and rights

Cite the software version and the underlying data sources. See [CITATION.cff](CITATION.cff) and [data provenance](SOURCES.md). The [MIT licence](LICENSE) covers the authors’ code. Source data and third-party materials retain their own terms.
