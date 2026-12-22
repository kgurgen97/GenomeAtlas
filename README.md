# GenomeAtlas

Which British macromoths have a public genome assembly? This is the analysis behind *Widespread species are overrepresented in British macromoth genome collections across larval diets and breeding habitats* by Gurgen Karapetyan and Gevorg Karapetyan.

Our starting point was a simple comparison. Among 565 moth species, those with assemblies occupied 6.63 percentage points more sites on average than the full set. We then gave each of eight diet and habitat groups its share in the full set. The difference fell to 5.91 points. [Figure 3](analyses/figure3_groups.csv) gives the counts and means for each group.

## Reproduce the comparison

We ran the analyses on a CPU with Python 3.12. From the repository root, create a virtual environment and run the ecological analysis.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py ecology
```

Open `runs/ecology/ecological_bias.csv` for the two estimates and their bootstrap intervals. To inspect individual moths, join [Data S33](data/supplement/Data_S33.csv) to [Data S12](data/supplement/Data_S12.csv) by species name. The column `occ_2011` is the mean percentage of sites occupied over 2011–2015.

## Other analyses

Run `python reproduce.py all` to repeat the five analyses below, or use the name in the first column in place of `all`. Each run writes to its own folder under `runs/`. Repeating a command replaces its previous output.

| Analysis | What it checks | Reference tables |
| --- | --- | --- |
| [ecology](analyses/ecology) | Diet contrasts, group means and four starting years for random additions | Fig. 3, Data S34 |
| [assemblies](analyses/assemblies) | How release date and assembly quality change coverage | Data S27–S32 |
| [phylogeny](analyses/phylogeny) | Occupancy and new branches under matched sampling | [Joint estimates](data/checks/expected_joint.csv) |
| [forecast](analyses/forecast) | How well past records predict later genome releases | [Forecast scores](data/checks/expected_forecast.csv) |
| [selection](analyses/species_selection) | Species choice using field records or a random forest under different sampling budgets | Data S3, S4, S7–S10 |

To redraw a single figure, run `python analyses/figures.py Fig3`. Omit the figure name to draw all seven main figures and 21 supplementary figures in `charts/`. The plotting script reads the archived tables. It uses Arial or Liberation Sans.

## Data and citation

The [data guide](data/supplement/Data_guide.md) describes the 34 supplementary tables. [Analysis notes](analyses/README.md) explain the sampling frames, input files and limits of the reconstruction. The commands above run offline after installation.

Please cite the [software release](https://github.com/kgurgen97/GenomeAtlas/releases) and the [original data sources](data/SOURCES.md). The [MIT licence](LICENSE) covers our code. The datasets retain their original terms.
