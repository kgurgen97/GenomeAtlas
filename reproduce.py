"""Repeat the published comparisons from frozen data on a single CPU thread."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "data/supplement"
INPUTS = ROOT / "data/inputs"
CHECKS = ROOT / "data/checks"
TASKS = {
    "ecology": ("ecology", ["reproduce_ecological_bias", "reproduce_diet", "reproduce_baselines"]),
    "selection": (
        "species_selection",
        ["selection", "holdout", "frontier", "ml", "strict", "rerun_ml"],
    ),
    "phylogeny": ("phylogeny", ["joint"]),
    "forecast": ("forecast", ["forecast_test"]),
    "assemblies": ("assemblies", ["assemblies/check", "assemblies/audit"]),
}


def prepare(task, folder, run):
    """Keep scripts that write beside their inputs away from the reference files."""
    run.mkdir(exist_ok=True, parents=True)
    destination = run / "assemblies" if task == "assemblies" else run
    destination.mkdir(exist_ok=True)
    for script in (ROOT / "analyses" / folder).glob("*.py"):
        shutil.copy2(script, destination / script.name)
    if task == "ecology" or task == "assemblies":
        for number in [12, 27, 33] if task == "ecology" else [12, 26]:
            shutil.copy2(TABLES / f"Data_S{number}.csv", run)
    if task != "ecology":
        target = run / "data" if task in ("assemblies", "selection") else run
        shutil.copytree(INPUTS, target, dirs_exist_ok=True)


def verify(task, run):
    import numpy as np
    import pandas as pd

    def compare(actual, reference):
        pd.testing.assert_frame_equal(
            pd.read_csv(actual), pd.read_csv(reference), rtol=1e-8, atol=1e-9
        )
        print("Verified", reference.name, flush=True)

    if task == "selection":
        for number, stem in [
            (3, "strategies"),
            (4, "holdout"),
            (7, "frontier"),
            (8, "strict_frontier"),
            (9, "costs"),
            (10, "repeated"),
        ]:
            compare(run / "results" / (stem + ".csv"), TABLES / f"Data_S{number}.csv")
    elif task == "phylogeny":
        compare(run / "joint.csv", CHECKS / "expected_joint.csv")
    elif task == "ecology":
        compare(run / "baseline_results.csv", TABLES / "Data_S34.csv")
        compare(run / "figure3_groups.csv", ROOT / "analyses/figure3_groups.csv")
        np.testing.assert_allclose(
            pd.read_csv(run / "ecological_bias.csv").estimate,
            [6.627375, 5.906214, 89.118449],
            atol=1e-6,
        )
    elif task == "assemblies":
        for number in (27, 28, 29, 32):
            compare(run / f"Data_S{number}.csv", TABLES / f"Data_S{number}.csv")
        compare(run / "assemblies/tail.csv", TABLES / "Data_S30.csv")
        compare(run / "assemblies/distances.csv", TABLES / "Data_S31.csv")
    elif task == "forecast":
        compare(run / "performance.csv", CHECKS / "expected_forecast.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=[*TASKS, "all"], default="all", nargs="?")
    requested = parser.parse_args().task
    for key in [
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
    ]:
        os.environ[key] = "1"
    for task, (folder, scripts) in TASKS.items():
        if requested not in (task, "all"):
            continue
        run = ROOT / "runs" / task
        prepare(task, folder, run)
        for script in scripts:
            print("Running", script, flush=True)
            subprocess.run([sys.executable, script + ".py"], cwd=run, check=True)
        verify(task, run)


if __name__ == "__main__":
    main()
