"""Check that the PPO / MAPPO deliverables are complete and consistent.

    python -m scripts.validate_m3 [--results DIR]

Exits with code 1 if a run is missing, a metric is invalid, a checkpoint does
not load, or light-mode / different-length runs are mixed in.
"""

import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

from scripts.train_phase3 import ALGORITHMS, DATASETS
from src.algorithms.mappo import MAPPOLearner
from src.algorithms.ppo import PPOLearner

CHECKPOINTS = {"ppo": ["feature_agent", "augmentation_agent"], "mappo": ["mappo"],
               "single": ["single_agent"], "fs_only": ["feature_agent"],
               "aug_only": ["augmentation_agent"], "random": []}


def check(results, seeds=(42, 43, 44)):
    path = os.path.join(results, "final_results.csv")
    if not os.path.exists(path):
        return [f"missing {path}"]
    frame = pd.read_csv(path)
    problems = []
    done = set(zip(frame.algorithm, frame.dataset, frame.seed))
    for key in itertools.product(ALGORITHMS, DATASETS, seeds):
        if key not in done:
            problems.append("missing run {}_{}_seed{}".format(*key))
    for column in ("mode", "episodes"):
        if frame[column].nunique() > 1:
            problems.append(f"runs differ in '{column}': {frame[column].unique()}")
    if "light" in set(frame["mode"]):
        problems.append("light-mode runs must not be used as final results")
    scores = frame[["test_macro_f1", "test_g_mean", "test_auc_pr"]].to_numpy(float)
    if not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
        problems.append("test metrics outside [0, 1]")
    for row in frame.itertuples():
        for name in CHECKPOINTS[row.algorithm]:
            file = os.path.join(results, "checkpoints", row.run_id, name)
            try:
                (MAPPOLearner if row.algorithm == "mappo" else PPOLearner).load(file)
            except Exception as error:
                problems.append(f"{row.run_id}: cannot load {name}: {error}")
    return problems


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", default=os.path.join("results", "phase3_ppo_mappo"))
    problems = check(p.parse_args().results)
    print("\n".join(problems) if problems else "All PPO/MAPPO checks passed.")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
