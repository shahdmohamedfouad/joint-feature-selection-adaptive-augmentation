"""Run the baseline methods and print / save the comparison table.

Usage (from the project root):

    python -m scripts.run_baselines
    python -m scripts.run_baselines --seeds 42 43 44 --light
    python -m scripts.run_baselines --names ROS SMOTE "Mutual Information"

Only the built-in Breast Cancer dataset is supported here for now, split
70/15/15 with ``quick_split``. When Member 5's ``load_dataset`` is ready,
replace the ``load`` call below with it; the baselines only need a dict with
X_train, y_train, X_val, y_val, X_test, y_test.

Raw per-run results are written to ``results/metrics/baselines_<dataset>.json``.
"""

import argparse
import os

from sklearn.datasets import load_breast_cancer

from src.evaluation.baselines_member4 import (
    BASELINE_NAMES,
    format_results_table,
    quick_split,
    run_all_baselines,
    save_results,
    summarise_results,
)


def parse_args():

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])

    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])

    parser.add_argument("--names", nargs="+", default=list(BASELINE_NAMES),
                        choices=BASELINE_NAMES, metavar="BASELINE")

    parser.add_argument("--light", action="store_true",
                        help="10 trees instead of 50 (fast smoke run)")

    parser.add_argument("--output-dir", default=os.path.join("results", "metrics"))

    return parser.parse_args()


def main():

    args = parse_args()

    X, y = load_breast_cancer(return_X_y=True)

    # The split is fixed (seed 42) so every baseline and every run seed sees
    # the same train / validation / test data; the seeds vary the models.
    data = quick_split(X, y, seed=42)

    results = run_all_baselines(
        data, seeds=args.seeds, names=args.names, light_mode=args.light
    )

    for split in ("val", "test"):

        print(f"\n=== Breast Cancer: {split.upper()} metrics "
              f"(mean±std over seeds {args.seeds}) ===")

        print(format_results_table(summarise_results(results, split)))

    os.makedirs(args.output_dir, exist_ok=True)

    path = os.path.join(args.output_dir, "baselines_breast_cancer.json")

    save_results(results, path)

    print(f"\nSaved raw results to {path}")


if __name__ == "__main__":

    main()
