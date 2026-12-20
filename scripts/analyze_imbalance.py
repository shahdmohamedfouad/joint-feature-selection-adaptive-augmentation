"""Analyze class imbalance and augmentation budgets across Phase 2 & 3 datasets.

Usage (from the project root):

    python -m scripts.analyze_imbalance
    python -m scripts.analyze_imbalance --datasets creditcard dry_bean --seed 42
    python -m scripts.analyze_imbalance --out-dir results/phase3_analysis
"""

import argparse
import json
from pathlib import Path

import yaml

from src.utils.data_loader import AVAILABLE_DATASETS, PROJECT_ROOT
from src.utils.imbalance import (
    analyze_dataset_imbalance,
    build_imbalance_table,
    build_per_class_table,
)


def _load_class_name_map():
    """Read human-readable class mappings from configs/datasets.yaml if present."""

    cfg_path = PROJECT_ROOT / "configs" / "datasets.yaml"
    if not cfg_path.exists():
        return {}
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    datasets_cfg = raw.get("datasets", {})
    mapping = {}
    for ds_name, ds_info in datasets_cfg.items():
        if "class_mapping" in ds_info:
            mapping[ds_name] = {
                int(k): str(v) for k, v in ds_info["class_mapping"].items()
            }
    return mapping


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(AVAILABLE_DATASETS),
        help="Datasets to analyze (default: all four).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Dataset split seed to inspect (default: 42).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Optional directory to save CSV/JSON imbalance reports.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    class_name_map = _load_class_name_map()

    summary_df = build_imbalance_table(datasets=args.datasets, seed=args.seed)
    per_class_df = build_per_class_table(
        datasets=args.datasets,
        seed=args.seed,
        class_name_map=class_name_map,
    )

    print("=== Dataset Class Imbalance Overview (seed={}) ===".format(args.seed))
    print(summary_df.to_string(index=False))

    print("\n=== Per-Class Distribution & Augmentation Budget ===")
    print(per_class_df.to_string(index=False))

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        summary_df.to_csv(out_dir / "imbalance_summary.csv", index=False)
        per_class_df.to_csv(out_dir / "imbalance_per_class.csv", index=False)

        detailed = {
            ds: analyze_dataset_imbalance(
                ds, seed=args.seed, class_names=class_name_map.get(ds)
            )
            for ds in args.datasets
        }
        with open(out_dir / "imbalance_report.json", "w", encoding="utf-8") as fh:
            json.dump(detailed, fh, indent=2)

        print(f"\nSaved imbalance reports to {out_dir}")


if __name__ == "__main__":
    main()
