"""Prepare and verify Phase 3 datasets (Credit Card Fraud and Dry Bean).

Runs cleaning, stratified 70/15/15 splitting, train-only median imputation,
and train-only StandardScaler across seeds 42, 43, and 44. When raw files are
unavailable locally, verifies existing processed archives in
``data/processed_phase3/`` (unless ``--force`` is specified).

Usage (from the project root):

    python -m scripts.prepare_phase3_data
    python -m scripts.prepare_phase3_data --datasets creditcard dry_bean --seeds 42 43 44
    python -m scripts.prepare_phase3_data --verify-only
    python -m scripts.prepare_phase3_data --force
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.utils.data_loader import (
    _processed_path,
    _resolve_name,
    dataset_summary,
    load_dataset,
    load_processed,
    save_processed,
)


PHASE3_DATASETS = ("creditcard", "dry_bean")
DEFAULT_SEEDS = (42, 43, 44)


def verify_processed_split(name, seed=42):
    """Verify data contract, finiteness, scaling sanity, and class coverage."""

    canonical = _resolve_name(name)
    npz_path = _processed_path(canonical, seed).with_suffix(".npz")
    json_path = _processed_path(canonical, seed).with_suffix(".json")

    if not npz_path.exists():
        raise FileNotFoundError(f"Processed archive not found: {npz_path}")

    data = load_processed(canonical, seed=seed)

    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    feature_names = data["feature_names"]

    n_total = len(X_train) + len(X_val) + len(X_test)
    train_ratio = len(X_train) / n_total
    val_ratio = len(X_val) / n_total
    test_ratio = len(X_test) / n_total

    if not (0.69 <= train_ratio <= 0.71 and 0.14 <= val_ratio <= 0.16 and 0.14 <= test_ratio <= 0.16):
        raise ValueError(
            f"Unexpected split ratios for {canonical} seed={seed}: "
            f"{train_ratio:.3f}/{val_ratio:.3f}/{test_ratio:.3f}"
        )

    # Train features should be approximately zero-mean, unit-variance after StandardScaler.
    train_means = np.abs(np.mean(X_train, axis=0))
    if float(np.max(train_means)) > 1e-6:
        raise ValueError(
            f"Training features for {canonical} seed={seed} do not appear centered "
            f"(max |mean|={np.max(train_means):.3e})."
        )

    classes = np.unique(y_train)
    for split_name, y_split in (("val", y_val), ("test", y_test)):
        if not np.array_equal(np.unique(y_split), classes):
            raise ValueError(
                f"{canonical} seed={seed} {split_name} classes do not match train classes."
            )

    metadata = None
    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as fh:
            metadata = json.load(fh)

    return {
        "dataset": canonical,
        "seed": int(seed),
        "npz_path": str(npz_path),
        "json_path": str(json_path) if json_path.exists() else None,
        "n_features": len(feature_names),
        "n_classes": int(len(classes)),
        "shapes": {
            "train": list(X_train.shape),
            "val": list(X_val.shape),
            "test": list(X_test.shape),
        },
        "split_ratios": {
            "train": round(train_ratio, 4),
            "val": round(val_ratio, 4),
            "test": round(test_ratio, 4),
        },
        "max_abs_train_mean": float(np.max(train_means)),
        "all_finite": bool(
            np.isfinite(X_train).all()
            and np.isfinite(X_val).all()
            and np.isfinite(X_test).all()
        ),
        "metadata_present": metadata is not None,
    }


def prepare_datasets(
    datasets=PHASE3_DATASETS,
    seeds=DEFAULT_SEEDS,
    force=False,
    verify_only=False,
    export_csv=True,
):
    """Prepare (or verify) processed splits for the requested datasets and seeds."""

    reports = []
    for raw_name in datasets:
        name = _resolve_name(raw_name)
        for seed in seeds:
            npz_path = _processed_path(name, seed).with_suffix(".npz")

            if not verify_only and (force or not npz_path.exists()):
                try:
                    # Ensure raw exists when forcing regeneration.
                    load_dataset(name, seed=seed, allow_processed_fallback=False)
                    save_processed(name, seed=seed, export_csv=export_csv)
                    action = "generated"
                except FileNotFoundError:
                    if npz_path.exists() and not force:
                        action = "verified_existing"
                    else:
                        raise
            else:
                action = "verified_existing"

            verification = verify_processed_split(name, seed=seed)
            verification["action"] = action
            reports.append(verification)

    return reports


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(PHASE3_DATASETS),
        help="Datasets to prepare (default: creditcard dry_bean).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Random seeds for stratified splitting (default: 42 43 44).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force regeneration from raw files even if processed files exist.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing processed archives without regenerating.",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Skip optional CSV export for smaller datasets.",
    )
    parser.add_argument(
        "--report-json",
        default=None,
        help="Optional path to write verification summary JSON.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    reports = prepare_datasets(
        datasets=args.datasets,
        seeds=args.seeds,
        force=args.force,
        verify_only=args.verify_only,
        export_csv=not args.no_csv,
    )

    for r in reports:
        print(
            f"[{r['action']}] {r['dataset']:<10} seed={r['seed']} "
            f"train={tuple(r['shapes']['train'])} "
            f"val={tuple(r['shapes']['val'])} "
            f"test={tuple(r['shapes']['test'])} "
            f"classes={r['n_classes']} finite={r['all_finite']}"
        )

    print("\nDataset summaries (seed 42):")
    for raw_name in args.datasets:
        name = _resolve_name(raw_name)
        summary = dataset_summary(name, seed=args.seeds[0])
        print(f"\n--- {name} ---")
        print(summary.to_string(index=False))

    if args.report_json:
        out_path = Path(args.report_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(reports, fh, indent=2)
        print(f"\nSaved verification report to {out_path}")


if __name__ == "__main__":
    main()
