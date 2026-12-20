"""Download or verify raw datasets for Phase 2 and Phase 3.

Usage (from the project root):

    python -m scripts.download_data --status
    python -m scripts.download_data --datasets dry_bean
    python -m scripts.download_data --datasets creditcard --source openml
    python -m scripts.download_data --datasets all

Supported datasets: wdbc, diabetes, creditcard, dry_bean.
Raw datasets are saved under ``data/raw/``.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import urllib.request
import zipfile

from src.utils.data_loader import (
    AVAILABLE_DATASETS,
    DATA_DIR,
    _processed_path,
    _resolve_name,
)


WDBC_DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "breast-cancer-wisconsin/wdbc.data"
)
WDBC_NAMES_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "breast-cancer-wisconsin/wdbc.names"
)
DRY_BEAN_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip"
)


def _download_file(url, dest_path):
    """Download a URL to ``dest_path`` atomically."""

    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    urllib.request.urlretrieve(url, tmp_path)
    tmp_path.replace(dest_path)


def _raw_exists(dataset_name, data_dir=DATA_DIR):
    """Return the existing raw file path if present, else None."""

    candidates = {
        "wdbc": [data_dir / "wdbc.data"],
        "diabetes": [data_dir / "diabetes.csv"],
        "creditcard": [
            data_dir / "creditcard.csv",
            data_dir / "creditcard" / "creditcard.csv",
            data_dir / "creditcard.csv.zip",
        ],
        "dry_bean": [
            data_dir / "dry_bean_extracted" / "DryBeanDataset" / "Dry_Bean_Dataset.xlsx",
            data_dir / "DryBeanDataset" / "Dry_Bean_Dataset.xlsx",
            data_dir / "dry_bean" / "Dry_Bean_Dataset.xlsx",
            data_dir / "Dry_Bean_Dataset.xlsx",
            data_dir / "dry_bean.csv",
        ],
    }

    for path in candidates[dataset_name]:
        if path.exists():
            return path
    return None


def dataset_status(datasets=AVAILABLE_DATASETS, seeds=(42, 43, 44)):
    """Return raw and processed availability status for each dataset."""

    rows = []
    for name in datasets:
        canonical = _resolve_name(name)
        raw_path = _raw_exists(canonical)
        processed_ready = [
            seed
            for seed in seeds
            if _processed_path(canonical, seed).with_suffix(".npz").exists()
        ]
        rows.append(
            {
                "dataset": canonical,
                "raw_present": raw_path is not None,
                "raw_path": str(raw_path) if raw_path else None,
                "processed_seeds": processed_ready,
            }
        )
    return rows


def download_wdbc(data_dir=DATA_DIR, force=False):
    """Download WDBC raw files from UCI if missing."""

    data_path = data_dir / "wdbc.data"
    names_path = data_dir / "wdbc.names"

    if not force and data_path.exists():
        return data_path

    _download_file(WDBC_DATA_URL, data_path)
    _download_file(WDBC_NAMES_URL, names_path)
    return data_path


def download_diabetes(data_dir=DATA_DIR, force=False):
    """Download Pima Indians Diabetes via OpenML (ID 37) if missing."""

    out_path = data_dir / "diabetes.csv"
    if not force and out_path.exists():
        return out_path

    from sklearn.datasets import fetch_openml

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bunch = fetch_openml(data_id=37, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    if "class" in df.columns and "Outcome" not in df.columns:
        df = df.rename(columns={"class": "Outcome"})
        df["Outcome"] = (
            df["Outcome"]
            .astype(str)
            .str.strip()
            .map({"tested_negative": 0, "tested_positive": 1, "0": 0, "1": 1})
        )
    df.to_csv(out_path, index=False)
    return out_path


def download_dry_bean(data_dir=DATA_DIR, force=False):
    """Download and extract the UCI Dry Bean dataset."""

    existing = _raw_exists("dry_bean", data_dir)
    if not force and existing is not None:
        return existing

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "dry_bean_dataset.zip"
    extract_dir = data_dir / "dry_bean_extracted"

    _download_file(DRY_BEAN_ZIP_URL, zip_path)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    target = _raw_exists("dry_bean", data_dir)
    if target is None:
        raise FileNotFoundError(
            "Extracted dry_bean_dataset.zip, but Dry_Bean_Dataset.xlsx was not found."
        )
    return target


def download_creditcard(data_dir=DATA_DIR, source="auto", force=False):
    """Download Credit Card Fraud dataset via OpenML (ID 1597) or Kaggle CLI."""

    existing = _raw_exists("creditcard", data_dir)
    if not force and existing is not None:
        return existing

    out_path = data_dir / "creditcard.csv"
    data_dir.mkdir(parents=True, exist_ok=True)

    if source in ("auto", "kaggle") and shutil.which("kaggle") is not None:
        cmd = [
            "kaggle",
            "datasets",
            "download",
            "-d",
            "mlg-ulb/creditcardfraud",
            "-p",
            str(data_dir),
            "--unzip",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode == 0 and out_path.exists():
            return out_path
        if source == "kaggle":
            raise RuntimeError(
                f"Kaggle download failed: {result.stderr.strip() or result.stdout.strip()}"
            )

    if source in ("auto", "openml"):
        from sklearn.datasets import fetch_openml

        bunch = fetch_openml(data_id=1597, as_frame=True, parser="auto")
        df = bunch.frame.copy()
        if "Class" in df.columns:
            df["Class"] = df["Class"].astype(str).str.strip("'\"").astype(int)
        df.to_csv(out_path, index=False)
        return out_path

    raise RuntimeError(
        "Unable to download creditcard.csv automatically. "
        "Place 'creditcard.csv' under data/raw/ from Kaggle (mlg-ulb/creditcardfraud)."
    )


def download_datasets(datasets, data_dir=DATA_DIR, source="auto", force=False):
    """Download each requested dataset and return a mapping of name -> path."""

    dispatch = {
        "wdbc": lambda: download_wdbc(data_dir=data_dir, force=force),
        "diabetes": lambda: download_diabetes(data_dir=data_dir, force=force),
        "dry_bean": lambda: download_dry_bean(data_dir=data_dir, force=force),
        "creditcard": lambda: download_creditcard(
            data_dir=data_dir, source=source, force=force
        ),
    }

    resolved = (
        list(AVAILABLE_DATASETS)
        if "all" in [str(d).lower() for d in datasets]
        else [_resolve_name(d) for d in datasets]
    )

    outputs = {}
    for name in resolved:
        outputs[name] = dispatch[name]()
    return outputs


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["all"],
        help="Datasets to download: wdbc, diabetes, creditcard, dry_bean, or all.",
    )
    parser.add_argument(
        "--source",
        choices=("auto", "openml", "kaggle"),
        default="auto",
        help="Preferred source for Credit Card Fraud download.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print raw and processed availability without downloading.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload files even if already present.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.status:
        for row in dataset_status():
            raw_str = row["raw_path"] if row["raw_present"] else "MISSING"
            print(
                f"{row['dataset']:<12} raw={str(row['raw_present']):<5} "
                f"processed_seeds={row['processed_seeds']} path={raw_str}"
            )
        return

    outputs = download_datasets(
        args.datasets,
        source=args.source,
        force=args.force,
    )
    for name, path in outputs.items():
        print(f"[ok] {name}: {path}")


if __name__ == "__main__":
    main()
