"""Zip the project for submission (Member 3).

    python -m scripts.make_submission

Leaves out caches, git data, virtual environments and the large processed
arrays / CSV files (they are rebuilt with scripts.prepare_phase3_data).
Refuses to run while the final report has TODOs unless --draft is given.
"""

import sys
import zipfile
from pathlib import Path

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv",
             "node_modules", "processed", "processed_phase3"}


def main():
    report = Path("docs/reports/final_report.md")
    text = report.read_text(encoding="utf-8") if report.exists() else ""
    if "--draft" not in sys.argv and (not text.strip() or "TODO" in text):
        sys.exit("Final report is empty or has TODOs (use --draft to zip anyway).")
    target = Path("submission.zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(Path(".").rglob("*")):
            if (path.is_file() and path != target and path.name != "creditcard.csv"
                    and not SKIP_DIRS & set(path.parts)):
                archive.write(path)
    print(f"Wrote {target} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
