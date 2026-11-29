"""Download the selected fraud dataset using the official Kaggle CLI."""

from pathlib import Path
import shutil
import subprocess


DATASET = "sgpjesus/bank-account-fraud-dataset-neurips-2022"
OUTPUT_DIR = Path("data/raw")


def main() -> None:
    """Create the raw-data folder and download/unzip the Kaggle dataset."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if shutil.which("kaggle") is None:
        raise SystemExit(
            "Kaggle CLI is not installed. Run: python -m pip install -r requirements.txt"
        )

    # Let the Kaggle CLI handle authentication and archive extraction.
    result = subprocess.run(
        [
            "kaggle",
            "datasets",
            "download",
            "-d",
            DATASET,
            "-p",
            str(OUTPUT_DIR),
            "--unzip",
        ],
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(
            "Download failed. Configure ~/.kaggle/kaggle.json or "
            "download Variant III.csv manually."
        )


if __name__ == "__main__":
    main()
