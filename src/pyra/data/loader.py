"""
Dataset loader: read the CSV into a DataFrame. Nothing else.

Why this module exists
----------------------
One place knows how the file is read (path, date parsing, checksum).
Training, evaluation and notebooks all call `load_raw_dataset()`, so they
are guaranteed to see the same data.

It does NOT validate, filter or transform: those are separate
responsibilities (validation.py, then the features step).

Run it to inspect the dataset from any folder:

    .venv/bin/python -m pyra.data.loader
"""

import hashlib
from pathlib import Path

import pandas as pd

from pyra import config


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the dataset file is not where the configuration says it is."""


def file_sha256(path: Path) -> str:
    """Return the SHA-256 fingerprint of a file, read in chunks to keep memory low."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw_dataset(path: Path | None = None) -> pd.DataFrame:
    """
    Read the wildfire events CSV exactly as stored, with `date` parsed as a date.

    Args:
        path: file to read. Defaults to the configured location (config.get_data_path()).

    Raises:
        DatasetNotFoundError: the file does not exist. The message shows the resolved
            absolute path and how to fix it.
    """
    path = Path(path) if path is not None else config.get_data_path()

    if not path.is_file():
        raise DatasetNotFoundError(
            f"Dataset not found at: {path}\n"
            f"Place wildfire_events.csv there, or set the environment variable "
            f"{config.DATA_PATH_ENV_VAR} to the file's absolute path."
        )

    df = pd.read_csv(path)
    if "date" in df.columns:
        # Strict ISO format: a malformed date raises an error instead of becoming NaT.
        df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    return df


def main() -> None:
    """Print where the dataset is, whether it is the expected file, and whether it is valid."""
    # Imported here so that loading data never depends on the validation module.
    from pyra.data.validation import validate_dataset

    path = config.get_data_path()
    df = load_raw_dataset(path)
    checksum = file_sha256(path)

    print(f"Dataset  : {path}")
    print(f"Shape    : {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Dates    : {df['date'].min().date()} -> {df['date'].max().date()}")
    print(f"SHA-256  : {checksum}")
    print(f"Expected : {'yes' if checksum == config.EXPECTED_DATA_SHA256 else 'NO, different file'}")

    report = validate_dataset(df, sha256=checksum)
    print()
    print(report.summary())


if __name__ == "__main__":
    main()
