"""Dataset validation, cleaning, and local CSV export."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "PhiUSIIL_Phishing_URL_Dataset.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts" / "cleaned_dataset.csv"
REQUIRED_COLUMNS = {"URL", "label"}


def clean_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Trim text and remove exact duplicates without collapsing repeated URLs."""
    missing_columns = REQUIRED_COLUMNS.difference(data.columns)
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if data.empty:
        raise ValueError("Dataset contains no records.")

    cleaned = data.copy()
    string_columns = [
        column
        for column in cleaned.columns
        if pd.api.types.is_string_dtype(cleaned[column].dtype)
    ]
    for column in string_columns:
        cleaned[column] = cleaned[column].str.strip()

    null_columns = cleaned.columns[cleaned.isna().any()].tolist()
    if null_columns:
        raise ValueError(
            "Dataset contains missing values in: " + ", ".join(null_columns)
        )
    if cleaned["URL"].eq("").any():
        raise ValueError("Dataset contains an empty URL.")

    labels = pd.to_numeric(cleaned["label"], errors="raise")
    if not labels.isin([0, 1]).all():
        raise ValueError("The label column must contain only 0 and 1.")
    cleaned["label"] = labels.astype("int64")

    return cleaned.drop_duplicates().reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and clean the local phishing URL dataset."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to the source CSV (default: dataset in the project root).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path for the cleaned CSV (default: artifacts/cleaned_dataset.csv).",
    )
    args = parser.parse_args()

    data = pd.read_csv(args.input, low_memory=False)
    cleaned = clean_dataset(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(args.output, index=False)
    print(f"Input records: {len(data):,}")
    print(f"Cleaned records: {len(cleaned):,}")
    print(f"Exact duplicates removed: {len(data) - len(cleaned):,}")
    print(f"Cleaned dataset saved to: {args.output}")


if __name__ == "__main__":
    main()
