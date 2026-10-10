"""
Create processed datasets and chronological
training/validation/testing datasets.
"""

from pathlib import Path

import pandas as pd

from src.preprocessing import (
    clean_stock_data,
    split_time_series,
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw"

PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
)


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

def create_output_directories():
    """
    Create directories required for processed datasets.
    """

    PROCESSED_DATA_PATH.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# PROCESS ONE CSV
# ============================================================

def process_file(
    file_path: Path
):
    """
    Clean one stock CSV and create:
    - cleaned dataset
    - training dataset
    - validation dataset
    - testing dataset
    """

    print()
    print("=" * 70)
    print(f"Processing: {file_path.name}")
    print("=" * 70)

    # --------------------------------------------------------
    # Read raw data
    # --------------------------------------------------------

    df = pd.read_csv(
        file_path
    )

    print(
        f"Raw rows: {len(df)}"
    )

    # --------------------------------------------------------
    # Clean
    # --------------------------------------------------------

    cleaned_df = clean_stock_data(
        df
    )

    print(
        f"Clean rows: {len(cleaned_df)}"
    )

    # --------------------------------------------------------
    # Split chronologically
    # --------------------------------------------------------

    (
        train_df,
        validation_df,
        test_df
    ) = split_time_series(
        cleaned_df
    )

    # --------------------------------------------------------
    # Generate file names
    # --------------------------------------------------------

    stock_name = file_path.stem

    cleaned_path = (
        PROCESSED_DATA_PATH
        / f"{stock_name}_processed.csv"
    )

    train_path = (
        PROCESSED_DATA_PATH
        / f"{stock_name}_train.csv"
    )

    validation_path = (
        PROCESSED_DATA_PATH
        / f"{stock_name}_validation.csv"
    )

    test_path = (
        PROCESSED_DATA_PATH
        / f"{stock_name}_test.csv"
    )

    # --------------------------------------------------------
    # Save processed datasets
    # --------------------------------------------------------

    cleaned_df.to_csv(
        cleaned_path,
        index=False
    )

    train_df.to_csv(
        train_path,
        index=False
    )

    validation_df.to_csv(
        validation_path,
        index=False
    )

    test_df.to_csv(
        test_path,
        index=False
    )

    # --------------------------------------------------------
    # Display information
    # --------------------------------------------------------

    print()
    print("Training:")
    print(
        f"  Rows: {len(train_df)}"
    )
    print(
        f"  Date: "
        f"{train_df['Date'].min().date()} "
        f"to "
        f"{train_df['Date'].max().date()}"
    )

    print()
    print("Validation:")
    print(
        f"  Rows: {len(validation_df)}"
    )
    print(
        f"  Date: "
        f"{validation_df['Date'].min().date()} "
        f"to "
        f"{validation_df['Date'].max().date()}"
    )

    print()
    print("Testing:")
    print(
        f"  Rows: {len(test_df)}"
    )
    print(
        f"  Date: "
        f"{test_df['Date'].min().date()} "
        f"to "
        f"{test_df['Date'].max().date()}"
    )

    print()
    print("Saved:")
    print(f"  {cleaned_path.name}")
    print(f"  {train_path.name}")
    print(f"  {validation_path.name}")
    print(f"  {test_path.name}")


# ============================================================
# PROCESS ALL DATASETS
# ============================================================

def process_all_datasets():
    """
    Process every raw CSV file.
    """

    create_output_directories()

    csv_files = sorted(
        RAW_DATA_PATH.rglob("*.csv")
    )

    if not csv_files:
        raise FileNotFoundError(
            "No CSV files found in data/raw/."
        )

    print("=" * 70)
    print("TIME-SERIES DATA PREPROCESSING")
    print("=" * 70)

    print(
        f"Datasets found: {len(csv_files)}"
    )

    for file_path in csv_files:

        process_file(
            file_path
        )

    print()
    print("=" * 70)
    print("PROCESSING COMPLETED")
    print("=" * 70)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    process_all_datasets()