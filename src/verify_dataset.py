"""
Verify all Fixed Dataset CSV files.

This script checks every CSV file inside:
data/raw/india/
data/raw/us/
"""

from pathlib import Path

import pandas as pd

from src.preprocessing import (
    REQUIRED_COLUMNS,
    clean_stock_data,
    get_data_quality_report,
)


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw"


# ============================================================
# VERIFY ONE FILE
# ============================================================

def verify_file(file_path: Path) -> bool:
    """
    Verify one CSV file.
    """

    print()
    print("-" * 60)
    print(f"Checking: {file_path}")
    print("-" * 60)

    try:

        # Read CSV
        df = pd.read_csv(file_path)

        print(f"Original rows: {len(df)}")

        # Show columns
        print(
            "Columns:",
            list(df.columns)
        )

        # Clean data
        cleaned_df = clean_stock_data(df)

        # Quality report
        report = get_data_quality_report(
            cleaned_df
        )

        print(
            f"Clean rows: {report['rows']}"
        )

        print(
            f"Date range: "
            f"{report['start_date'].date()} "
            f"to "
            f"{report['end_date'].date()}"
        )

        print(
            f"Missing values: "
            f"{report['missing_values']}"
        )

        print(
            f"Duplicate dates: "
            f"{report['duplicate_dates']}"
        )

        print("Status: OK")

        return True

    except Exception as error:

        print("Status: FAILED")
        print(f"Error: {error}")

        return False


# ============================================================
# VERIFY ALL DATASETS
# ============================================================

def verify_all_datasets():

    csv_files = sorted(
        RAW_DATA_PATH.rglob("*.csv")
    )

    if not csv_files:
        print(
            "No CSV files found inside data/raw/"
        )
        return

    print("=" * 60)
    print("FIXED DATASET VERIFICATION")
    print("=" * 60)

    print(
        f"CSV files found: {len(csv_files)}"
    )

    successful = 0
    failed = 0

    for file_path in csv_files:

        result = verify_file(
            file_path
        )

        if result:
            successful += 1
        else:
            failed += 1

    # --------------------------------------------------------
    # Final result
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)

    print(
        f"Successful: {successful}"
    )

    print(
        f"Failed:     {failed}"
    )

    print(
        f"Total:      {len(csv_files)}"
    )

    if failed == 0:
        print()
        print(
            "All Fixed Dataset files passed verification!"
        )
    else:
        print()
        print(
            "Some datasets need attention."
        )


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    verify_all_datasets()