"""
Verify all processed datasets for all supported stocks.

This script checks:
1. Required processed files exist.
2. Files can be loaded.
3. Required columns are present.
4. Files contain data.
5. Date column is valid.
6. Numeric columns contain valid values.

Run from the project root:
    python src\verify_all_processed_data.py
"""

import os
import sys

import pandas as pd

# ------------------------------------------------------------------
# Add the project root directory to Python's import path.
# This allows "from src.config import MARKETS" to work when this
# file is executed using:
#
#     python src\verify_all_processed_data.py
# ------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import MARKETS


# ------------------------------------------------------------------
# Project paths
# ------------------------------------------------------------------
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")


# ------------------------------------------------------------------
# Required columns
# ------------------------------------------------------------------
REQUIRED_COLUMNS = [
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
]


# ------------------------------------------------------------------
# Stock filename conversion
# ------------------------------------------------------------------
def stock_name_to_filename(stock_name):
    """
    Convert stock display name into the filename prefix used
    by the processed datasets.
    """

    filename = stock_name.replace(" (Google)", "_Google")
    filename = filename.replace(" ", "_")

    return filename


# ------------------------------------------------------------------
# Verify one processed file
# ------------------------------------------------------------------
def verify_file(file_path):
    """
    Verify one processed CSV file.
    """

    if not os.path.exists(file_path):
        return False, "File does not exist."

    try:
        df = pd.read_csv(file_path)
    except Exception as error:
        return False, f"Could not read CSV: {error}"

    # Check required columns
    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        return False, f"Missing columns: {missing_columns}"

    # Check that file contains rows
    if df.empty:
        return False, "File is empty."

    # Check Date column
    try:
        dates = pd.to_datetime(df["Date"], errors="coerce")

        if dates.isna().any():
            return False, "Date column contains invalid dates."

    except Exception as error:
        return False, f"Date validation failed: {error}"

    # Check numeric columns
    numeric_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    for column in numeric_columns:

        numeric_values = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        if numeric_values.isna().any():
            return False, (
                f"Column '{column}' contains invalid "
                f"numeric values."
            )

    return True, "Valid"


# ------------------------------------------------------------------
# Main verification
# ------------------------------------------------------------------
def main():

    print("=" * 70)
    print("VERIFYING ALL PROCESSED STOCK DATASETS")
    print("=" * 70)

    print(f"Processed data directory:")
    print(PROCESSED_DIR)
    print()

    total_stocks = 0
    passed_stocks = 0
    failed_stocks = 0

    total_files = 0
    passed_files = 0
    failed_files = 0

    # --------------------------------------------------------------
    # Iterate through all markets
    # --------------------------------------------------------------
    for market_name, stocks in MARKETS.items():

        print()
        print("-" * 70)
        print(f"MARKET: {market_name}")
        print("-" * 70)

        for stock_name in stocks:

            total_stocks += 1

            filename = stock_name_to_filename(stock_name)

            print()
            print(f"Stock: {stock_name}")

            stock_passed = True

            # ------------------------------------------------------
            # Four required processed files
            # ------------------------------------------------------
            required_files = [
                f"{filename}_processed.csv",
                f"{filename}_train.csv",
                f"{filename}_validation.csv",
                f"{filename}_test.csv",
            ]

            for required_file in required_files:

                total_files += 1

                file_path = os.path.join(
                    PROCESSED_DIR,
                    required_file,
                )

                is_valid, message = verify_file(file_path)

                if is_valid:

                    passed_files += 1

                    print(
                        f"  PASS: {required_file}"
                    )

                else:

                    failed_files += 1
                    stock_passed = False

                    print(
                        f"  FAIL: {required_file}"
                    )

                    print(
                        f"        {message}"
                    )

            if stock_passed:

                passed_stocks += 1

                print(
                    f"  RESULT: {stock_name} PASSED"
                )

            else:

                failed_stocks += 1

                print(
                    f"  RESULT: {stock_name} FAILED"
                )

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    print()
    print("=" * 70)
    print("FINAL VERIFICATION SUMMARY")
    print("=" * 70)

    print(
        f"Total stocks checked : {total_stocks}"
    )

    print(
        f"Passed stocks        : {passed_stocks}"
    )

    print(
        f"Failed stocks        : {failed_stocks}"
    )

    print()

    print(
        f"Total files checked  : {total_files}"
    )

    print(
        f"Passed files         : {passed_files}"
    )

    print(
        f"Failed files         : {failed_files}"
    )

    print()

    if failed_stocks == 0 and failed_files == 0:

        print(
            "ALL 10 STOCKS HAVE VALID PROCESSED DATASETS."
        )

        print(
            "PROJECT DATA VERIFICATION: SUCCESS"
        )

        return 0

    else:

        print(
            "PROJECT DATA VERIFICATION: FAILED"
        )

        print(
            "Please check the failed files listed above."
        )

        return 1


# ------------------------------------------------------------------
# Program entry point
# ------------------------------------------------------------------
if __name__ == "__main__":
    sys.exit(main())