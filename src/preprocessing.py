"""
Preprocessing module for the Stock Price Prediction project.

This module provides:
- Data validation
- Data cleaning
- Data quality reports
- Chronological train/validation/test splitting
"""

import pandas as pd


# ============================================================
# REQUIRED COLUMNS
# ============================================================

REQUIRED_COLUMNS = [
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
]


NUMERIC_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
]


# ============================================================
# VALIDATE DATA
# ============================================================

def validate_data(df: pd.DataFrame) -> None:
    """
    Validate the basic structure of a stock dataset.

    Parameters
    ----------
    df : pandas.DataFrame
        Stock market data.

    Raises
    ------
    ValueError
        If the dataset is empty or required columns are missing.
    """

    if df is None or df.empty:
        raise ValueError(
            "The dataset is empty."
        )

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )


# ============================================================
# CLEAN DATA
# ============================================================

def clean_stock_data(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Clean and prepare stock data.

    Operations:
    1. Validate required columns
    2. Convert Date to datetime
    3. Convert numerical columns
    4. Remove invalid rows
    5. Remove duplicate dates
    6. Sort chronologically
    """

    validate_data(df)

    # Work on a copy.
    df = df.copy()

    # --------------------------------------------------------
    # Convert Date
    # --------------------------------------------------------

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    # Remove invalid dates.
    df = df.dropna(
        subset=["Date"]
    )

    # --------------------------------------------------------
    # Convert numerical columns
    # --------------------------------------------------------

    for column in NUMERIC_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # --------------------------------------------------------
    # Remove rows with missing numerical values
    # --------------------------------------------------------

    df = df.dropna(
        subset=NUMERIC_COLUMNS
    )

    # --------------------------------------------------------
    # Remove duplicate dates
    # --------------------------------------------------------

    df = df.drop_duplicates(
        subset=["Date"],
        keep="last"
    )

    # --------------------------------------------------------
    # Sort chronologically
    # --------------------------------------------------------

    df = df.sort_values(
        "Date"
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "No valid records remain after cleaning."
        )

    return df


# ============================================================
# DATA QUALITY REPORT
# ============================================================

def get_data_quality_report(
    df: pd.DataFrame
) -> dict:
    """
    Return a basic data-quality report.
    """

    validate_data(df)

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(
            df.isna().sum().sum()
        ),
        "duplicate_dates": int(
            df["Date"].duplicated().sum()
        ),
        "start_date": df["Date"].min(),
        "end_date": df["Date"].max(),
    }


# ============================================================
# CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

def split_time_series(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15
):
    """
    Split time-series data chronologically.

    Default:
        70% Training
        15% Validation
        15% Testing

    No random shuffling is performed.

    Parameters
    ----------
    df : pandas.DataFrame
        Cleaned stock data.

    train_ratio : float
        Percentage of data used for training.

    validation_ratio : float
        Percentage of data used for validation.

    test_ratio : float
        Percentage of data used for testing.

    Returns
    -------
    tuple
        train_df, validation_df, test_df
    """

    validate_data(df)

    # --------------------------------------------------------
    # Validate ratios
    # --------------------------------------------------------

    total_ratio = (
        train_ratio
        + validation_ratio
        + test_ratio
    )

    if abs(total_ratio - 1.0) > 1e-9:
        raise ValueError(
            "Train, validation, and test ratios "
            "must add up to 1.0."
        )

    if (
        train_ratio <= 0
        or validation_ratio <= 0
        or test_ratio <= 0
    ):
        raise ValueError(
            "All split ratios must be greater than zero."
        )

    # --------------------------------------------------------
    # Make sure chronological order is preserved
    # --------------------------------------------------------

    df = df.sort_values(
        "Date"
    ).reset_index(drop=True)

    total_rows = len(df)

    # --------------------------------------------------------
    # Calculate split indexes
    # --------------------------------------------------------

    train_end = int(
        total_rows * train_ratio
    )

    validation_end = train_end + int(
        total_rows * validation_ratio
    )

    # --------------------------------------------------------
    # Create splits
    # --------------------------------------------------------

    train_df = df.iloc[
        :train_end
    ].copy()

    validation_df = df.iloc[
        train_end:validation_end
    ].copy()

    test_df = df.iloc[
        validation_end:
    ].copy()

    # --------------------------------------------------------
    # Safety checks
    # --------------------------------------------------------

    if (
        train_df.empty
        or validation_df.empty
        or test_df.empty
    ):
        raise ValueError(
            "One of the data splits is empty. "
            "The dataset may be too small."
        )

    return (
        train_df,
        validation_df,
        test_df
    )