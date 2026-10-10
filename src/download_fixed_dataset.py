"""
Download real historical stock data for the Fixed Dataset.

The data is downloaded from Yahoo Finance using yfinance
and saved locally as CSV files.

This script is normally run only when creating or updating
the Fixed Dataset.
"""

from pathlib import Path
from datetime import date

import pandas as pd
import yfinance as yf

from src.config import MARKETS


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw"


# ============================================================
# FILE-NAME CONVERSION
# ============================================================

def create_filename(stock_name: str) -> str:
    """
    Convert a stock display name into a CSV filename.

    Example:
        TCS -> TCS.csv
        Reliance Industries -> Reliance_Industries.csv
        Alphabet (Google) -> Alphabet_Google.csv
    """

    filename = (
        stock_name
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
    )

    return f"{filename}.csv"


# ============================================================
# DOWNLOAD ONE STOCK
# ============================================================

def download_stock_data(
    market: str,
    stock_name: str,
    ticker: str
) -> None:
    """
    Download historical daily data for one stock
    and save it as a CSV file.
    """

    # --------------------------------------------------------
    # Select market folder
    # --------------------------------------------------------

    if market == "Indian Market":
        market_folder = RAW_DATA_PATH / "india"
    else:
        market_folder = RAW_DATA_PATH / "us"

    market_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # File path
    # --------------------------------------------------------

    filename = create_filename(stock_name)

    file_path = market_folder / filename

    # --------------------------------------------------------
    # Download maximum available historical data
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print(f"Downloading: {stock_name}")
    print(f"Ticker:      {ticker}")
    print(f"Market:      {market}")
    print("=" * 60)

    try:
        df = yf.download(
            ticker,
            period="max",
            interval="1d",
            auto_adjust=False,
            progress=True
        )

    except Exception as error:
        print(f"ERROR downloading {ticker}:")
        print(error)
        return

    # --------------------------------------------------------
    # Check whether data was returned
    # --------------------------------------------------------

    if df is None or df.empty:
        print(f"WARNING: No data received for {ticker}")
        return

    # --------------------------------------------------------
    # Handle MultiIndex columns
    # --------------------------------------------------------

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # --------------------------------------------------------
    # Reset Date index
    # --------------------------------------------------------

    df = df.reset_index()

    # --------------------------------------------------------
    # Keep required columns
    # --------------------------------------------------------

    required_columns = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        print(
            f"ERROR: Missing columns for {ticker}: "
            f"{missing_columns}"
        )
        return

    df = df[required_columns].copy()

    # --------------------------------------------------------
    # Clean Date column
    # --------------------------------------------------------

    df["Date"] = pd.to_datetime(df["Date"])

    # --------------------------------------------------------
    # Remove duplicate dates
    # --------------------------------------------------------

    df = df.drop_duplicates(
        subset=["Date"]
    )

    # --------------------------------------------------------
    # Sort by date
    # --------------------------------------------------------

    df = df.sort_values(
        "Date"
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Remove rows with missing required values
    # --------------------------------------------------------

    df = df.dropna(
        subset=[
            "Open",
            "High",
            "Low",
            "Close",
            "Volume"
        ]
    )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    df.to_csv(
        file_path,
        index=False
    )

    # --------------------------------------------------------
    # Display result
    # --------------------------------------------------------

    print(f"Saved to: {file_path}")
    print(f"Rows:     {len(df)}")
    print(
        f"Date range: "
        f"{df['Date'].min().date()} "
        f"to "
        f"{df['Date'].max().date()}"
    )


# ============================================================
# DOWNLOAD ALL STOCKS
# ============================================================

def download_all_stocks() -> None:
    """
    Download historical data for all supported stocks.
    """

    print()
    print("=" * 60)
    print("STOCK PRICE PREDICTION")
    print("FIXED DATASET DOWNLOAD")
    print("=" * 60)

    print(f"Download date: {date.today()}")

    total_stocks = sum(
        len(stocks)
        for stocks in MARKETS.values()
    )

    print(f"Total stocks: {total_stocks}")

    # --------------------------------------------------------
    # Loop through markets
    # --------------------------------------------------------

    for market, stocks in MARKETS.items():

        print()
        print("#" * 60)
        print(f"MARKET: {market}")
        print("#" * 60)

        # ----------------------------------------------------
        # Loop through stocks
        # ----------------------------------------------------

        for stock_name, ticker in stocks.items():

            download_stock_data(
                market=market,
                stock_name=stock_name,
                ticker=ticker
            )

    print()
    print("=" * 60)
    print("FIXED DATASET DOWNLOAD COMPLETED")
    print("=" * 60)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    download_all_stocks()