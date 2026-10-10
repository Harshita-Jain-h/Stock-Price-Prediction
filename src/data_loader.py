"""
Data loading utilities for the Stock Price Prediction System.

Supports:
1. Fixed Dataset
2. Dynamic Data using Yahoo Finance
"""

import os
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf


# ============================================================
# STOCK CONFIGURATION
# ============================================================

STOCKS = {
    "india": {
        "TCS": "TCS.NS",
        "Infosys": "INFY.NS",
        "Reliance Industries": "RELIANCE.NS",
        "HDFC Bank": "HDFCBANK.NS",
        "ICICI Bank": "ICICIBANK.NS",
    },
    "us": {
        "Apple": "AAPL",
        "Microsoft": "MSFT",
        "Alphabet (Google)": "GOOGL",
        "Amazon": "AMZN",
        "NVIDIA": "NVDA",
    },
}


STOCK_FILENAMES = {
    "TCS": "TCS.csv",
    "Infosys": "Infosys.csv",
    "Reliance Industries": "Reliance_Industries.csv",
    "HDFC Bank": "HDFC_Bank.csv",
    "ICICI Bank": "ICICI_Bank.csv",
    "Apple": "Apple.csv",
    "Microsoft": "Microsoft.csv",
    "Alphabet (Google)": "Alphabet_Google.csv",
    "Amazon": "Amazon.csv",
    "NVIDIA": "NVIDIA.csv",
}


# ============================================================
# MARKET NORMALIZATION
# ============================================================

def normalize_market(market):
    """
    Convert different market names into a standard format.

    Supported:
        India / Indian / india / indian -> india
        US / USA / us / United States -> us
    """

    if market is None:
        raise ValueError("Market cannot be None.")

    market = str(market).strip().lower()

    if market in {
        "india",
        "indian",
        "indian market",
        "india market",
    }:
        return "india"

    if market in {
        "us",
        "usa",
        "u.s.",
        "u.s",
        "us market",
        "american",
        "united states",
        "united states market",
    }:
        return "us"

    raise ValueError(f"Unsupported market: {market}")


# ============================================================
# DATE RANGE CALCULATION
# ============================================================

def calculate_date_range(historical_period):
    """
    Calculate start and end dates for the selected historical period.

    Supported:
        1 Year
        2 Years
        3 Years
        5 Years
        10 Years

    Returns:
        start_date, end_date
    """

    today = datetime.now().date()

    period_mapping = {
        "1 Year": 1,
        "2 Years": 2,
        "3 Years": 3,
        "5 Years": 5,
        "10 Years": 10,
    }

    if historical_period not in period_mapping:
        raise ValueError(
            f"Unsupported historical period: {historical_period}"
        )

    years = period_mapping[historical_period]

    try:
        start_date = today.replace(year=today.year - years)
    except ValueError:
        # Handles leap-day situations
        start_date = today - timedelta(days=365 * years)

    end_date = today

    return start_date, end_date


# ============================================================
# STOCK SYMBOL
# ============================================================

def get_stock_symbol(market, stock_name):
    """
    Return Yahoo Finance ticker symbol for a stock.
    """

    normalized_market = normalize_market(market)

    if stock_name not in STOCKS[normalized_market]:
        raise ValueError(
            f"Unsupported stock '{stock_name}' for market '{normalized_market}'."
        )

    return STOCKS[normalized_market][stock_name]


# ============================================================
# DYNAMIC DATA
# ============================================================

def load_dynamic_data(
    market,
    stock_name,
    start_date,
    end_date,
):
    """
    Download historical stock data dynamically from Yahoo Finance.

    Parameters:
        market:
            India / Indian / india / US / USA / us

        stock_name:
            Predefined stock name.

        start_date:
            Beginning date.

        end_date:
            Ending date.

    Returns:
        pandas DataFrame
    """

    normalized_market = normalize_market(market)

    ticker = get_stock_symbol(
        normalized_market,
        stock_name,
    )

    # Convert dates to strings understood by yfinance.
    start_date_str = pd.Timestamp(start_date).strftime("%Y-%m-%d")

    # yfinance treats end as exclusive.
    # Add one day so today's data can be included.
    end_date_inclusive = pd.Timestamp(end_date) + pd.Timedelta(days=1)

    end_date_str = end_date_inclusive.strftime("%Y-%m-%d")

    try:
        data = yf.download(
            ticker,
            start=start_date_str,
            end=end_date_str,
            progress=False,
            auto_adjust=False,
        )

    except Exception as error:
        raise RuntimeError(
            f"Unable to download data for {stock_name} ({ticker}). "
            f"Please check your internet connection or Yahoo Finance availability. "
            f"Original error: {error}"
        )

    if data is None or data.empty:
        raise ValueError(
            f"No historical data was returned for "
            f"{stock_name} ({ticker}) between "
            f"{start_date_str} and {end_date_str}."
        )

    # --------------------------------------------------------
    # Handle MultiIndex columns returned by yfinance
    # --------------------------------------------------------

    if isinstance(data.columns, pd.MultiIndex):
        try:
            data.columns = data.columns.get_level_values(0)
        except Exception:
            data.columns = [
                column[0] if isinstance(column, tuple) else column
                for column in data.columns
            ]

    data = data.reset_index()

    # --------------------------------------------------------
    # Rename Date column if required
    # --------------------------------------------------------

    if "Date" not in data.columns:

        date_columns = [
            column
            for column in data.columns
            if str(column).lower() == "date"
        ]

        if date_columns:
            data.rename(
                columns={date_columns[0]: "Date"},
                inplace=True,
            )

    # --------------------------------------------------------
    # Required columns
    # --------------------------------------------------------

    required_columns = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Downloaded data for {stock_name} is missing columns: "
            f"{missing_columns}"
        )

    data = data[required_columns].copy()

    # --------------------------------------------------------
    # Clean data
    # --------------------------------------------------------

    data["Date"] = pd.to_datetime(
        data["Date"],
        errors="coerce",
    )

    numeric_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    data.dropna(
        subset=["Date", "Open", "High", "Low", "Close"],
        inplace=True,
    )

    data.sort_values(
        "Date",
        inplace=True,
    )

    data.reset_index(
        drop=True,
        inplace=True,
    )

    if data.empty:
        raise ValueError(
            f"No valid historical data remains for "
            f"{stock_name} ({ticker}) after cleaning."
        )

    return data


# ============================================================
# FIXED DATA
# ============================================================

def load_fixed_data(
    market,
    stock_name,
    start_date,
    end_date,
):
    """
    Load stock data from the locally stored fixed dataset.
    """

    normalized_market = normalize_market(market)

    if stock_name not in STOCK_FILENAMES:
        raise ValueError(
            f"Unsupported stock: {stock_name}"
        )

    filename = STOCK_FILENAMES[stock_name]

    project_root = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )

    file_path = os.path.join(
        project_root,
        "data",
        "raw",
        normalized_market,
        filename,
    )

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Fixed dataset not found: {file_path}"
        )

    data = pd.read_csv(file_path)

    if "Date" not in data.columns:
        raise ValueError(
            f"Date column not found in {file_path}"
        )

    data["Date"] = pd.to_datetime(
        data["Date"],
        errors="coerce",
    )

    data.dropna(
        subset=["Date"],
        inplace=True,
    )

    start_timestamp = pd.Timestamp(start_date)
    end_timestamp = pd.Timestamp(end_date)

    data = data[
        (data["Date"] >= start_timestamp)
        & (data["Date"] <= end_timestamp)
    ].copy()

    data.sort_values(
        "Date",
        inplace=True,
    )

    data.reset_index(
        drop=True,
        inplace=True,
    )

    if data.empty:
        raise ValueError(
            f"No fixed historical data available for "
            f"{stock_name} between {start_date} and {end_date}."
        )

    return data