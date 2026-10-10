from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# PROJECT IMPORTS
# ============================================================

from src.data_loader import (
    calculate_date_range,
    load_dynamic_data,
)


# ============================================================
# PATHS
# ============================================================

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed"
PREDICTIONS_PATH = PROJECT_ROOT / "outputs" / "predictions"
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics"
PLOTS_PATH = PROJECT_ROOT / "outputs" / "plots"


# ============================================================
# STOCK FILENAME MAPPING
# ============================================================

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
    Convert all possible market names into a standard value.

    Returns:
        'india' for Indian Market
        'us' for US Market
    """

    if market is None:
        return None

    value = str(market).strip().lower()

    if value in [
        "india",
        "indian",
        "indian market",
    ]:
        return "india"

    if value in [
        "us",
        "usa",
        "united states",
        "us market",
        "american",
    ]:
        return "us"

    return value


# ============================================================
# MARKET FOLDER
# ============================================================

def get_market_folder(market):
    """
    Return the correct raw-data folder.

    Indian Market -> data/raw/india
    US Market     -> data/raw/us
    """

    normalized_market = normalize_market(market)

    if normalized_market == "india":
        return RAW_DATA_PATH / "india"

    if normalized_market == "us":
        return RAW_DATA_PATH / "us"

    raise ValueError(
        f"Unknown market: {market}"
    )


# ============================================================
# STOCK FILE PATH
# ============================================================

def get_stock_raw_file(market, stock_name):
    """
    Build the exact raw CSV path for a stock.
    """

    if stock_name not in STOCK_FILENAMES:
        raise ValueError(
            f"Unknown stock: {stock_name}"
        )

    market_folder = get_market_folder(market)

    return market_folder / STOCK_FILENAMES[stock_name]


# ============================================================
# FIXED DATA LOADER
# ============================================================

def load_fixed_stock_data(
    market,
    stock_name,
    start_date=None,
    end_date=None,
):
    """
    Load a fixed dataset directly from the correct market folder.

    This deliberately does not depend on the market interpretation
    inside another function. This prevents TCS from accidentally
    being searched inside data/raw/us/.
    """

    file_path = get_stock_raw_file(
        market,
        stock_name,
    )

    if not file_path.exists():

        raise FileNotFoundError(
            f"Fixed dataset not found:\n"
            f"{file_path}\n\n"
            f"Please make sure the required CSV file exists "
            f"in the data/raw folder."
        )

    df = pd.read_csv(
        file_path
    )

    if df.empty:

        raise ValueError(
            f"The fixed dataset is empty:\n"
            f"{file_path}"
        )

    # --------------------------------------------------------
    # Date column
    # --------------------------------------------------------

    if "Date" not in df.columns:

        raise ValueError(
            f"'Date' column is missing from:\n"
            f"{file_path}"
        )

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["Date"]
    )

    # --------------------------------------------------------
    # Numeric columns
    # --------------------------------------------------------

    numeric_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    for column in numeric_columns:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    df = df.sort_values(
        "Date"
    ).reset_index(
        drop=True
    )

    # --------------------------------------------------------
    # Date filtering
    # --------------------------------------------------------

    if start_date is not None:

        start_timestamp = pd.to_datetime(
            start_date
        )

        df = df[
            df["Date"] >= start_timestamp
        ]

    if end_date is not None:

        end_timestamp = pd.to_datetime(
            end_date
        )

        # Include the complete end date.
        end_timestamp = (
            end_timestamp
            + pd.Timedelta(days=1)
        )

        df = df[
            df["Date"] < end_timestamp
        ]

    df = df.reset_index(
        drop=True
    )

    if df.empty:

        raise ValueError(
            f"No historical data is available for "
            f"{stock_name} for the selected date range."
        )

    return df


# ============================================================
# HISTORICAL DATA LOADER
# ============================================================

def load_stock_data_for_dashboard(
    data_source,
    market,
    stock_name,
    historical_period="1 Year",
    custom_start_date=None,
    custom_end_date=None,
):
    """
    Load historical data for the dashboard.

    Supports:
        Fixed Dataset
        Dynamic Data
    """

    # --------------------------------------------------------
    # Validate market
    # --------------------------------------------------------

    normalized_market = normalize_market(
        market
    )

    if normalized_market not in [
        "india",
        "us",
    ]:

        raise ValueError(
            f"Invalid market selected: {market}"
        )

    # --------------------------------------------------------
    # Determine date range
    # --------------------------------------------------------

    if historical_period == "Custom":

        if custom_start_date is None:
            raise ValueError(
                "Custom Start Date is required."
            )

        if custom_end_date is None:
            raise ValueError(
                "Custom End Date is required."
            )

        start_date = custom_start_date
        end_date = custom_end_date

    else:

        start_date, end_date = calculate_date_range(
            historical_period
        )

    # --------------------------------------------------------
    # Fixed Dataset
    # --------------------------------------------------------

    if data_source == "Fixed Dataset":

        return load_fixed_stock_data(
            market=normalized_market,
            stock_name=stock_name,
            start_date=start_date,
            end_date=end_date,
        )

    # --------------------------------------------------------
    # Dynamic Data
    # --------------------------------------------------------

    if data_source == "Dynamic Data":

        # Try the normalized market first.
        try:

            return load_dynamic_data(
                normalized_market,
                stock_name,
                start_date,
                end_date,
            )

        except Exception as first_error:

            # Some versions of data_loader.py may expect
            # "India" / "US" instead of "india" / "us".
            display_market = (
                "India"
                if normalized_market == "india"
                else "US"
            )

            try:

                return load_dynamic_data(
                    display_market,
                    stock_name,
                    start_date,
                    end_date,
                )

            except Exception:

                raise first_error

    raise ValueError(
        f"Unknown data source: {data_source}"
    )


# ============================================================
# HISTORICAL PERIOD FILTER
# ============================================================

def filter_historical_period(
    df,
    start_date=None,
    end_date=None,
):
    """
    Filter a dataframe by start/end dates.
    """

    if df is None or df.empty:
        return df

    result = df.copy()

    if "Date" in result.columns:

        result["Date"] = pd.to_datetime(
            result["Date"],
            errors="coerce",
        )

        if start_date is not None:

            result = result[
                result["Date"]
                >= pd.to_datetime(start_date)
            ]

        if end_date is not None:

            result = result[
                result["Date"]
                <= pd.to_datetime(end_date)
            ]

    return result.reset_index(
        drop=True
    )


# ============================================================
# HISTORICAL PRICE CHART
# ============================================================

def create_price_chart(
    df,
    stock_name,
):
    """
    Create historical closing-price chart.
    """

    if df is None or df.empty:
        return None

    if "Date" not in df.columns:
        raise ValueError(
            "Historical data must contain a Date column."
        )

    if "Close" not in df.columns:
        raise ValueError(
            "Historical data must contain a Close column."
        )

    chart_df = df.copy()

    chart_df["Date"] = pd.to_datetime(
        chart_df["Date"]
    )

    fig = px.line(
        chart_df,
        x="Date",
        y="Close",
        title=f"{stock_name} Historical Closing Price",
    )

    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Closing Price",
    )

    return fig


# ============================================================
# PREDICTION FILE LOADER
# ============================================================

def load_test_predictions(
    stock_name,
    model_name=None,
):
    """
    Load test prediction data.

    If model_name is supplied, the corresponding file is loaded.
    """

    filename = STOCK_FILENAMES[
        stock_name
    ].replace(
        ".csv",
        "",
    )

    # --------------------------------------------------------
    # If model supplied
    # --------------------------------------------------------

    if model_name is not None:

        file_path = (
            PREDICTIONS_PATH
            / f"{filename}_{model_name}_test_predictions.csv"
        )

        if not file_path.exists():

            raise FileNotFoundError(
                f"Test prediction file not found:\n"
                f"{file_path}"
            )

        return pd.read_csv(
            file_path
        )

    # --------------------------------------------------------
    # If no model supplied, try combined file
    # --------------------------------------------------------

    combined_file = (
        PREDICTIONS_PATH
        / f"{filename}_test_predictions.csv"
    )

    if combined_file.exists():

        return pd.read_csv(
            combined_file
        )

    raise FileNotFoundError(
        f"No test prediction file found for {stock_name}."
    )


# ============================================================
# COLUMN DETECTION
# ============================================================

def find_actual_column(df):
    """
    Find the actual/real closing-price column.

    Supports several possible column names generated
    by different prediction scripts.
    """

    preferred_names = [
        "Actual_Close",
        "Actual Close",
        "Actual",
        "actual",
        "Close",
        "Actual_Price",
        "Actual Price",
        "y_true",
        "actual_close",
    ]

    for name in preferred_names:

        if name in df.columns:
            return name

    # Case-insensitive search
    for column in df.columns:

        normalized = (
            str(column)
            .strip()
            .lower()
            .replace(" ", "_")
        )

        if normalized in [
            "actual_close",
            "actual",
            "close",
            "actual_price",
            "y_true",
        ]:

            return column

    # Search by meaning
    for column in df.columns:

        normalized = str(
            column
        ).lower()

        if (
            "actual" in normalized
            and (
                "close" in normalized
                or "price" in normalized
            )
        ):

            return column

    return None


def find_prediction_column(
    df,
    model_name,
):
    """
    Find the prediction column for LSTM/GRU/ARIMA.

    Supports several possible naming conventions.
    """

    model_upper = str(
        model_name
    ).upper()

    preferred_names = [
        f"{model_upper}_Predicted_Close",
        f"{model_upper}_Predicted",
        f"{model_upper}_Prediction",
        f"{model_upper}_Predicted_Price",
        f"{model_upper}_Close",
        f"{model_upper}_prediction",
        f"{model_upper}_predicted_close",
    ]

    for name in preferred_names:

        if name in df.columns:
            return name

    # Case-insensitive search
    for column in df.columns:

        normalized = (
            str(column)
            .strip()
            .lower()
            .replace(" ", "_")
        )

        if (
            model_upper.lower() in normalized
            and (
                "pred" in normalized
                or "forecast" in normalized
            )
        ):

            return column

    # Generic prediction columns
    generic_names = [
        "Predicted_Close",
        "Predicted",
        "Prediction",
        "Forecast",
        "predicted_close",
        "prediction",
        "forecast",
    ]

    for name in generic_names:

        if name in df.columns:
            return name

    return None


# ============================================================
# PREDICTION COLUMN RESOLUTION
# ============================================================

def resolve_prediction_columns(
    predictions_df,
    model_name,
):
    """
    Resolve actual and prediction columns dynamically.
    """

    actual_column = find_actual_column(
        predictions_df
    )

    prediction_column = find_prediction_column(
        predictions_df,
        model_name,
    )

    if actual_column is None:

        raise ValueError(
            "Could not identify the actual closing-price "
            f"column.\n\nAvailable columns: "
            f"{list(predictions_df.columns)}"
        )

    if prediction_column is None:

        raise ValueError(
            f"Could not identify the {model_name} "
            "prediction column.\n\n"
            f"Available columns: "
            f"{list(predictions_df.columns)}"
        )

    return (
        actual_column,
        prediction_column,
    )


# ============================================================
# PREDICTION CHART
# ============================================================

def create_prediction_chart(
    predictions_df,
    model_name,
    stock_name,
):
    """
    Create actual vs predicted closing-price chart.
    """

    if predictions_df is None or predictions_df.empty:

        raise ValueError(
            "Prediction dataframe is empty."
        )

    actual_column, prediction_column = (
        resolve_prediction_columns(
            predictions_df,
            model_name,
        )
    )

    chart_df = predictions_df.copy()

    # --------------------------------------------------------
    # Determine x-axis
    # --------------------------------------------------------

    date_column = None

    for column in [
        "Date",
        "date",
        "Timestamp",
    ]:

        if column in chart_df.columns:

            date_column = column
            break

    # --------------------------------------------------------
    # Create chart
    # --------------------------------------------------------

    fig = go.Figure()

    if date_column is not None:

        chart_df[date_column] = pd.to_datetime(
            chart_df[date_column],
            errors="coerce",
        )

        x_values = chart_df[
            date_column
        ]

        x_title = "Date"

    else:

        x_values = list(
            range(
                len(chart_df)
            )
        )

        x_title = "Observation"

    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=chart_df[
                actual_column
            ],
            mode="lines",
            name="Actual Close",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=chart_df[
                prediction_column
            ],
            mode="lines",
            name=f"{model_name} Predicted Close",
        )
    )

    fig.update_layout(
        title=(
            f"{stock_name} - Actual vs "
            f"{model_name} Prediction"
        ),
        xaxis_title=x_title,
        yaxis_title="Closing Price",
        hovermode="x unified",
    )

    return fig


# ============================================================
# PREDICTION ERROR CALCULATION
# ============================================================

def calculate_prediction_errors(
    predictions_df,
    model_name,
):
    """
    Calculate prediction errors.
    """

    if predictions_df is None or predictions_df.empty:

        raise ValueError(
            "Prediction dataframe is empty."
        )

    actual_column, prediction_column = (
        resolve_prediction_columns(
            predictions_df,
            model_name,
        )
    )

    result = predictions_df.copy()

    result["Actual"] = pd.to_numeric(
        result[actual_column],
        errors="coerce",
    )

    result["Predicted"] = pd.to_numeric(
        result[prediction_column],
        errors="coerce",
    )

    result["Error"] = (
        result["Actual"]
        - result["Predicted"]
    )

    result["Absolute_Error"] = (
        result["Error"].abs()
    )

    return result


# ============================================================
# ERROR CHART
# ============================================================

def create_error_chart(
    error_df,
    stock_name,
    model_name,
):
    """
    Create prediction error chart.
    """

    if error_df is None or error_df.empty:
        return None

    if "Error" not in error_df.columns:

        raise ValueError(
            "Error dataframe must contain an Error column."
        )

    date_column = None

    for column in [
        "Date",
        "date",
        "Timestamp",
    ]:

        if column in error_df.columns:

            date_column = column
            break

    if date_column is not None:

        x_values = pd.to_datetime(
            error_df[date_column],
            errors="coerce",
        )

        x_title = "Date"

    else:

        x_values = list(
            range(
                len(error_df)
            )
        )

        x_title = "Observation"

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=error_df["Error"],
            mode="lines",
            name="Prediction Error",
        )
    )

    fig.update_layout(
        title=(
            f"{stock_name} - "
            f"{model_name} Prediction Error"
        ),
        xaxis_title=x_title,
        yaxis_title="Error",
        hovermode="x unified",
    )

    return fig


# ============================================================
# EVALUATION RESULTS
# ============================================================

def load_evaluation_results(
    stock_name,
):
    """
    Load evaluation metrics for a stock.
    """

    filename = STOCK_FILENAMES[
        stock_name
    ].replace(
        ".csv",
        "",
    )

    file_path = (
        METRICS_PATH
        / f"{filename}_evaluation.csv"
    )

    if not file_path.exists():

        raise FileNotFoundError(
            f"Evaluation file not found:\n"
            f"{file_path}"
        )

    return pd.read_csv(
        file_path
    )


# ============================================================
# FUTURE PREDICTIONS
# ============================================================

def load_future_predictions(
    stock_name,
    prediction_days,
    model_name=None,
):
    """
    Load future prediction data.

    If model_name is supplied, load that model's file.
    """

    filename = STOCK_FILENAMES[
        stock_name
    ].replace(
        ".csv",
        "",
    )

    # --------------------------------------------------------
    # Model-specific future file
    # --------------------------------------------------------

    if model_name is not None:

        file_path = (
            PREDICTIONS_PATH
            / f"{filename}_{model_name}_future_"
            f"{prediction_days}_days.csv"
        )

        if not file_path.exists():

            raise FileNotFoundError(
                f"Future prediction file not found:\n"
                f"{file_path}"
            )

        return pd.read_csv(
            file_path
        )

    # --------------------------------------------------------
    # Combined future file
    # --------------------------------------------------------

    combined_file = (
        PREDICTIONS_PATH
        / f"{filename}_future_"
        f"{prediction_days}_days.csv"
    )

    if combined_file.exists():

        return pd.read_csv(
            combined_file
        )

    raise FileNotFoundError(
        f"No future prediction file found for "
        f"{stock_name}."
    )


# ============================================================
# FUTURE PREDICTION CHART
# ============================================================

def create_future_prediction_chart(
    future_df,
    stock_name,
):
    """
    Create future prediction chart.

    Automatically detects model prediction columns.
    """

    if future_df is None or future_df.empty:
        return None

    df = future_df.copy()

    # --------------------------------------------------------
    # Find date column
    # --------------------------------------------------------

    date_column = None

    for column in [
        "Date",
        "date",
        "Timestamp",
    ]:

        if column in df.columns:

            date_column = column
            break

    # --------------------------------------------------------
    # Find prediction columns
    # --------------------------------------------------------

    prediction_columns = []

    for column in df.columns:

        normalized = (
            str(column)
            .lower()
        )

        if (
            "pred" in normalized
            or "forecast" in normalized
        ):

            prediction_columns.append(
                column
            )

    # --------------------------------------------------------
    # If no prediction columns exist
    # --------------------------------------------------------

    if not prediction_columns:

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        prediction_columns = [
            column
            for column in numeric_columns
            if column not in [
                "Day",
                "Prediction_Day",
            ]
        ]

    if not prediction_columns:
        return None

    # --------------------------------------------------------
    # X-axis
    # --------------------------------------------------------

    if date_column is not None:

        x_values = pd.to_datetime(
            df[date_column],
            errors="coerce",
        )

        x_title = "Date"

    else:

        x_values = list(
            range(
                len(df)
            )
        )

        x_title = "Prediction Day"

    # --------------------------------------------------------
    # Chart
    # --------------------------------------------------------

    fig = go.Figure()

    for column in prediction_columns:

        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=df[column],
                mode="lines+markers",
                name=str(column),
            )
        )

    fig.update_layout(
        title=(
            f"{stock_name} Future Price Prediction"
        ),
        xaxis_title=x_title,
        yaxis_title="Predicted Closing Price",
        hovermode="x unified",
    )

    return fig


# ============================================================
# TRAINING HISTORY LOADER
# ============================================================

def load_training_history(
    stock_name,
    model_name,
):
    """
    Load the best available deep-learning training history.

    Preference:
        1. History containing loss + val_loss
        2. Other history containing loss

    FINAL histories without validation loss are not preferred
    because the evaluation tab should show training vs validation.
    """

    filename = STOCK_FILENAMES[
        stock_name
    ].replace(
        ".csv",
        "",
    )

    candidate_files = []

    patterns = [
        f"{filename}_{model_name}_*_history.csv",
        f"{filename}_{model_name}*_history.csv",
        f"{filename}_{model_name}*_training_history.csv",
        f"{filename}_{model_name}_training_history.csv",
    ]

    for pattern in patterns:

        candidate_files.extend(
            METRICS_PATH.glob(
                pattern
            )
        )

    # Remove duplicates
    unique_files = []

    seen = set()

    for file_path in candidate_files:

        if file_path not in seen:

            unique_files.append(
                file_path
            )

            seen.add(
                file_path
            )

    # --------------------------------------------------------
    # Read histories
    # --------------------------------------------------------

    valid_histories = []

    for file_path in unique_files:

        try:

            history = pd.read_csv(
                file_path
            )

            if "loss" in history.columns:

                valid_histories.append(
                    (
                        file_path,
                        history,
                    )
                )

        except Exception:
            continue

    if not valid_histories:
        return None

    # --------------------------------------------------------
    # Prefer validation history
    # --------------------------------------------------------

    validation_histories = [
        item
        for item in valid_histories
        if "val_loss" in item[1].columns
    ]

    if validation_histories:

        # Prefer non-FINAL files because the FINAL
        # histories may not contain validation loss.
        non_final = [
            item
            for item in validation_histories
            if "FINAL" not in item[0].name.upper()
        ]

        if non_final:

            return non_final[0][1]

        return validation_histories[0][1]

    # --------------------------------------------------------
    # Fall back to any valid history
    # --------------------------------------------------------

    return valid_histories[0][1]


# ============================================================
# TRAINING LOSS CHART
# ============================================================

def create_training_loss_chart(
    history_df,
    model_name,
):
    """
    Create training and validation loss chart.

    IMPORTANT:
    This function accepts exactly TWO arguments:
        history_df
        model_name
    """

    if history_df is None or history_df.empty:

        return None

    if "loss" not in history_df.columns:

        raise ValueError(
            "Training history must contain a loss column."
        )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            y=history_df["loss"],
            mode="lines",
            name="Training Loss",
        )
    )

    if "val_loss" in history_df.columns:

        fig.add_trace(
            go.Scatter(
                y=history_df["val_loss"],
                mode="lines",
                name="Validation Loss",
            )
        )

    fig.update_layout(
        title=(
            f"{model_name} Training and Validation Loss"
        ),
        xaxis_title="Epoch",
        yaxis_title="Loss",
        hovermode="x unified",
    )

    return fig