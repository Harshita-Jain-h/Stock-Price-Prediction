"""
Future stock-price forecasting module.

Generates future closing-price predictions for:
1 trading day
7 trading days
15 trading days
30 trading days

Models:
- LSTM
- GRU
- ARIMA

Important:
Historical test-set predictions and future forecasts
are handled separately.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from tensorflow.keras.models import load_model

from src.config import PREDICTION_PERIODS
from models.arima_model import forecast_arima


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
)

FINAL_MODEL_PATH = (
    PROJECT_ROOT
    / "saved_models"
    / "final"
)

SCALER_PATH = (
    PROJECT_ROOT
    / "saved_models"
    / "scalers"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "predictions"
)


# ============================================================
# STOCK CONFIGURATION
# ============================================================

STOCK_NAME = "TCS"

FEATURES = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
]

TARGET_COLUMN = "Close"


# ============================================================
# FIND FINAL DEEP LEARNING MODEL
# ============================================================

def find_final_deep_learning_model(
    stock_name,
    model_name,
):
    """
    Find the finalized LSTM or GRU model.
    """

    matching_files = list(
        FINAL_MODEL_PATH.glob(
            f"{stock_name}_{model_name}_FINAL_*.keras"
        )
    )

    if not matching_files:
        raise FileNotFoundError(
            f"Final {model_name} model not found for "
            f"{stock_name}.\n"
            f"Expected location:\n"
            f"{FINAL_MODEL_PATH}"
        )

    return matching_files[0]


# ============================================================
# FIND FINAL SCALER
# ============================================================

def find_final_scaler(
    stock_name,
    model_name,
):
    """
    Find the scaler corresponding to the
    finalized LSTM or GRU model.
    """

    model_file = find_final_deep_learning_model(
        stock_name,
        model_name,
    )

    model_stem = model_file.stem

    if "_seq" not in model_stem:
        raise ValueError(
            f"Could not determine sequence length "
            f"from model filename:\n{model_file.name}"
        )

    sequence_part = (
        model_stem
        .split("_seq")[1]
        .split("_")[0]
    )

    sequence_length = int(sequence_part)

    scaler_file = (
        SCALER_PATH
        / f"{stock_name}_{model_name}_FINAL_"
        f"scaler_seq{sequence_length}.pkl"
    )

    if not scaler_file.exists():
        raise FileNotFoundError(
            f"Final scaler not found:\n"
            f"{scaler_file}"
        )

    return scaler_file, sequence_length


# ============================================================
# LOAD HISTORICAL DATA
# ============================================================

def load_final_training_data(stock_name):
    """
    Combine training and validation data.

    The final LSTM/GRU models were trained using
    training + validation data.
    """

    train_file = (
        PROCESSED_PATH
        / f"{stock_name}_train.csv"
    )

    validation_file = (
        PROCESSED_PATH
        / f"{stock_name}_validation.csv"
    )

    if not train_file.exists():
        raise FileNotFoundError(
            f"Training file not found:\n{train_file}"
        )

    if not validation_file.exists():
        raise FileNotFoundError(
            f"Validation file not found:\n"
            f"{validation_file}"
        )

    train_df = pd.read_csv(
        train_file
    )

    validation_df = pd.read_csv(
        validation_file
    )

    combined_df = pd.concat(
        [
            train_df,
            validation_df,
        ],
        ignore_index=True,
    )

    combined_df["Date"] = pd.to_datetime(
        combined_df["Date"]
    )

    combined_df = combined_df.sort_values(
        "Date"
    ).reset_index(drop=True)

    return combined_df


# ============================================================
# GENERATE FUTURE TRADING DATES
# ============================================================

def generate_future_dates(
    last_date,
    number_of_days,
):
    """
    Generate future weekdays.

    Weekends are excluded because stock markets
    generally do not trade on Saturday and Sunday.
    """

    future_dates = pd.bdate_range(
        start=last_date + pd.Timedelta(days=1),
        periods=number_of_days,
    )

    return future_dates


# ============================================================
# INVERSE TRANSFORM CLOSE PRICE
# ============================================================

def inverse_transform_close(
    scaler,
    scaled_close,
    reference_row,
):
    """
    Convert a scaled Close value back to
    the original stock-price scale.

    Other features are filled using the most
    recent known/synthetic values.
    """

    row = np.asarray(
        reference_row,
        dtype=float
    ).reshape(1, -1)

    close_index = FEATURES.index(
        TARGET_COLUMN
    )

    row[0, close_index] = scaled_close

    original_row = scaler.inverse_transform(
        row
    )

    return float(
        original_row[0, close_index]
    )


# ============================================================
# RECURSIVE DEEP LEARNING FORECAST
# ============================================================

def forecast_deep_learning(
    stock_name,
    model_name,
    number_of_days,
):
    """
    Generate recursive future predictions
    using LSTM or GRU.

    Because future OHLCV values are unknown,
    future feature rows are constructed from
    the predicted Close and the most recent
    observed Volume.

    This allows the multi-feature LSTM/GRU
    models to forecast recursively.
    """

    model_file = find_final_deep_learning_model(
        stock_name,
        model_name,
    )

    scaler_file, sequence_length = (
        find_final_scaler(
            stock_name,
            model_name,
        )
    )

    model = load_model(
        model_file
    )

    scaler = joblib.load(
        scaler_file
    )

    historical_df = load_final_training_data(
        stock_name
    )

    feature_data = historical_df[
        FEATURES
    ].astype(float)

    if len(feature_data) < sequence_length:
        raise ValueError(
            f"Not enough historical observations "
            f"for sequence length {sequence_length}."
        )

    # --------------------------------------------------------
    # Scale historical data
    # --------------------------------------------------------

    scaled_data = scaler.transform(
        feature_data
    )

    working_sequence = scaled_data[
        -sequence_length:
    ].copy()

    future_predictions = []

    last_actual_row = feature_data.iloc[-1]

    last_close = float(
        last_actual_row["Close"]
    )

    last_volume = float(
        last_actual_row["Volume"]
    )

    close_index = FEATURES.index(
        TARGET_COLUMN
    )

    # --------------------------------------------------------
    # Recursive forecasting
    # --------------------------------------------------------

    for _ in range(number_of_days):

        model_input = working_sequence.reshape(
            1,
            sequence_length,
            len(FEATURES),
        )

        scaled_prediction = model.predict(
            model_input,
            verbose=0,
        )[0][0]

        # ----------------------------------------------------
        # Convert predicted Close to original scale
        # ----------------------------------------------------

        reference_row = (
            working_sequence[-1].copy()
        )

        predicted_close = (
            inverse_transform_close(
                scaler,
                scaled_prediction,
                reference_row,
            )
        )

        future_predictions.append(
            predicted_close
        )

        # ----------------------------------------------------
        # Construct next synthetic feature row
        # ----------------------------------------------------

        synthetic_open = last_close

        synthetic_high = max(
            synthetic_open,
            predicted_close,
        )

        synthetic_low = min(
            synthetic_open,
            predicted_close,
        )

        synthetic_volume = last_volume

        next_row_original = np.array(
            [
                synthetic_open,
                synthetic_high,
                synthetic_low,
                predicted_close,
                synthetic_volume,
            ],
            dtype=float,
        ).reshape(1, -1)

        next_row_scaled = scaler.transform(
            next_row_original
        )[0]

        # Move the sequence forward
        working_sequence = np.vstack(
            [
                working_sequence[1:],
                next_row_scaled,
            ]
        )

        last_close = predicted_close

    return np.asarray(
        future_predictions,
        dtype=float
    )


# ============================================================
# LOAD FINAL ARIMA MODEL
# ============================================================

def find_final_arima_model(stock_name):
    """
    Find the finalized ARIMA model.
    """

    matching_files = list(
        FINAL_MODEL_PATH.glob(
            f"{stock_name}_ARIMA_FINAL_*.pkl"
        )
    )

    if not matching_files:
        raise FileNotFoundError(
            f"Final ARIMA model not found for "
            f"{stock_name}.\n"
            f"Expected location:\n"
            f"{FINAL_MODEL_PATH}"
        )

    return matching_files[0]


# ============================================================
# ARIMA FUTURE FORECAST
# ============================================================

def forecast_arima_future(
    stock_name,
    number_of_days,
):
    """
    Generate multi-step future forecasts
    using the finalized ARIMA model.
    """

    model_file = find_final_arima_model(
        stock_name
    )

    fitted_model = joblib.load(
        model_file
    )

    predictions = forecast_arima(
        fitted_model,
        number_of_days,
    )

    return np.asarray(
        predictions,
        dtype=float
    )


# ============================================================
# GENERATE ALL FUTURE PREDICTIONS
# ============================================================

def generate_future_predictions(
    stock_name=STOCK_NAME,
):
    """
    Generate future predictions for
    1, 7, 15, and 30 trading days.

    A separate CSV is created for each
    prediction period.
    """

    OUTPUT_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    historical_df = load_final_training_data(
        stock_name
    )

    last_date = historical_df[
        "Date"
    ].max()

    print()
    print(
        f"Last historical date: "
        f"{last_date.date()}"
    )

    # --------------------------------------------------------
    # Generate maximum 30-day forecasts once
    # --------------------------------------------------------

    print()
    print("Generating LSTM future forecast...")

    lstm_predictions = forecast_deep_learning(
        stock_name,
        "LSTM",
        30,
    )

    print(
        "LSTM 30-day forecast generated."
    )

    print()
    print("Generating GRU future forecast...")

    gru_predictions = forecast_deep_learning(
        stock_name,
        "GRU",
        30,
    )

    print(
        "GRU 30-day forecast generated."
    )

    print()
    print("Generating ARIMA future forecast...")

    arima_predictions = forecast_arima_future(
        stock_name,
        30,
    )

    print(
        "ARIMA 30-day forecast generated."
    )

    # --------------------------------------------------------
    # Create output for each requested period
    # --------------------------------------------------------

    for period_name, number_of_days in (
        PREDICTION_PERIODS.items()
    ):

        future_dates = generate_future_dates(
            last_date,
            number_of_days,
        )

        result_df = pd.DataFrame(
            {
                "Date": future_dates,
                "LSTM_Predicted_Close":
                    lstm_predictions[
                        :number_of_days
                    ],
                "GRU_Predicted_Close":
                    gru_predictions[
                        :number_of_days
                    ],
                "ARIMA_Predicted_Close":
                    arima_predictions[
                        :number_of_days
                    ],
            }
        )

        result_df.insert(
            0,
            "Prediction_Day",
            range(
                1,
                number_of_days + 1,
            ),
        )

        result_df["Date"] = (
            result_df["Date"]
            .dt.strftime("%Y-%m-%d")
        )

        safe_period_name = (
            period_name
            .lower()
            .replace(" ", "_")
        )

        output_file = (
            OUTPUT_PATH
            / f"{stock_name}_future_"
            f"{safe_period_name}.csv"
        )

        result_df.to_csv(
            output_file,
            index=False,
        )

        print()
        print(
            f"{period_name} forecast saved:"
        )
        print(
            f"  {output_file}"
        )

    return True


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("FUTURE STOCK PRICE FORECASTING")
    print("=" * 70)

    print()
    print(f"Stock: {STOCK_NAME}")

    print()
    print(
        "Prediction periods:"
    )

    for period_name in PREDICTION_PERIODS:
        print(
            f"  - {period_name}"
        )

    generate_future_predictions(
        stock_name=STOCK_NAME
    )

    print()
    print("=" * 70)
    print("FUTURE FORECASTING COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print()
    print("Forecast files are saved in:")
    print(OUTPUT_PATH)