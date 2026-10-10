"""
Batch Prediction
================

Generates predictions for all 10 predefined stocks using:

1. LSTM
2. GRU
3. ARIMA

Outputs:
- Test-set predictions
- 1-day future predictions
- 7-day future predictions
- 15-day future predictions
- 30-day future predictions

Models were trained in Steps 29 and 30.
"""

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model


warnings.filterwarnings("ignore")


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
)

MODEL_PATH = (
    PROJECT_ROOT / "saved_models" / "batch"
)

SCALER_PATH = (
    PROJECT_ROOT / "saved_models" / "scalers"
)

PREDICTIONS_PATH = (
    PROJECT_ROOT / "outputs" / "predictions"
)

PREDICTIONS_PATH.mkdir(
    parents=True,
    exist_ok=True
)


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


# ============================================================
# MODEL SETTINGS
# ============================================================

SEQUENCE_LENGTH = 60

FEATURE_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
]

TARGET_COLUMN = "Close"

PREDICTION_PERIODS = [
    1,
    7,
    15,
    30,
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def stock_name_to_filename(stock_name):
    """
    Convert stock display name into project filename.
    """

    filename = stock_name.replace(
        " (Google)",
        "_Google"
    )

    filename = filename.replace(
        " ",
        "_"
    )

    return filename


def load_processed_data(
    stock_name,
    dataset_type
):
    """
    Load a processed dataset.

    dataset_type:
        train
        validation
        test
    """

    filename = stock_name_to_filename(
        stock_name
    )

    file_path = (
        PROCESSED_DATA_PATH
        / f"{filename}_{dataset_type}.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(
            df["Date"]
        )

    for column in FEATURE_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=FEATURE_COLUMNS
    ).reset_index(drop=True)

    return df


def find_file(
    directory,
    patterns
):
    """
    Return the first file matching the supplied patterns.
    """

    for pattern in patterns:

        files = list(
            directory.glob(pattern)
        )

        if files:
            return files[0]

    return None


# ============================================================
# DEEP LEARNING MODEL FINDER
# ============================================================

def find_deep_learning_model(
    stock_name,
    model_type
):
    """
    Find the batch-trained LSTM or GRU model.

    The Step 29 models use filenames such as:

        TCS_LSTM_seq60_units64_layers1_lr0.001_batch32.keras

        TCS_GRU_seq60_units64_layers1_lr0.001_batch32.keras
    """

    filename = stock_name_to_filename(
        stock_name
    )

    patterns = [
        f"{filename}_{model_type}_*.keras",
        f"{filename}_{model_type}_*.h5",
        f"{filename}_{model_type}_*.hdf5",
    ]

    model_file = find_file(
        MODEL_PATH,
        patterns
    )

    if model_file is None:

        final_path = (
            PROJECT_ROOT
            / "saved_models"
            / "final"
        )

        model_file = find_file(
            final_path,
            patterns
        )

    if model_file is None:

        raise FileNotFoundError(
            f"{model_type} model not found "
            f"for {stock_name}."
        )

    return model_file


# ============================================================
# BATCH SCALER FINDER
# ============================================================

def find_batch_scaler(
    stock_name
):
    """
    Find the scaler created during Step 29.

    Step 29 uses one scaler per stock because both
    LSTM and GRU use the same five input features.

    Example:

        TCS_batch_scaler_seq60.pkl
    """

    filename = stock_name_to_filename(
        stock_name
    )

    scaler_file = (
        SCALER_PATH
        / f"{filename}_batch_scaler_seq60.pkl"
    )

    if not scaler_file.exists():

        raise FileNotFoundError(
            f"Batch scaler not found for "
            f"{stock_name}: {scaler_file.name}"
        )

    return scaler_file


# ============================================================
# ARIMA MODEL FINDER
# ============================================================

def find_arima_model(
    stock_name
):
    """
    Find the ARIMA model generated in Step 30.
    """

    filename = stock_name_to_filename(
        stock_name
    )

    patterns = [
        f"{filename}_ARIMA_FINAL*.pkl",
        f"{filename}_ARIMA_FINAL*.joblib",
        f"{filename}_ARIMA*.pkl",
    ]

    model_file = find_file(
        MODEL_PATH,
        patterns
    )

    if model_file is None:

        final_path = (
            PROJECT_ROOT
            / "saved_models"
            / "final"
        )

        model_file = find_file(
            final_path,
            patterns
        )

    if model_file is None:

        raise FileNotFoundError(
            f"ARIMA model not found "
            f"for {stock_name}."
        )

    return model_file


# ============================================================
# LOAD ALL DATA
# ============================================================

def load_all_data(
    stock_name
):
    """
    Load train, validation and test datasets
    and combine them chronologically.
    """

    train_df = load_processed_data(
        stock_name,
        "train"
    )

    validation_df = load_processed_data(
        stock_name,
        "validation"
    )

    test_df = load_processed_data(
        stock_name,
        "test"
    )

    combined_df = pd.concat(
        [
            train_df,
            validation_df,
            test_df,
        ],
        ignore_index=True
    )

    if "Date" in combined_df.columns:

        combined_df = (
            combined_df
            .sort_values("Date")
            .reset_index(drop=True)
        )

    return (
        train_df,
        validation_df,
        test_df,
        combined_df
    )


# ============================================================
# DEEP LEARNING TEST PREDICTIONS
# ============================================================

def generate_deep_test_predictions(
    model,
    scaler,
    combined_df,
    test_df
):
    """
    Generate test-set predictions for LSTM/GRU.

    The scaler is fitted only on training data during
    Step 29 and is reused here.
    """

    scaled_all = scaler.transform(
        combined_df[FEATURE_COLUMNS]
    )

    test_start_date = test_df[
        "Date"
    ].iloc[0]

    test_start_index = combined_df[
        "Date"
    ].searchsorted(
        test_start_date
    )

    predictions = []
    actual_values = []
    dates = []

    target_index = FEATURE_COLUMNS.index(
        TARGET_COLUMN
    )

    for index in range(
        test_start_index,
        len(combined_df)
    ):

        if index < SEQUENCE_LENGTH:
            continue

        sequence = scaled_all[
            index - SEQUENCE_LENGTH:index
        ]

        sequence = np.asarray(
            sequence,
            dtype=np.float32
        )

        sequence = np.expand_dims(
            sequence,
            axis=0
        )

        scaled_prediction = model.predict(
            sequence,
            verbose=0
        )

        scaled_prediction = float(
            np.asarray(
                scaled_prediction
            ).reshape(-1)[0]
        )

        dummy = np.zeros(
            (
                1,
                len(FEATURE_COLUMNS)
            )
        )

        dummy[
            0,
            target_index
        ] = scaled_prediction

        prediction = scaler.inverse_transform(
            dummy
        )[0, target_index]

        actual = combined_df[
            TARGET_COLUMN
        ].iloc[index]

        date_value = combined_df[
            "Date"
        ].iloc[index]

        predictions.append(
            float(prediction)
        )

        actual_values.append(
            float(actual)
        )

        dates.append(
            date_value
        )

    return pd.DataFrame(
        {
            "Date": dates,
            "Actual": actual_values,
            "Predicted": predictions,
        }
    )


# ============================================================
# DEEP LEARNING FUTURE PREDICTIONS
# ============================================================

def generate_future_deep_predictions(
    model,
    scaler,
    historical_df,
    days
):
    """
    Generate recursive future predictions.

    Future Open, High, Low and Volume are unknown.
    Therefore:

    - Predicted Close becomes the next Close.
    - Previous Volume is carried forward.
    - Previous scaled Open/High/Low values are carried forward.

    This is a forecasting approximation for future dates.
    """

    scaled_data = scaler.transform(
        historical_df[FEATURE_COLUMNS]
    )

    sequence = scaled_data[
        -SEQUENCE_LENGTH:
    ].copy()

    predictions = []

    close_index = FEATURE_COLUMNS.index(
        TARGET_COLUMN
    )

    volume_index = FEATURE_COLUMNS.index(
        "Volume"
    )

    for _ in range(days):

        model_input = np.expand_dims(
            sequence,
            axis=0
        )

        scaled_prediction = model.predict(
            model_input,
            verbose=0
        )

        scaled_prediction = float(
            np.asarray(
                scaled_prediction
            ).reshape(-1)[0]
        )

        dummy = np.zeros(
            (
                1,
                len(FEATURE_COLUMNS)
            )
        )

        dummy[
            0,
            close_index
        ] = scaled_prediction

        predicted_close = scaler.inverse_transform(
            dummy
        )[0, close_index]

        predictions.append(
            float(predicted_close)
        )

        next_row = sequence[-1].copy()

        next_row[
            close_index
        ] = scaled_prediction

        next_row[
            volume_index
        ] = sequence[-1, volume_index]

        sequence = np.vstack(
            [
                sequence[1:],
                next_row
            ]
        )

    last_date = historical_df[
        "Date"
    ].iloc[-1]

    future_dates = pd.bdate_range(
        start=last_date
        + pd.Timedelta(days=1),
        periods=days
    )

    return pd.DataFrame(
        {
            "Date": future_dates,
            "Predicted": predictions,
        }
    )


# ============================================================
# ARIMA TEST PREDICTIONS
# ============================================================

def generate_arima_test_predictions(
    arima_model,
    test_df
):
    """
    Generate ARIMA predictions for the reserved test set.
    """

    steps = len(test_df)

    predictions = arima_model.forecast(
        steps=steps
    )

    predictions = np.asarray(
        predictions,
        dtype=float
    )

    return pd.DataFrame(
        {
            "Date": test_df[
                "Date"
            ].values,
            "Actual": test_df[
                TARGET_COLUMN
            ].values,
            "Predicted": predictions,
        }
    )


# ============================================================
# ARIMA FUTURE PREDICTIONS
# ============================================================

def generate_arima_future_predictions(
    arima_model,
    days
):
    """
    Generate future ARIMA forecasts.
    """

    predictions = arima_model.forecast(
        steps=days
    )

    return np.asarray(
        predictions,
        dtype=float
    )


def create_future_dates(
    last_date,
    days
):
    """
    Create future business-day dates.
    """

    return pd.bdate_range(
        start=last_date
        + pd.Timedelta(days=1),
        periods=days
    )


# ============================================================
# SAVE FUNCTIONS
# ============================================================

def save_test_predictions(
    stock_name,
    model_type,
    prediction_df
):
    """
    Save test predictions.
    """

    filename = stock_name_to_filename(
        stock_name
    )

    output_file = (
        PREDICTIONS_PATH
        / f"{filename}_"
        f"{model_type}_test_predictions.csv"
    )

    prediction_df.to_csv(
        output_file,
        index=False
    )

    return output_file


def save_future_predictions(
    stock_name,
    model_type,
    days,
    prediction_df
):
    """
    Save future predictions.
    """

    filename = stock_name_to_filename(
        stock_name
    )

    output_file = (
        PREDICTIONS_PATH
        / f"{filename}_"
        f"{model_type}_future_"
        f"{days}_days.csv"
    )

    prediction_df.to_csv(
        output_file,
        index=False
    )

    return output_file


# ============================================================
# PROCESS ONE STOCK
# ============================================================

def process_stock(
    market,
    stock_name
):
    """
    Generate all predictions for one stock.
    """

    print("\n" + "=" * 70)

    print(
        f"PREDICTIONS: "
        f"{market.upper()} - {stock_name}"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    (
        train_df,
        validation_df,
        test_df,
        combined_df
    ) = load_all_data(
        stock_name
    )

    print(
        f"Train observations      : "
        f"{len(train_df)}"
    )

    print(
        f"Validation observations : "
        f"{len(validation_df)}"
    )

    print(
        f"Test observations       : "
        f"{len(test_df)}"
    )

    # --------------------------------------------------------
    # Find shared batch scaler
    # --------------------------------------------------------

    scaler_file = find_batch_scaler(
        stock_name
    )

    scaler = joblib.load(
        scaler_file
    )

    print(
        f"\nBatch scaler: "
        f"{scaler_file.name}"
    )

    # --------------------------------------------------------
    # LSTM + GRU
    # --------------------------------------------------------

    for model_type in [
        "LSTM",
        "GRU"
    ]:

        print(
            f"\nLoading {model_type} model..."
        )

        model_file = (
            find_deep_learning_model(
                stock_name,
                model_type
            )
        )

        print(
            f"  Model: {model_file.name}"
        )

        model = load_model(
            model_file
        )

        # ----------------------------------------------------
        # Test predictions
        # ----------------------------------------------------

        print(
            f"  Generating {model_type} "
            "test predictions..."
        )

        test_predictions = (
            generate_deep_test_predictions(
                model=model,
                scaler=scaler,
                combined_df=combined_df,
                test_df=test_df
            )
        )

        test_file = save_test_predictions(
            stock_name,
            model_type,
            test_predictions
        )

        print(
            f"  Saved: {test_file.name}"
        )

        # ----------------------------------------------------
        # Future predictions
        # ----------------------------------------------------

        for days in PREDICTION_PERIODS:

            print(
                f"  Generating {model_type} "
                f"{days}-day prediction..."
            )

            future_predictions = (
                generate_future_deep_predictions(
                    model=model,
                    scaler=scaler,
                    historical_df=combined_df,
                    days=days
                )
            )

            future_file = save_future_predictions(
                stock_name,
                model_type,
                days,
                future_predictions
            )

            print(
                f"  Saved: {future_file.name}"
            )

    # --------------------------------------------------------
    # ARIMA
    # --------------------------------------------------------

    print(
        "\nLoading ARIMA model..."
    )

    arima_file = find_arima_model(
        stock_name
    )

    print(
        f"  Model: {arima_file.name}"
    )

    arima_model = joblib.load(
        arima_file
    )

    # --------------------------------------------------------
    # ARIMA test predictions
    # --------------------------------------------------------

    print(
        "  Generating ARIMA test predictions..."
    )

    arima_test_predictions = (
        generate_arima_test_predictions(
            arima_model=arima_model,
            test_df=test_df
        )
    )

    arima_test_file = save_test_predictions(
        stock_name,
        "ARIMA",
        arima_test_predictions
    )

    print(
        f"  Saved: {arima_test_file.name}"
    )

    # --------------------------------------------------------
    # ARIMA future predictions
    # --------------------------------------------------------

    last_date = combined_df[
        "Date"
    ].iloc[-1]

    for days in PREDICTION_PERIODS:

        print(
            f"  Generating ARIMA "
            f"{days}-day prediction..."
        )

        predictions = (
            generate_arima_future_predictions(
                arima_model,
                days
            )
        )

        future_dates = create_future_dates(
            last_date,
            days
        )

        future_df = pd.DataFrame(
            {
                "Date": future_dates,
                "Predicted": predictions,
            }
        )

        future_file = save_future_predictions(
            stock_name,
            "ARIMA",
            days,
            future_df
        )

        print(
            f"  Saved: {future_file.name}"
        )

    print(
        f"\n[PASS] "
        f"{market}: {stock_name}"
    )


# ============================================================
# MAIN
# ============================================================

def main():
    """
    Generate predictions for all 10 stocks.
    """

    print("\n")
    print("=" * 70)
    print("BATCH PREDICTION GENERATION")
    print("=" * 70)

    print(
        "\nStocks: 10"
    )

    print(
        "Models: LSTM, GRU, ARIMA"
    )

    print(
        "Future periods: 1, 7, 15, 30 trading days"
    )

    successful = []
    failed = []

    # --------------------------------------------------------
    # Process all stocks
    # --------------------------------------------------------

    for market, stocks in STOCKS.items():

        for stock_name in stocks:

            try:

                process_stock(
                    market=market,
                    stock_name=stock_name
                )

                successful.append(
                    {
                        "market": market,
                        "stock": stock_name,
                        "status": "success",
                    }
                )

            except Exception as error:

                print("\n" + "-" * 70)

                print(
                    f"[FAIL] "
                    f"{market}: {stock_name}"
                )

                print(
                    f"Error: {error}"
                )

                print("-" * 70)

                failed.append(
                    {
                        "market": market,
                        "stock": stock_name,
                        "status": "failed",
                        "error": str(error),
                    }
                )

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    summary = (
        successful + failed
    )

    summary_df = pd.DataFrame(
        summary
    )

    summary_file = (
        PREDICTIONS_PATH
        / "batch_prediction_summary.csv"
    )

    summary_df.to_csv(
        summary_file,
        index=False
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("BATCH PREDICTION SUMMARY")
    print("=" * 70)

    print(
        f"Successful stocks : "
        f"{len(successful)}"
    )

    print(
        f"Failed stocks     : "
        f"{len(failed)}"
    )

    print(
        f"Total stocks      : "
        f"{len(successful) + len(failed)}"
    )

    if successful:

        print("\nSuccessful:")

        for result in successful:

            print(
                f"  [PASS] "
                f"{result['market']}: "
                f"{result['stock']}"
            )

    if failed:

        print("\nFailed:")

        for result in failed:

            print(
                f"  [FAIL] "
                f"{result['market']}: "
                f"{result['stock']}"
            )

            print(
                f"         "
                f"{result['error']}"
            )

    print(
        f"\nSummary saved: "
        f"{summary_file}"
    )

    print("\n" + "=" * 70)

    if len(successful) == 10:

        print(
            "ALL 10 STOCKS COMPLETED "
            "PREDICTION GENERATION SUCCESSFULLY."
        )

    elif successful:

        print(
            f"{len(successful)} OUT OF 10 STOCKS "
            "COMPLETED PREDICTION GENERATION."
        )

    else:

        print(
            "PREDICTION GENERATION FAILED."
        )

    print("=" * 70)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()