"""
Generate Test-Set Predictions

Generates predictions from:
    1. Final LSTM
    2. Final GRU
    3. Final ARIMA

All models are evaluated on the same untouched
test dataset.

No test data is used for training or tuning.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import (
    DEEP_LEARNING_FEATURES,
    TARGET_COLUMN,
)

from src.data_loader import PROJECT_ROOT

from src.sequence_builder import (
    create_split_sequences,
)

from models.lstm_model import build_lstm_model
from models.gru_model import build_gru_model


# ============================================================
# PATHS
# ============================================================

PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
)

FINAL_MODEL_PATH = (
    PROJECT_ROOT / "saved_models" / "final"
)

SCALER_PATH = (
    PROJECT_ROOT / "saved_models" / "scalers"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "outputs" / "predictions"
)

OUTPUT_PATH.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# LOAD DATA
# ============================================================

def load_test_data(stock_name):
    """
    Load the untouched test dataset.
    """

    test_file = (
        PROCESSED_DATA_PATH
        / f"{stock_name}_test.csv"
    )

    if not test_file.exists():
        raise FileNotFoundError(
            f"Test file not found: {test_file}"
        )

    test_df = pd.read_csv(test_file)

    test_df["Date"] = pd.to_datetime(
        test_df["Date"]
    )

    test_df = test_df.sort_values(
        "Date"
    ).reset_index(drop=True)

    return test_df


def load_training_validation_data(stock_name):
    """
    Load training and validation data.

    These rows are needed only as historical context
    for the first test prediction.
    """

    train_file = (
        PROCESSED_DATA_PATH
        / f"{stock_name}_train.csv"
    )

    validation_file = (
        PROCESSED_DATA_PATH
        / f"{stock_name}_validation.csv"
    )

    if not train_file.exists():
        raise FileNotFoundError(
            f"Training file not found: {train_file}"
        )

    if not validation_file.exists():
        raise FileNotFoundError(
            f"Validation file not found: {validation_file}"
        )

    train_df = pd.read_csv(train_file)
    validation_df = pd.read_csv(
        validation_file
    )

    train_df["Date"] = pd.to_datetime(
        train_df["Date"]
    )

    validation_df["Date"] = pd.to_datetime(
        validation_df["Date"]
    )

    combined_df = pd.concat(
        [train_df, validation_df],
        ignore_index=True,
    )

    combined_df = combined_df.sort_values(
        "Date"
    ).reset_index(drop=True)

    return combined_df


# ============================================================
# LOAD DEEP LEARNING MODEL
# ============================================================

def find_final_deep_learning_model(
    stock_name,
    model_name,
):
    """
    Find the final LSTM or GRU model.
    """

    pattern = (
        f"{stock_name}_{model_name}_FINAL_*.keras"
    )

    files = list(
        FINAL_MODEL_PATH.glob(pattern)
    )

    if not files:
        raise FileNotFoundError(
            f"Final {model_name} model not found. "
            f"Expected pattern: {pattern}"
        )

    if len(files) > 1:
        print(
            f"Warning: multiple {model_name} models found."
        )
        print(
            f"Using: {files[0].name}"
        )

    return files[0]


def find_final_scaler(
    stock_name,
    model_name,
):
    """
    Find the scaler corresponding to the final
    LSTM or GRU model.
    """

    model_file = find_final_deep_learning_model(
        stock_name,
        model_name,
    )

    model_name_without_extension = (
        model_file.stem
    )

    marker = "_seq"

    if marker not in model_name_without_extension:
        raise ValueError(
            f"Could not determine sequence length "
            f"from model filename: "
            f"{model_file.name}"
        )

    sequence_part = (
        model_name_without_extension
        .split(marker)[1]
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
            f"Final scaler not found: {scaler_file}"
        )

    return scaler_file, sequence_length

# ============================================================
# INVERSE TRANSFORM CLOSE PRICE
# ============================================================

def inverse_transform_close(
    scaled_close,
    scaler,
):
    """
    Convert scaled Close values back to original
    stock-price units.

    The scaler was fitted on:
        Open, High, Low, Close, Volume
    """

    scaled_close = np.asarray(
        scaled_close,
        dtype=float,
    )

    close_index = DEEP_LEARNING_FEATURES.index(
        TARGET_COLUMN
    )

    dummy = np.zeros(
        (
            len(scaled_close),
            len(DEEP_LEARNING_FEATURES),
        )
    )

    dummy[:, close_index] = scaled_close

    original = scaler.inverse_transform(
        dummy
    )

    return original[:, close_index]


# ============================================================
# PREPARE DEEP LEARNING TEST DATA
# ============================================================

def prepare_deep_learning_test_data(
    stock_name,
    sequence_length,
):
    """
    Prepare test sequences using historical context
    from training + validation.

    The test observations themselves are never used
    as input context for predicting earlier test rows.
    """

    combined_train_validation = (
        load_training_validation_data(
            stock_name
        )
    )

    test_df = load_test_data(stock_name)

    scaler_file = (
        SCALER_PATH
        / f"{stock_name}_final_scaler_"
        f"{'LSTM' if False else ''}"
    )

    # This function does not load the scaler here.
    # The caller provides the scaler.
    return (
        combined_train_validation,
        test_df,
    )


# ============================================================
# DEEP LEARNING PREDICTIONS
# ============================================================

def generate_deep_learning_predictions(
    stock_name,
    model_name,
):
    """
    Generate test predictions for LSTM or GRU.
    """

    print()
    print(
        f"Generating {model_name} test predictions..."
    )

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

    print(
        f"Model: {model_file.name}"
    )

    print(
        f"Scaler: {scaler_file.name}"
    )

    print(
        f"Sequence length: {sequence_length}"
    )

    model = tf.keras.models.load_model(
        model_file
    )

    scaler = joblib.load(
        scaler_file
    )

    combined_train_validation = (
        load_training_validation_data(
            stock_name
        )
    )

    test_df = load_test_data(
        stock_name
    )

    train_validation_scaled = scaler.transform(
        combined_train_validation[
            DEEP_LEARNING_FEATURES
        ]
    )

    test_scaled = scaler.transform(
        test_df[
            DEEP_LEARNING_FEATURES
        ]
    )

    context = train_validation_scaled[
        -sequence_length:
    ]

    X_test, _ = create_split_sequences(
        target_scaled=test_scaled,
        context_scaled=context,
        sequence_length=sequence_length,
        target_index=DEEP_LEARNING_FEATURES.index(
            TARGET_COLUMN
        ),
    )

    scaled_predictions = model.predict(
        X_test,
        verbose=0,
    )

    scaled_predictions = (
        scaled_predictions.reshape(-1)
    )

    predictions = inverse_transform_close(
        scaled_predictions,
        scaler,
    )

    if len(predictions) != len(test_df):
        raise ValueError(
            f"Prediction count ({len(predictions)}) "
            f"does not match test rows "
            f"({len(test_df)})."
        )

    print(
        f"{model_name} predictions generated: "
        f"{len(predictions)}"
    )

    return predictions


# ============================================================
# ARIMA MODEL
# ============================================================

def find_final_arima_model(stock_name):
    """
    Find the saved final ARIMA model.
    """

    pattern = (
        f"{stock_name}_ARIMA_FINAL_*.pkl"
    )

    files = list(
        FINAL_MODEL_PATH.glob(pattern)
    )

    if not files:
        raise FileNotFoundError(
            f"Final ARIMA model not found. "
            f"Expected pattern: {pattern}"
        )

    return files[0]


def generate_arima_predictions(stock_name):
    """
    Generate ARIMA predictions for the complete
    test period.
    """

    print()
    print(
        "Generating ARIMA test predictions..."
    )

    model_file = find_final_arima_model(
        stock_name
    )

    print(
        f"Model: {model_file.name}"
    )

    model = joblib.load(
        model_file
    )

    test_df = load_test_data(
        stock_name
    )

    predictions = model.forecast(
        steps=len(test_df)
    )

    predictions = np.asarray(
        predictions,
        dtype=float,
    )

    if len(predictions) != len(test_df):
        raise ValueError(
            f"ARIMA prediction count "
            f"({len(predictions)}) does not match "
            f"test rows ({len(test_df)})."
        )

    print(
        f"ARIMA predictions generated: "
        f"{len(predictions)}"
    )

    return predictions


# ============================================================
# GENERATE ALL PREDICTIONS
# ============================================================

def generate_all_test_predictions(
    stock_name,
):
    """
    Generate predictions from:
        LSTM
        GRU
        ARIMA

    Save all predictions into one CSV file.
    """

    print("=" * 70)
    print("TEST-SET PREDICTION GENERATION")
    print("=" * 70)

    print()
    print(f"Stock: {stock_name}")

    test_df = load_test_data(
        stock_name
    )

    print(
        f"Test observations: {len(test_df)}"
    )

    print(
        f"Test period: "
        f"{test_df['Date'].min().date()} "
        f"to "
        f"{test_df['Date'].max().date()}"
    )

    # --------------------------------------------------------
    # Generate predictions
    # --------------------------------------------------------

    lstm_predictions = (
        generate_deep_learning_predictions(
            stock_name=stock_name,
            model_name="LSTM",
        )
    )

    gru_predictions = (
        generate_deep_learning_predictions(
            stock_name=stock_name,
            model_name="GRU",
        )
    )

    arima_predictions = (
        generate_arima_predictions(
            stock_name=stock_name,
        )
    )

    # --------------------------------------------------------
    # Build result dataframe
    # --------------------------------------------------------

    predictions_df = pd.DataFrame(
        {
            "Date": test_df["Date"],
            "Actual_Close": test_df["Close"],
            "LSTM_Predicted_Close": (
                lstm_predictions
            ),
            "GRU_Predicted_Close": (
                gru_predictions
            ),
            "ARIMA_Predicted_Close": (
                arima_predictions
            ),
        }
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    output_file = (
        OUTPUT_PATH
        / f"{stock_name}_test_predictions.csv"
    )

    predictions_df.to_csv(
        output_file,
        index=False,
    )

    print()
    print("=" * 70)
    print("TEST PREDICTIONS GENERATED SUCCESSFULLY")
    print("=" * 70)

    print()
    print(
        f"Saved to:\n{output_file}"
    )

    print()
    print("Prediction columns:")

    for column in predictions_df.columns:
        print(
            f"  - {column}"
        )

    return predictions_df


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    STOCK_NAME = "TCS"

    predictions = (
        generate_all_test_predictions(
            stock_name=STOCK_NAME,
        )
    )

    print()
    print("First 5 prediction rows:")
    print(
        predictions.head().to_string(
            index=False
        )
    )

    print()
    print(
        "Step 19 completed successfully."
    )