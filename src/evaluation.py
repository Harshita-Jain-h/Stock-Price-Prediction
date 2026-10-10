"""
Model evaluation utilities.

Calculates RMSE, MAE, and MAPE for
LSTM, GRU, and ARIMA predictions.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PREDICTION_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "predictions"
    / "TCS_test_predictions.csv"
)

METRICS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
)


# ============================================================
# MAPE
# ============================================================

def calculate_mape(actual, predicted):
    """
    Calculate Mean Absolute Percentage Error.

    Zero actual values are ignored to avoid division by zero.
    """

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    non_zero_mask = actual != 0

    if not np.any(non_zero_mask):
        return np.nan

    percentage_errors = (
        np.abs(
            (actual[non_zero_mask] - predicted[non_zero_mask])
            / actual[non_zero_mask]
        )
        * 100
    )

    return np.mean(percentage_errors)


# ============================================================
# CALCULATE ALL METRICS
# ============================================================

def calculate_metrics(actual, predicted):
    """
    Calculate RMSE, MAE, and MAPE.
    """

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    mae = mean_absolute_error(
        actual,
        predicted
    )

    mape = calculate_mape(
        actual,
        predicted
    )

    return {
        "RMSE": rmse,
        "MAE": mae,
        "MAPE": mape,
    }


# ============================================================
# EVALUATE ALL MODELS
# ============================================================

def evaluate_models(prediction_file=PREDICTION_FILE):
    """
    Evaluate LSTM, GRU, and ARIMA predictions
    using the same test dataset.
    """

    if not prediction_file.exists():
        raise FileNotFoundError(
            f"Prediction file not found:\n{prediction_file}"
        )

    df = pd.read_csv(prediction_file)

    required_columns = [
        "Date",
        "Actual_Close",
        "LSTM_Predicted_Close",
        "GRU_Predicted_Close",
        "ARIMA_Predicted_Close",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            f"{missing_columns}"
        )

    actual = df["Actual_Close"]

    model_columns = {
        "LSTM": "LSTM_Predicted_Close",
        "GRU": "GRU_Predicted_Close",
        "ARIMA": "ARIMA_Predicted_Close",
    }

    results = []

    for model_name, prediction_column in model_columns.items():

        predicted = df[prediction_column]

        metrics = calculate_metrics(
            actual,
            predicted
        )

        results.append(
            {
                "Model": model_name,
                "RMSE": metrics["RMSE"],
                "MAE": metrics["MAE"],
                "MAPE": metrics["MAPE"],
            }
        )

    results_df = pd.DataFrame(results)

    return results_df


# ============================================================
# SAVE RESULTS
# ============================================================

def save_evaluation_results(results_df):
    """
    Save evaluation metrics to CSV.
    """

    METRICS_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        METRICS_PATH
        / "TCS_model_evaluation.csv"
    )

    results_df.to_csv(
        output_file,
        index=False
    )

    return output_file


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("MODEL EVALUATION")
    print("=" * 70)

    print()
    print("Prediction file:")
    print(PREDICTION_FILE)

    results = evaluate_models()

    output_file = save_evaluation_results(
        results
    )

    print()
    print("=" * 70)
    print("TEST-SET EVALUATION RESULTS")
    print("=" * 70)

    print()

    print(
        results.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print()
    print("=" * 70)
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print()
    print("Saved to:")
    print(output_file)