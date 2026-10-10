"""
ARIMA Hyperparameter Tuning

Tunes ARIMA (p, d, q) configurations using:
- Training data
- Validation data

The test set is NOT used during tuning.
"""

from pathlib import Path

import pandas as pd
import numpy as np

from src.config import (
    ARIMA_P_VALUES,
    ARIMA_D_VALUES,
    ARIMA_Q_VALUES,
)
from src.data_loader import PROJECT_ROOT
from models.arima_model import (
    build_arima_model,
    forecast_arima,
)


# ============================================================
# PATHS
# ============================================================

PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "metrics"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD TRAINING AND VALIDATION DATA
# ============================================================

def load_stock_splits(stock_name):
    """
    Load only training and validation data.

    The test set is intentionally not loaded because
    it must remain completely unseen during tuning.
    """

    train_file = PROCESSED_DATA_PATH / f"{stock_name}_train.csv"
    validation_file = (
        PROCESSED_DATA_PATH / f"{stock_name}_validation.csv"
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
    validation_df = pd.read_csv(validation_file)

    train_df["Date"] = pd.to_datetime(train_df["Date"])
    validation_df["Date"] = pd.to_datetime(
        validation_df["Date"]
    )

    train_df = train_df.sort_values("Date").reset_index(
        drop=True
    )
    validation_df = validation_df.sort_values(
        "Date"
    ).reset_index(drop=True)

    return train_df, validation_df


# ============================================================
# METRICS
# ============================================================

def calculate_rmse(actual, predicted):
    """
    Calculate Root Mean Squared Error.
    """

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    return float(
        np.sqrt(np.mean((actual - predicted) ** 2))
    )


def calculate_mae(actual, predicted):
    """
    Calculate Mean Absolute Error.
    """

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    return float(
        np.mean(np.abs(actual - predicted))
    )


# ============================================================
# SINGLE ARIMA CONFIGURATION
# ============================================================

def evaluate_configuration(
    train_df,
    validation_df,
    p,
    d,
    q,
):
    """
    Train one ARIMA configuration and evaluate it
    on the validation set.
    """

    train_close = train_df["Close"].astype(float)

    validation_actual = (
        validation_df["Close"]
        .astype(float)
        .to_numpy()
    )

    fitted_model = build_arima_model(
        train_data=train_close,
        p=p,
        d=d,
        q=q,
    )

    validation_predictions = forecast_arima(
        fitted_model=fitted_model,
        steps=len(validation_actual),
    )

    validation_predictions = np.asarray(
        validation_predictions,
        dtype=float,
    )

    rmse = calculate_rmse(
        validation_actual,
        validation_predictions,
    )

    mae = calculate_mae(
        validation_actual,
        validation_predictions,
    )

    return {
        "p": p,
        "d": d,
        "q": q,
        "rmse": rmse,
        "mae": mae,
        "status": "SUCCESS",
    }


# ============================================================
# ARIMA TUNING
# ============================================================

def tune_arima(
    stock_name,
    p_values=None,
    d_values=None,
    q_values=None,
):
    """
    Evaluate all requested ARIMA configurations.

    Default search space:
        p = 0, 1, 2
        d = 0, 1
        q = 0, 1, 2

    Total:
        3 × 2 × 3 = 18 configurations
    """

    print("=" * 70)
    print("ARIMA HYPERPARAMETER TUNING")
    print("=" * 70)

    print()
    print(f"Stock: {stock_name}")
    print()

    train_df, validation_df = load_stock_splits(
        stock_name
    )

    print(
        f"Training observations: {len(train_df)}"
    )
    print(
        f"Validation observations: {len(validation_df)}"
    )

    if p_values is None:
        p_values = ARIMA_P_VALUES

    if d_values is None:
        d_values = ARIMA_D_VALUES

    if q_values is None:
        q_values = ARIMA_Q_VALUES

    configurations = [
        (p, d, q)
        for p in p_values
        for d in d_values
        for q in q_values
    ]

    print(
        f"Configurations to test: "
        f"{len(configurations)}"
    )
    print()

    results = []

    for index, (p, d, q) in enumerate(
        configurations,
        start=1,
    ):
        print(
            f"[{index}/{len(configurations)}] "
            f"Testing ARIMA({p},{d},{q})..."
        )

        try:
            result = evaluate_configuration(
                train_df=train_df,
                validation_df=validation_df,
                p=p,
                d=d,
                q=q,
            )

            results.append(result)

            print(
                f"    RMSE: {result['rmse']:.6f}"
            )
            print(
                f"    MAE : {result['mae']:.6f}"
            )

        except Exception as error:
            print(
                f"    FAILED: {error}"
            )

            results.append(
                {
                    "p": p,
                    "d": d,
                    "q": q,
                    "rmse": np.nan,
                    "mae": np.nan,
                    "status": "FAILED",
                    "error": str(error),
                }
            )

    results_df = pd.DataFrame(results)

    output_file = (
        OUTPUT_PATH
        / f"{stock_name}_ARIMA_hyperparameter_tuning.csv"
    )

    results_df.to_csv(
        output_file,
        index=False,
    )

    successful_results = results_df[
        results_df["status"] == "SUCCESS"
    ].copy()

    if successful_results.empty:
        raise RuntimeError(
            "All ARIMA configurations failed."
        )

    successful_results = successful_results.sort_values(
        by="rmse",
        ascending=True,
    )

    best_result = successful_results.iloc[0]

    print()
    print("=" * 70)
    print("ARIMA TUNING COMPLETED")
    print("=" * 70)

    print()
    print("Best ARIMA configuration:")
    print(
        f"ARIMA("
        f"{int(best_result['p'])},"
        f"{int(best_result['d'])},"
        f"{int(best_result['q'])}"
        f")"
    )

    print(
        f"Best validation RMSE: "
        f"{best_result['rmse']:.6f}"
    )

    print(
        f"Validation MAE: "
        f"{best_result['mae']:.6f}"
    )

    print()
    print(
        f"Results saved to:\n{output_file}"
    )

    return results_df


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    STOCK_NAME = "TCS"

    tune_arima(
        stock_name=STOCK_NAME,
    )

    print()
    print(
        "ARIMA hyperparameter tuning completed successfully."
    )