"""
Final ARIMA Model Training

Uses the best ARIMA configuration selected during
hyperparameter tuning.

The final model is trained using:
    Training Data + Validation Data

The Test Data is NOT used for training.
"""

from pathlib import Path

import joblib
import pandas as pd

from src.data_loader import PROJECT_ROOT
from models.arima_model import build_arima_model


# ============================================================
# PATHS
# ============================================================

PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed"

TUNING_RESULTS_PATH = (
    PROJECT_ROOT / "outputs" / "metrics"
)

FINAL_MODEL_PATH = (
    PROJECT_ROOT / "saved_models" / "final"
)

FINAL_MODEL_PATH.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# LOAD BEST ARIMA CONFIGURATION
# ============================================================

def load_best_arima_configuration(stock_name):
    """
    Load the best ARIMA configuration from the
    hyperparameter tuning results.

    Selection is based on the lowest validation RMSE.
    """

    tuning_file = (
        TUNING_RESULTS_PATH
        / f"{stock_name}_ARIMA_hyperparameter_tuning.csv"
    )

    if not tuning_file.exists():
        raise FileNotFoundError(
            f"ARIMA tuning result file not found: "
            f"{tuning_file}"
        )

    results_df = pd.read_csv(tuning_file)

    successful_results = results_df[
        results_df["status"] == "SUCCESS"
    ].copy()

    if successful_results.empty:
        raise RuntimeError(
            "No successful ARIMA configurations "
            "were found."
        )

    successful_results = successful_results.sort_values(
        by="rmse",
        ascending=True,
    )

    best = successful_results.iloc[0]

    configuration = {
        "p": int(best["p"]),
        "d": int(best["d"]),
        "q": int(best["q"]),
        "validation_rmse": float(best["rmse"]),
        "validation_mae": float(best["mae"]),
    }

    return configuration


# ============================================================
# LOAD TRAINING + VALIDATION DATA
# ============================================================

def load_training_validation_data(stock_name):
    """
    Load training and validation data and combine them
    chronologically.

    Test data is intentionally not loaded.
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
            f"Validation file not found: "
            f"{validation_file}"
        )

    train_df = pd.read_csv(train_file)
    validation_df = pd.read_csv(validation_file)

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
# TRAIN FINAL ARIMA MODEL
# ============================================================

def train_final_arima(stock_name):
    """
    Train and save the final ARIMA model.

    Training data:
        Training + Validation

    Test data:
        Completely excluded.
    """

    print("=" * 70)
    print("FINAL ARIMA MODEL TRAINING")
    print("=" * 70)

    print()
    print(f"Stock: {stock_name}")
    print()

    # --------------------------------------------------------
    # Load best configuration
    # --------------------------------------------------------

    configuration = load_best_arima_configuration(
        stock_name
    )

    print("Selected ARIMA configuration:")
    print(
        f"ARIMA("
        f"{configuration['p']},"
        f"{configuration['d']},"
        f"{configuration['q']}"
        f")"
    )

    print(
        f"Validation RMSE: "
        f"{configuration['validation_rmse']:.6f}"
    )

    print(
        f"Validation MAE: "
        f"{configuration['validation_mae']:.6f}"
    )

    print()

    # --------------------------------------------------------
    # Load training + validation
    # --------------------------------------------------------

    combined_df = load_training_validation_data(
        stock_name
    )

    print(
        f"Training + Validation observations: "
        f"{len(combined_df)}"
    )

    print(
        f"Combined date range: "
        f"{combined_df['Date'].min().date()} "
        f"to "
        f"{combined_df['Date'].max().date()}"
    )

    print()

    # --------------------------------------------------------
    # Prepare Close price
    # --------------------------------------------------------

    close_prices = combined_df["Close"].astype(float)

    # --------------------------------------------------------
    # Build and fit final ARIMA model
    # --------------------------------------------------------

    print("Training final ARIMA model...")

    final_model = build_arima_model(
        train_data=close_prices,
        p=configuration["p"],
        d=configuration["d"],
        q=configuration["q"],
    )

    print("Final ARIMA model trained successfully.")

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    model_file = (
        FINAL_MODEL_PATH
        / f"{stock_name}_ARIMA_FINAL_"
        f"p{configuration['p']}_"
        f"d{configuration['d']}_"
        f"q{configuration['q']}.pkl"
    )

    joblib.dump(
        final_model,
        model_file,
    )

    print()
    print(
        f"Final ARIMA model saved to:\n"
        f"{model_file}"
    )

    print()
    print("=" * 70)
    print("FINAL ARIMA TRAINING COMPLETED")
    print("=" * 70)

    return final_model


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    STOCK_NAME = "TCS"

    train_final_arima(
        stock_name=STOCK_NAME
    )

    print()
    print(
        "Final ARIMA model training completed successfully."
    )