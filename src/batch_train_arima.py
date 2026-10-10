"""
Batch ARIMA Training
====================

Trains ARIMA models for all 10 predefined stocks.

Process:
1. Load processed train and validation datasets.
2. Tune ARIMA hyperparameters using validation data.
3. Select the configuration with the lowest validation RMSE.
4. Refit the selected ARIMA model using train + validation data.
5. Save the final ARIMA model.
6. Save tuning results for documentation and evaluation.

The test dataset is NOT used during training or tuning.
It will be used later for final model evaluation.
"""

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error, mean_absolute_error


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "saved_models" / "batch"
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics"


# Create required directories
MODEL_PATH.mkdir(parents=True, exist_ok=True)
METRICS_PATH.mkdir(parents=True, exist_ok=True)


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
# ARIMA HYPERPARAMETER GRID
# ============================================================

P_VALUES = [0, 1, 2]
D_VALUES = [0, 1]
Q_VALUES = [0, 1, 2]


# ============================================================
# GENERAL SETTINGS
# ============================================================

TARGET_COLUMN = "Close"

# Minimum number of observations required
MINIMUM_OBSERVATIONS = 100

# Suppress harmless convergence warnings from some ARIMA
# configurations.
warnings.filterwarnings("ignore")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def stock_name_to_filename(stock_name):
    """
    Convert the stock display name into the processed CSV filename.

    Examples:
        TCS -> TCS
        Reliance Industries -> Reliance_Industries
        Alphabet (Google) -> Alphabet_Google
    """

    filename = stock_name.replace(" (Google)", "_Google")
    filename = filename.replace(" ", "_")

    return filename


def load_dataset(stock_name, dataset_type):
    """
    Load a processed dataset.

    Parameters
    ----------
    stock_name : str
        Stock display name.

    dataset_type : str
        Either 'train' or 'validation'.

    Returns
    -------
    pandas.DataFrame
        Loaded dataset.
    """

    filename = stock_name_to_filename(stock_name)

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
        df["Date"] = pd.to_datetime(df["Date"])

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"'{TARGET_COLUMN}' column not found in {file_path}"
        )

    df[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="coerce"
    )

    df = df.dropna(
        subset=[TARGET_COLUMN]
    ).reset_index(drop=True)

    return df


def calculate_rmse(actual, predicted):
    """
    Calculate RMSE.
    """

    return float(
        np.sqrt(
            mean_squared_error(
                actual,
                predicted
            )
        )
    )


def calculate_mae(actual, predicted):
    """
    Calculate MAE.
    """

    return float(
        mean_absolute_error(
            actual,
            predicted
        )
    )


def fit_arima_and_validate(
    train_values,
    validation_values,
    p,
    d,
    q
):
    """
    Train ARIMA on training data and evaluate it
    on validation data.

    Returns
    -------
    tuple
        (RMSE, MAE)
    """

    model = ARIMA(
        train_values,
        order=(p, d, q)
    )

    fitted_model = model.fit()

    validation_predictions = fitted_model.forecast(
        steps=len(validation_values)
    )

    validation_predictions = np.asarray(
        validation_predictions,
        dtype=float
    )

    rmse = calculate_rmse(
        validation_values,
        validation_predictions
    )

    mae = calculate_mae(
        validation_values,
        validation_predictions
    )

    return rmse, mae


def tune_arima(
    train_values,
    validation_values
):
    """
    Test all ARIMA configurations and select
    the configuration with the lowest validation RMSE.

    Returns
    -------
    best_order : tuple
        Best (p, d, q).

    tuning_results : list
        Results for every tested configuration.
    """

    tuning_results = []

    total_configurations = (
        len(P_VALUES)
        * len(D_VALUES)
        * len(Q_VALUES)
    )

    current_configuration = 0

    print(
        f"  Testing {total_configurations} "
        f"ARIMA configurations..."
    )

    for p in P_VALUES:
        for d in D_VALUES:
            for q in Q_VALUES:

                current_configuration += 1

                print(
                    f"    [{current_configuration}/"
                    f"{total_configurations}] "
                    f"ARIMA({p},{d},{q})",
                    end="",
                    flush=True
                )

                try:

                    rmse, mae = fit_arima_and_validate(
                        train_values=train_values,
                        validation_values=validation_values,
                        p=p,
                        d=d,
                        q=q
                    )

                    tuning_results.append(
                        {
                            "p": p,
                            "d": d,
                            "q": q,
                            "order": f"({p},{d},{q})",
                            "validation_rmse": rmse,
                            "validation_mae": mae,
                            "status": "success",
                        }
                    )

                    print(
                        f" -> RMSE: {rmse:.4f}"
                    )

                except Exception as error:

                    print(
                        f" -> FAILED: {error}"
                    )

                    tuning_results.append(
                        {
                            "p": p,
                            "d": d,
                            "q": q,
                            "order": f"({p},{d},{q})",
                            "validation_rmse": np.nan,
                            "validation_mae": np.nan,
                            "status": f"failed: {error}",
                        }
                    )

    successful_results = [
        result
        for result in tuning_results
        if result["status"] == "success"
        and np.isfinite(
            result["validation_rmse"]
        )
    ]

    if not successful_results:
        raise RuntimeError(
            "No ARIMA configuration completed successfully."
        )

    best_result = min(
        successful_results,
        key=lambda x: x["validation_rmse"]
    )

    best_order = (
        best_result["p"],
        best_result["d"],
        best_result["q"]
    )

    return best_order, tuning_results


def train_final_arima(
    train_values,
    validation_values,
    best_order
):
    """
    Refit the selected ARIMA configuration using
    both training and validation data.

    The test dataset is intentionally excluded.
    """

    combined_values = np.concatenate(
        [
            np.asarray(train_values, dtype=float),
            np.asarray(validation_values, dtype=float)
        ]
    )

    print(
        f"  Training final ARIMA{best_order} "
        f"on {len(combined_values)} observations..."
    )

    model = ARIMA(
        combined_values,
        order=best_order
    )

    fitted_model = model.fit()

    return fitted_model


def save_tuning_results(
    stock_name,
    tuning_results
):
    """
    Save all ARIMA tuning results for a stock.
    """

    filename = stock_name_to_filename(stock_name)

    results_df = pd.DataFrame(
        tuning_results
    )

    results_df = results_df.sort_values(
        by="validation_rmse",
        na_position="last"
    )

    output_file = (
        METRICS_PATH
        / f"{filename}_ARIMA_tuning_results.csv"
    )

    results_df.to_csv(
        output_file,
        index=False
    )

    return output_file


def save_best_configuration(
    stock_name,
    best_order,
    tuning_results
):
    """
    Save the selected ARIMA configuration.
    """

    filename = stock_name_to_filename(stock_name)

    successful_results = [
        result
        for result in tuning_results
        if result["status"] == "success"
        and np.isfinite(
            result["validation_rmse"]
        )
    ]

    best_result = min(
        successful_results,
        key=lambda x: x["validation_rmse"]
    )

    result_df = pd.DataFrame(
        [
            {
                "stock": stock_name,
                "p": best_order[0],
                "d": best_order[1],
                "q": best_order[2],
                "order": str(best_order),
                "validation_rmse": best_result[
                    "validation_rmse"
                ],
                "validation_mae": best_result[
                    "validation_mae"
                ],
            }
        ]
    )

    output_file = (
        METRICS_PATH
        / f"{filename}_ARIMA_best_configuration.csv"
    )

    result_df.to_csv(
        output_file,
        index=False
    )

    return output_file


# ============================================================
# TRAIN ONE STOCK
# ============================================================

def train_stock(
    market,
    stock_name
):
    """
    Complete ARIMA training process for one stock.
    """

    print("\n" + "=" * 70)
    print(
        f"ARIMA TRAINING: {market.upper()} - {stock_name}"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    print("Loading training data...")

    train_df = load_dataset(
        stock_name,
        "train"
    )

    print(
        f"  Training observations: {len(train_df)}"
    )

    print("Loading validation data...")

    validation_df = load_dataset(
        stock_name,
        "validation"
    )

    print(
        f"  Validation observations: "
        f"{len(validation_df)}"
    )

    if len(train_df) < MINIMUM_OBSERVATIONS:
        raise ValueError(
            f"Insufficient training data. "
            f"Found {len(train_df)} observations."
        )

    if len(validation_df) < 1:
        raise ValueError(
            "Validation dataset is empty."
        )

    train_values = train_df[
        TARGET_COLUMN
    ].values.astype(float)

    validation_values = validation_df[
        TARGET_COLUMN
    ].values.astype(float)

    # --------------------------------------------------------
    # Hyperparameter tuning
    # --------------------------------------------------------

    print("\nStarting ARIMA hyperparameter tuning...")

    best_order, tuning_results = tune_arima(
        train_values=train_values,
        validation_values=validation_values
    )

    print(
        f"\n  Selected ARIMA order: {best_order}"
    )

    # --------------------------------------------------------
    # Save tuning results
    # --------------------------------------------------------

    tuning_file = save_tuning_results(
        stock_name,
        tuning_results
    )

    print(
        f"  Tuning results saved: {tuning_file.name}"
    )

    best_config_file = save_best_configuration(
        stock_name,
        best_order,
        tuning_results
    )

    print(
        "  Best configuration saved: "
        f"{best_config_file.name}"
    )

    # --------------------------------------------------------
    # Final training
    # --------------------------------------------------------

    print("\nRefitting final ARIMA model...")

    final_model = train_final_arima(
        train_values=train_values,
        validation_values=validation_values,
        best_order=best_order
    )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    filename = stock_name_to_filename(
        stock_name
    )

    model_file = (
        MODEL_PATH
        / f"{filename}_ARIMA_FINAL_"
        f"p{best_order[0]}_"
        f"d{best_order[1]}_"
        f"q{best_order[2]}.pkl"
    )

    joblib.dump(
        final_model,
        model_file
    )

    print(
        f"  Final model saved: {model_file.name}"
    )

    print(
        f"\n[PASS] {market}: {stock_name}"
    )

    return {
        "market": market,
        "stock": stock_name,
        "status": "success",
        "best_order": str(best_order),
        "model_file": str(model_file),
    }


# ============================================================
# MAIN BATCH PROCESS
# ============================================================

def main():
    """
    Train ARIMA models for all 10 stocks.
    """

    print("\n")
    print("=" * 70)
    print("BATCH ARIMA TRAINING")
    print("=" * 70)

    print(
        "\nStocks to process: 10"
    )

    print(
        "ARIMA configurations per stock: 18"
    )

    print(
        "Total maximum configurations: 180"
    )

    print(
        "\nTest data will NOT be used during training."
    )

    print(
        "Test data will be reserved for later evaluation."
    )

    successful = []
    failed = []

    # --------------------------------------------------------
    # Process every market and stock
    # --------------------------------------------------------

    for market, stocks in STOCKS.items():

        for stock_name in stocks:

            try:

                result = train_stock(
                    market=market,
                    stock_name=stock_name
                )

                successful.append(
                    result
                )

            except Exception as error:

                print("\n" + "-" * 70)
                print(
                    f"[FAIL] {market}: {stock_name}"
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
    # Save batch summary
    # --------------------------------------------------------

    summary = successful + failed

    summary_df = pd.DataFrame(
        summary
    )

    summary_file = (
        METRICS_PATH
        / "batch_arima_training_summary.csv"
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
    print("BATCH ARIMA TRAINING SUMMARY")
    print("=" * 70)

    print(
        f"Successful stocks : {len(successful)}"
    )

    print(
        f"Failed stocks     : {len(failed)}"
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
                f"{result['stock']} "
                f"-> ARIMA{result['best_order']}"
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
                f"         {result['error']}"
            )

    print(
        f"\nBatch summary saved: "
        f"{summary_file}"
    )

    print("\n" + "=" * 70)

    if len(successful) == 10:

        print(
            "ALL 10 STOCKS COMPLETED "
            "ARIMA TRAINING SUCCESSFULLY."
        )

    elif successful:

        print(
            f"{len(successful)} OUT OF 10 STOCKS "
            "COMPLETED ARIMA TRAINING."
        )

    else:

        print(
            "ARIMA TRAINING FAILED FOR ALL STOCKS."
        )

    print("=" * 70)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()