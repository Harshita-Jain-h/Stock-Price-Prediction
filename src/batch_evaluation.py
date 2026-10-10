"""
Batch Model Evaluation
======================

Evaluates LSTM, GRU and ARIMA predictions for all
10 predefined stocks.

Metrics:
    - RMSE
    - MAE
    - MAPE

Evaluation is performed ONLY on the reserved test data.

No training data or validation data is used for the
final evaluation metrics.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
)

PREDICTIONS_PATH = (
    PROJECT_ROOT / "outputs" / "predictions"
)

METRICS_PATH = (
    PROJECT_ROOT / "outputs" / "metrics"
)

PLOTS_PATH = (
    PROJECT_ROOT / "outputs" / "plots"
)

METRICS_PATH.mkdir(
    parents=True,
    exist_ok=True
)

PLOTS_PATH.mkdir(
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
# MODEL CONFIGURATION
# ============================================================

MODELS = [
    "LSTM",
    "GRU",
    "ARIMA",
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def stock_name_to_filename(stock_name):
    """
    Convert display stock name into the filename format
    used by the project.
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


# ============================================================
# LOAD TEST DATA
# ============================================================

def load_test_data(stock_name):
    """
    Load the reserved test dataset for a stock.
    """

    filename = stock_name_to_filename(
        stock_name
    )

    file_path = (
        PROCESSED_DATA_PATH
        / f"{filename}_test.csv"
    )

    if not file_path.exists():

        raise FileNotFoundError(
            f"Test dataset not found: "
            f"{file_path}"
        )

    df = pd.read_csv(
        file_path
    )

    if "Date" in df.columns:

        df["Date"] = pd.to_datetime(
            df["Date"]
        )

    if "Close" not in df.columns:

        raise ValueError(
            f"Close column not found in "
            f"{file_path.name}"
        )

    df["Close"] = pd.to_numeric(
        df["Close"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["Close"]
    ).reset_index(drop=True)

    return df


# ============================================================
# LOAD PREDICTIONS
# ============================================================

def load_prediction_file(
    stock_name,
    model_type
):
    """
    Load test predictions generated in Step 31.
    """

    filename = stock_name_to_filename(
        stock_name
    )

    prediction_file = (
        PREDICTIONS_PATH
        / f"{filename}_"
        f"{model_type}_test_predictions.csv"
    )

    if not prediction_file.exists():

        raise FileNotFoundError(
            f"Prediction file not found: "
            f"{prediction_file.name}"
        )

    df = pd.read_csv(
        prediction_file
    )

    if "Date" in df.columns:

        df["Date"] = pd.to_datetime(
            df["Date"]
        )

    required_columns = [
        "Date",
        "Actual",
        "Predicted",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"{prediction_file.name} is missing "
            f"columns: {missing_columns}"
        )

    df["Actual"] = pd.to_numeric(
        df["Actual"],
        errors="coerce"
    )

    df["Predicted"] = pd.to_numeric(
        df["Predicted"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "Actual",
            "Predicted"
        ]
    ).reset_index(drop=True)

    return df


# ============================================================
# RMSE
# ============================================================

def calculate_rmse(
    actual,
    predicted
):
    """
    Calculate Root Mean Squared Error.
    """

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    squared_errors = (
        actual - predicted
    ) ** 2

    return float(
        np.sqrt(
            np.mean(
                squared_errors
            )
        )
    )


# ============================================================
# MAE
# ============================================================

def calculate_mae(
    actual,
    predicted
):
    """
    Calculate Mean Absolute Error.
    """

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    absolute_errors = np.abs(
        actual - predicted
    )

    return float(
        np.mean(
            absolute_errors
        )
    )


# ============================================================
# MAPE
# ============================================================

def calculate_mape(
    actual,
    predicted
):
    """
    Calculate Mean Absolute Percentage Error.

    Actual values equal to zero are excluded to avoid
    division-by-zero problems.
    """

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    non_zero_mask = (
        actual != 0
    )

    if not np.any(
        non_zero_mask
    ):
        return np.nan

    actual_non_zero = (
        actual[non_zero_mask]
    )

    predicted_non_zero = (
        predicted[non_zero_mask]
    )

    percentage_errors = (
        np.abs(
            (
                actual_non_zero
                - predicted_non_zero
            )
            / actual_non_zero
        )
        * 100
    )

    return float(
        np.mean(
            percentage_errors
        )
    )


# ============================================================
# CALCULATE ALL METRICS
# ============================================================

def calculate_metrics(
    actual,
    predicted
):
    """
    Calculate RMSE, MAE and MAPE.
    """

    return {
        "RMSE": calculate_rmse(
            actual,
            predicted
        ),
        "MAE": calculate_mae(
            actual,
            predicted
        ),
        "MAPE": calculate_mape(
            actual,
            predicted
        ),
    }


# ============================================================
# CREATE MODEL COMPARISON PLOT
# ============================================================

def create_model_comparison_plot(
    stock_name,
    stock_results
):
    """
    Create a bar chart comparing RMSE, MAE and MAPE
    for LSTM, GRU and ARIMA.

    One separate graph is generated for each metric.
    """

    filename = stock_name_to_filename(
        stock_name
    )

    metrics_to_plot = [
        "RMSE",
        "MAE",
        "MAPE",
    ]

    for metric in metrics_to_plot:

        plt.figure(
            figsize=(8, 5)
        )

        model_names = [
            result["Model"]
            for result in stock_results
        ]

        values = [
            result[metric]
            for result in stock_results
        ]

        plt.bar(
            model_names,
            values
        )

        plt.title(
            f"{stock_name} - {metric} Comparison"
        )

        plt.xlabel(
            "Model"
        )

        plt.ylabel(
            metric
        )

        plt.grid(
            axis="y",
            alpha=0.3
        )

        plt.tight_layout()

        output_file = (
            PLOTS_PATH
            / f"{filename}_{metric.lower()}_comparison.png"
        )

        plt.savefig(
            output_file,
            dpi=150
        )

        plt.close()


# ============================================================
# CREATE COMBINED MODEL COMPARISON PLOT
# ============================================================

def create_combined_comparison_plot(
    stock_name,
    stock_results
):
    """
    Create a normalized comparison plot containing
    RMSE, MAE and MAPE.

    The values are displayed in separate panels to avoid
    mixing metrics with different units.
    """

    filename = stock_name_to_filename(
        stock_name
    )

    metrics = [
        "RMSE",
        "MAE",
        "MAPE",
    ]

    models = [
        result["Model"]
        for result in stock_results
    ]

    for metric in metrics:

        values = [
            result[metric]
            for result in stock_results
        ]

        plt.figure(
            figsize=(8, 5)
        )

        plt.plot(
            models,
            values,
            marker="o"
        )

        plt.title(
            f"{stock_name} - {metric}"
        )

        plt.xlabel(
            "Model"
        )

        plt.ylabel(
            metric
        )

        plt.grid(
            True,
            alpha=0.3
        )

        plt.tight_layout()

        output_file = (
            PLOTS_PATH
            / f"{filename}_{metric.lower()}_line.png"
        )

        plt.savefig(
            output_file,
            dpi=150
        )

        plt.close()


# ============================================================
# EVALUATE ONE STOCK
# ============================================================

def evaluate_stock(
    market,
    stock_name
):
    """
    Evaluate LSTM, GRU and ARIMA for one stock.
    """

    print("\n" + "=" * 70)

    print(
        f"EVALUATION: "
        f"{market.upper()} - {stock_name}"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # Load test dataset
    # --------------------------------------------------------

    test_df = load_test_data(
        stock_name
    )

    print(
        f"Test observations: "
        f"{len(test_df)}"
    )

    stock_results = []

    # --------------------------------------------------------
    # Evaluate each model
    # --------------------------------------------------------

    for model_type in MODELS:

        print(
            f"\nEvaluating {model_type}..."
        )

        prediction_df = load_prediction_file(
            stock_name,
            model_type
        )

        # ----------------------------------------------------
        # Align using dates
        # ----------------------------------------------------

        test_actual = test_df[
            [
                "Date",
                "Close"
            ]
        ].copy()

        test_actual = test_actual.rename(
            columns={
                "Close": "Actual_Test"
            }
        )

        merged = pd.merge(
            prediction_df,
            test_actual,
            on="Date",
            how="inner"
        )

        if merged.empty:

            raise ValueError(
                f"No matching test dates found "
                f"for {stock_name} - {model_type}."
            )

        actual = merged[
            "Actual_Test"
        ].values

        predicted = merged[
            "Predicted"
        ].values

        metrics = calculate_metrics(
            actual,
            predicted
        )

        result = {
            "Market": market,
            "Stock": stock_name,
            "Model": model_type,
            "Test_Observations": len(merged),
            "RMSE": metrics["RMSE"],
            "MAE": metrics["MAE"],
            "MAPE": metrics["MAPE"],
        }

        stock_results.append(
            result
        )

        print(
            f"  Test observations : "
            f"{len(merged)}"
        )

        print(
            f"  RMSE              : "
            f"{metrics['RMSE']:.6f}"
        )

        print(
            f"  MAE               : "
            f"{metrics['MAE']:.6f}"
        )

        print(
            f"  MAPE              : "
            f"{metrics['MAPE']:.6f}%"
        )

    # --------------------------------------------------------
    # Save stock-specific metrics
    # --------------------------------------------------------

    filename = stock_name_to_filename(
        stock_name
    )

    stock_metrics_file = (
        METRICS_PATH
        / f"{filename}_evaluation.csv"
    )

    stock_results_df = pd.DataFrame(
        stock_results
    )

    stock_results_df.to_csv(
        stock_metrics_file,
        index=False
    )

    # --------------------------------------------------------
    # Create plots
    # --------------------------------------------------------

    create_model_comparison_plot(
        stock_name,
        stock_results
    )

    create_combined_comparison_plot(
        stock_name,
        stock_results
    )

    print(
        f"\nMetrics saved: "
        f"{stock_metrics_file.name}"
    )

    print(
        f"[PASS] "
        f"{market}: {stock_name}"
    )

    return stock_results


# ============================================================
# CREATE COMPLETE EVALUATION DATASET
# ============================================================

def save_all_results(
    all_results
):
    """
    Save evaluation results for all stocks and models.
    """

    results_df = pd.DataFrame(
        all_results
    )

    output_file = (
        METRICS_PATH
        / "all_stocks_evaluation.csv"
    )

    results_df.to_csv(
        output_file,
        index=False
    )

    return output_file


# ============================================================
# CREATE MODEL SUMMARY
# ============================================================

def create_model_summary(
    all_results
):
    """
    Calculate average metrics for each model across
    all evaluated stocks.

    This is a descriptive summary only.
    It does not declare a universal best model.
    """

    results_df = pd.DataFrame(
        all_results
    )

    summary_df = (
        results_df
        .groupby("Model")
        [
            [
                "RMSE",
                "MAE",
                "MAPE"
            ]
        ]
        .mean()
        .reset_index()
    )

    summary_df = summary_df.rename(
        columns={
            "RMSE": "Average_RMSE",
            "MAE": "Average_MAE",
            "MAPE": "Average_MAPE",
        }
    )

    output_file = (
        METRICS_PATH
        / "model_average_metrics.csv"
    )

    summary_df.to_csv(
        output_file,
        index=False
    )

    return output_file


# ============================================================
# MAIN
# ============================================================

def main():
    """
    Evaluate all 10 predefined stocks.
    """

    print("\n")

    print("=" * 70)
    print("BATCH MODEL EVALUATION")
    print("=" * 70)

    print(
        "\nModels: LSTM, GRU, ARIMA"
    )

    print(
        "Metrics: RMSE, MAE, MAPE"
    )

    print(
        "Evaluation data: Reserved test set only"
    )

    print("=" * 70)

    all_results = []

    successful = []

    failed = []

    # --------------------------------------------------------
    # Evaluate all stocks
    # --------------------------------------------------------

    for market, stocks in STOCKS.items():

        for stock_name in stocks:

            try:

                stock_results = evaluate_stock(
                    market=market,
                    stock_name=stock_name
                )

                all_results.extend(
                    stock_results
                )

                successful.append(
                    {
                        "market": market,
                        "stock": stock_name,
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
                        "error": str(error),
                    }
                )

    # --------------------------------------------------------
    # Save complete results
    # --------------------------------------------------------

    if all_results:

        all_results_file = save_all_results(
            all_results
        )

        model_summary_file = (
            create_model_summary(
                all_results
            )
        )

        print(
            f"\nAll evaluation results saved: "
            f"{all_results_file}"
        )

        print(
            f"Model summary saved: "
            f"{model_summary_file}"
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n")

    print("=" * 70)
    print("BATCH EVALUATION SUMMARY")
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
        f"{len(STOCKS['india']) + len(STOCKS['us'])}"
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

    print("\n" + "=" * 70)

    if len(successful) == 10:

        print(
            "ALL 10 STOCKS COMPLETED "
            "MODEL EVALUATION SUCCESSFULLY."
        )

    else:

        print(
            f"{len(successful)} OUT OF 10 STOCKS "
            "COMPLETED MODEL EVALUATION."
        )

    print("=" * 70)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()