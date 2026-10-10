"""
Batch Visualization Generator
=============================

Creates final visualization files for all 10 stocks.

Visualizations:

1. Actual vs LSTM predictions
2. Actual vs GRU predictions
3. Actual vs ARIMA predictions
4. Future LSTM predictions
5. Future GRU predictions
6. Future ARIMA predictions
7. RMSE comparison
8. MAE comparison
9. MAPE comparison

This script does NOT train models.

It uses prediction and evaluation files generated
in previous steps.
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "predictions"
)

METRICS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
)

PLOTS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "plots"
)

PLOTS_PATH.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# STOCK CONFIGURATION
# ============================================================

STOCKS = {
    "india": [
        "TCS",
        "Infosys",
        "Reliance Industries",
        "HDFC Bank",
        "ICICI Bank",
    ],
    "us": [
        "Apple",
        "Microsoft",
        "Alphabet (Google)",
        "Amazon",
        "NVIDIA",
    ],
}


# ============================================================
# MODELS
# ============================================================

MODELS = [
    "LSTM",
    "GRU",
    "ARIMA",
]


# ============================================================
# FUTURE PERIODS
# ============================================================

FUTURE_PERIODS = [
    1,
    7,
    15,
    30,
]


# ============================================================
# HELPER
# ============================================================

def stock_name_to_filename(stock_name):
    """
    Convert stock display name to project filename format.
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
# LOAD TEST PREDICTIONS
# ============================================================

def load_test_predictions(
    stock_name,
    model_type
):
    """
    Load test prediction data.
    """

    filename = stock_name_to_filename(
        stock_name
    )

    file_path = (
        PREDICTIONS_PATH
        / f"{filename}_"
        f"{model_type}_test_predictions.csv"
    )

    if not file_path.exists():

        raise FileNotFoundError(
            f"Prediction file not found: "
            f"{file_path.name}"
        )

    df = pd.read_csv(
        file_path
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

    for column in required_columns:

        if column not in df.columns:

            raise ValueError(
                f"{file_path.name} does not contain "
                f"'{column}' column."
            )

    return df


# ============================================================
# LOAD FUTURE PREDICTIONS
# ============================================================

def load_future_predictions(
    stock_name,
    model_type,
    days
):
    """
    Load future prediction data.
    """

    filename = stock_name_to_filename(
        stock_name
    )

    file_path = (
        PREDICTIONS_PATH
        / f"{filename}_"
        f"{model_type}_future_"
        f"{days}_days.csv"
    )

    if not file_path.exists():

        raise FileNotFoundError(
            f"Future prediction file not found: "
            f"{file_path.name}"
        )

    df = pd.read_csv(
        file_path
    )

    if "Date" in df.columns:

        df["Date"] = pd.to_datetime(
            df["Date"]
        )

    return df


# ============================================================
# ACTUAL VS PREDICTED GRAPH
# ============================================================

def create_actual_vs_prediction_plot(
    stock_name,
    model_type
):
    """
    Create an Actual vs Predicted graph for one model.
    """

    df = load_test_predictions(
        stock_name,
        model_type
    )

    filename = stock_name_to_filename(
        stock_name
    )

    plt.figure(
        figsize=(12, 6)
    )

    plt.plot(
        df["Date"],
        df["Actual"],
        label="Actual",
        linewidth=1.5
    )

    plt.plot(
        df["Date"],
        df["Predicted"],
        label=f"{model_type} Predicted",
        linewidth=1.2
    )

    plt.title(
        f"{stock_name} - Actual vs {model_type} Prediction"
    )

    plt.xlabel(
        "Date"
    )

    plt.ylabel(
        "Closing Price"
    )

    plt.legend()

    plt.grid(
        True,
        alpha=0.3
    )

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    output_file = (
        PLOTS_PATH
        / f"{filename}_actual_vs_{model_type.lower()}.png"
    )

    plt.savefig(
        output_file,
        dpi=150
    )

    plt.close()

    return output_file


# ============================================================
# ALL MODELS COMBINED GRAPH
# ============================================================

def create_combined_prediction_plot(
    stock_name
):
    """
    Create one graph containing actual prices and
    predictions from all three models.
    """

    prediction_data = {}

    for model_type in MODELS:

        prediction_data[
            model_type
        ] = load_test_predictions(
            stock_name,
            model_type
        )

    actual_df = prediction_data[
        "LSTM"
    ]

    filename = stock_name_to_filename(
        stock_name
    )

    plt.figure(
        figsize=(13, 6)
    )

    plt.plot(
        actual_df["Date"],
        actual_df["Actual"],
        label="Actual",
        linewidth=2
    )

    for model_type in MODELS:

        df = prediction_data[
            model_type
        ]

        plt.plot(
            df["Date"],
            df["Predicted"],
            label=f"{model_type} Predicted",
            linewidth=1
        )

    plt.title(
        f"{stock_name} - Model Prediction Comparison"
    )

    plt.xlabel(
        "Date"
    )

    plt.ylabel(
        "Closing Price"
    )

    plt.legend()

    plt.grid(
        True,
        alpha=0.3
    )

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    output_file = (
        PLOTS_PATH
        / f"{filename}_all_models_prediction_comparison.png"
    )

    plt.savefig(
        output_file,
        dpi=150
    )

    plt.close()

    return output_file


# ============================================================
# FUTURE PREDICTION GRAPH
# ============================================================

def create_future_prediction_plot(
    stock_name,
    model_type,
    days
):
    """
    Create a future forecast graph.
    """

    df = load_future_predictions(
        stock_name,
        model_type,
        days
    )

    filename = stock_name_to_filename(
        stock_name
    )

    plt.figure(
        figsize=(10, 5)
    )

    plt.plot(
        df["Date"],
        df["Predicted"],
        marker="o",
        linewidth=1.5
    )

    plt.title(
        f"{stock_name} - "
        f"{model_type} {days}-Day Forecast"
    )

    plt.xlabel(
        "Future Date"
    )

    plt.ylabel(
        "Predicted Closing Price"
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    output_file = (
        PLOTS_PATH
        / f"{filename}_"
        f"{model_type.lower()}_future_"
        f"{days}_days.png"
    )

    plt.savefig(
        output_file,
        dpi=150
    )

    plt.close()

    return output_file


# ============================================================
# FUTURE MODEL COMPARISON
# ============================================================

def create_future_model_comparison(
    stock_name,
    days
):
    """
    Compare LSTM, GRU and ARIMA future forecasts
    for the requested period.
    """

    filename = stock_name_to_filename(
        stock_name
    )

    plt.figure(
        figsize=(10, 5)
    )

    for model_type in MODELS:

        df = load_future_predictions(
            stock_name,
            model_type,
            days
        )

        plt.plot(
            df["Date"],
            df["Predicted"],
            marker="o",
            label=model_type,
            linewidth=1.5
        )

    plt.title(
        f"{stock_name} - "
        f"{days}-Day Future Forecast Comparison"
    )

    plt.xlabel(
        "Future Date"
    )

    plt.ylabel(
        "Predicted Closing Price"
    )

    plt.legend()

    plt.grid(
        True,
        alpha=0.3
    )

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    output_file = (
        PLOTS_PATH
        / f"{filename}_"
        f"future_{days}_days_model_comparison.png"
    )

    plt.savefig(
        output_file,
        dpi=150
    )

    plt.close()

    return output_file


# ============================================================
# LOAD EVALUATION RESULTS
# ============================================================

def load_evaluation_results(
    stock_name
):
    """
    Load evaluation metrics generated in Step 32.
    """

    filename = stock_name_to_filename(
        stock_name
    )

    file_path = (
        METRICS_PATH
        / f"{filename}_evaluation.csv"
    )

    if not file_path.exists():

        raise FileNotFoundError(
            f"Evaluation file not found: "
            f"{file_path.name}"
        )

    return pd.read_csv(
        file_path
    )


# ============================================================
# METRIC COMPARISON GRAPH
# ============================================================

def create_metric_comparison_plot(
    stock_name,
    metric
):
    """
    Create a model comparison graph for one metric.
    """

    df = load_evaluation_results(
        stock_name
    )

    if metric not in df.columns:

        raise ValueError(
            f"Metric '{metric}' not found."
        )

    filename = stock_name_to_filename(
        stock_name
    )

    plt.figure(
        figsize=(8, 5)
    )

    plt.bar(
        df["Model"],
        df[metric]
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
        / f"{filename}_final_"
        f"{metric.lower()}_comparison.png"
    )

    plt.savefig(
        output_file,
        dpi=150
    )

    plt.close()

    return output_file


# ============================================================
# ALL METRICS GRAPH
# ============================================================

def create_all_metrics_plot(
    stock_name
):
    """
    Create three separate metric graphs:
    RMSE, MAE and MAPE.
    """

    for metric in [
        "RMSE",
        "MAE",
        "MAPE",
    ]:

        create_metric_comparison_plot(
            stock_name,
            metric
        )


# ============================================================
# PROCESS ONE STOCK
# ============================================================

def process_stock(
    market,
    stock_name
):
    """
    Generate all visualizations for one stock.
    """

    print("\n" + "=" * 70)

    print(
        f"VISUALIZATIONS: "
        f"{market.upper()} - {stock_name}"
    )

    print("=" * 70)

    generated = 0

    # --------------------------------------------------------
    # Test prediction graphs
    # --------------------------------------------------------

    for model_type in MODELS:

        print(
            f"\nCreating {model_type} "
            "actual-vs-predicted graph..."
        )

        output_file = (
            create_actual_vs_prediction_plot(
                stock_name,
                model_type
            )
        )

        print(
            f"  Saved: {output_file.name}"
        )

        generated += 1

    # --------------------------------------------------------
    # Combined model graph
    # --------------------------------------------------------

    print(
        "\nCreating combined model "
        "prediction graph..."
    )

    output_file = (
        create_combined_prediction_plot(
            stock_name
        )
    )

    print(
        f"  Saved: {output_file.name}"
    )

    generated += 1

    # --------------------------------------------------------
    # Future prediction graphs
    # --------------------------------------------------------

    for model_type in MODELS:

        for days in FUTURE_PERIODS:

            print(
                f"Creating {model_type} "
                f"{days}-day forecast graph..."
            )

            output_file = (
                create_future_prediction_plot(
                    stock_name,
                    model_type,
                    days
                )
            )

            print(
                f"  Saved: {output_file.name}"
            )

            generated += 1

    # --------------------------------------------------------
    # Future model comparisons
    # --------------------------------------------------------

    for days in FUTURE_PERIODS:

        print(
            f"Creating {days}-day "
            "model forecast comparison..."
        )

        output_file = (
            create_future_model_comparison(
                stock_name,
                days
            )
        )

        print(
            f"  Saved: {output_file.name}"
        )

        generated += 1

    # --------------------------------------------------------
    # Metric graphs
    # --------------------------------------------------------

    print(
        "\nCreating evaluation metric graphs..."
    )

    for metric in [
        "RMSE",
        "MAE",
        "MAPE",
    ]:

        output_file = (
            create_metric_comparison_plot(
                stock_name,
                metric
            )
        )

        print(
            f"  Saved: {output_file.name}"
        )

        generated += 1

    print(
        f"\n[PASS] {market}: "
        f"{stock_name}"
    )

    print(
        f"Visualizations generated: "
        f"{generated}"
    )

    return generated


# ============================================================
# MAIN
# ============================================================

def main():
    """
    Generate visualizations for all 10 stocks.
    """

    print("\n")

    print("=" * 70)
    print("BATCH VISUALIZATION GENERATION")
    print("=" * 70)

    print(
        "\nStocks: 10"
    )

    print(
        "Models: LSTM, GRU, ARIMA"
    )

    print(
        "Prediction periods: "
        "1, 7, 15, 30 trading days"
    )

    print("=" * 70)

    successful = []

    failed = []

    total_visualizations = 0

    # --------------------------------------------------------
    # Process all stocks
    # --------------------------------------------------------

    for market, stock_list in STOCKS.items():

        for stock_name in stock_list:

            try:

                generated = process_stock(
                    market,
                    stock_name
                )

                successful.append(
                    {
                        "market": market,
                        "stock": stock_name,
                        "visualizations": generated,
                    }
                )

                total_visualizations += (
                    generated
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
    # Final summary
    # --------------------------------------------------------

    print("\n")

    print("=" * 70)
    print("BATCH VISUALIZATION SUMMARY")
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

    print(
        f"Total visualizations generated : "
        f"{total_visualizations}"
    )

    if successful:

        print("\nSuccessful:")

        for result in successful:

            print(
                f"  [PASS] "
                f"{result['market']}: "
                f"{result['stock']} "
                f"({result['visualizations']} plots)"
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
            "VISUALIZATION GENERATION SUCCESSFULLY."
        )

    else:

        print(
            f"{len(successful)} OUT OF 10 STOCKS "
            "COMPLETED VISUALIZATION GENERATION."
        )

    print("=" * 70)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()