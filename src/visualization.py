"""
Visualization utilities for stock price prediction.

Creates:
1. Actual vs LSTM predictions
2. Actual vs GRU predictions
3. Actual vs ARIMA predictions
4. RMSE comparison
5. MAE comparison
6. MAPE comparison
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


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

METRICS_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
    / "TCS_model_evaluation.csv"
)

PLOTS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "plots"
)


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

def create_plot_directory():
    """
    Create the plots directory if it does not exist.
    """

    PLOTS_PATH.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# ACTUAL VS PREDICTED
# ============================================================

def create_prediction_plot(
    df,
    prediction_column,
    model_name
):
    """
    Create an Actual vs Predicted closing-price graph.
    """

    plt.figure(figsize=(14, 6))

    plt.plot(
        df["Date"],
        df["Actual_Close"],
        label="Actual Close"
    )

    plt.plot(
        df["Date"],
        df[prediction_column],
        label=f"{model_name} Prediction"
    )

    plt.title(
        f"TCS Actual vs {model_name} Predicted Closing Price"
    )

    plt.xlabel("Date")
    plt.ylabel("Closing Price")

    plt.legend()

    plt.xticks(rotation=45)

    plt.tight_layout()

    output_file = (
        PLOTS_PATH
        / f"TCS_actual_vs_{model_name.lower()}.png"
    )

    plt.savefig(
        output_file,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    return output_file


# ============================================================
# RMSE GRAPH
# ============================================================

def create_metric_plot(
    metrics_df,
    metric_name
):
    """
    Create a bar chart for a selected evaluation metric.
    """

    plt.figure(figsize=(8, 6))

    plt.bar(
        metrics_df["Model"],
        metrics_df[metric_name]
    )

    plt.title(
        f"{metric_name} Comparison"
    )

    plt.xlabel("Model")
    plt.ylabel(metric_name)

    plt.tight_layout()

    output_file = (
        PLOTS_PATH
        / f"TCS_{metric_name.lower()}_comparison.png"
    )

    plt.savefig(
        output_file,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    return output_file


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("PREDICTION VISUALIZATION")
    print("=" * 70)

    create_plot_directory()

    # --------------------------------------------------------
    # LOAD PREDICTIONS
    # --------------------------------------------------------

    if not PREDICTION_FILE.exists():
        raise FileNotFoundError(
            f"Prediction file not found:\n{PREDICTION_FILE}"
        )

    prediction_df = pd.read_csv(
        PREDICTION_FILE
    )

    prediction_df["Date"] = pd.to_datetime(
        prediction_df["Date"]
    )

    print()
    print("Prediction data loaded successfully.")
    print(
        f"Rows: {len(prediction_df)}"
    )

    # --------------------------------------------------------
    # CREATE MODEL PREDICTION GRAPHS
    # --------------------------------------------------------

    model_columns = {
        "LSTM": "LSTM_Predicted_Close",
        "GRU": "GRU_Predicted_Close",
        "ARIMA": "ARIMA_Predicted_Close",
    }

    print()
    print("Creating prediction graphs...")

    for model_name, prediction_column in model_columns.items():

        output_file = create_prediction_plot(
            prediction_df,
            prediction_column,
            model_name
        )

        print(
            f"{model_name} graph saved:"
        )
        print(
            f"  {output_file}"
        )

    # --------------------------------------------------------
    # LOAD EVALUATION METRICS
    # --------------------------------------------------------

    if not METRICS_FILE.exists():
        raise FileNotFoundError(
            f"Evaluation file not found:\n{METRICS_FILE}"
        )

    metrics_df = pd.read_csv(
        METRICS_FILE
    )

    print()
    print("Evaluation metrics loaded successfully.")

    # --------------------------------------------------------
    # CREATE METRIC GRAPHS
    # --------------------------------------------------------

    metrics = [
        "RMSE",
        "MAE",
        "MAPE",
    ]

    print()
    print("Creating evaluation metric graphs...")

    for metric in metrics:

        output_file = create_metric_plot(
            metrics_df,
            metric
        )

        print(
            f"{metric} graph saved:"
        )
        print(
            f"  {output_file}"
        )

    # --------------------------------------------------------
    # COMPLETION MESSAGE
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("VISUALIZATION COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print()
    print("All graphs are saved in:")
    print(PLOTS_PATH)