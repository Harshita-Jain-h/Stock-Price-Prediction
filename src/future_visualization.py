"""
Future prediction visualization module.

Creates future stock-price forecast graphs for:
- 1 Day
- 7 Days
- 15 Days
- 30 Days

Models:
- LSTM
- GRU
- ARIMA
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PREDICTION_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "predictions"
)

PLOTS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "plots"
)


# ============================================================
# PREDICTION PERIODS
# ============================================================

PREDICTION_FILES = {
    "1 Day": "TCS_future_1_day.csv",
    "7 Days": "TCS_future_7_days.csv",
    "15 Days": "TCS_future_15_days.csv",
    "30 Days": "TCS_future_30_days.csv",
}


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
# CREATE FUTURE FORECAST GRAPH
# ============================================================

def create_future_plot(
    df,
    period_name
):
    """
    Create a future prediction graph
    containing LSTM, GRU, and ARIMA.
    """

    plt.figure(
        figsize=(14, 7)
    )

    plt.plot(
        df["Date"],
        df["LSTM_Predicted_Close"],
        marker="o",
        label="LSTM"
    )

    plt.plot(
        df["Date"],
        df["GRU_Predicted_Close"],
        marker="o",
        label="GRU"
    )

    plt.plot(
        df["Date"],
        df["ARIMA_Predicted_Close"],
        marker="o",
        label="ARIMA"
    )

    plt.title(
        f"TCS Future Stock Price Prediction - "
        f"{period_name}"
    )

    plt.xlabel(
        "Future Trading Date"
    )

    plt.ylabel(
        "Predicted Closing Price"
    )

    plt.legend()

    plt.xticks(
        rotation=45
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    safe_period_name = (
        period_name
        .lower()
        .replace(" ", "_")
    )

    output_file = (
        PLOTS_PATH
        / f"TCS_future_{safe_period_name}.png"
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
    print("FUTURE PREDICTION VISUALIZATION")
    print("=" * 70)

    create_plot_directory()

    print()

    for period_name, filename in PREDICTION_FILES.items():

        prediction_file = (
            PREDICTION_PATH
            / filename
        )

        print(
            f"Processing {period_name}..."
        )

        if not prediction_file.exists():

            raise FileNotFoundError(
                f"Prediction file not found:\n"
                f"{prediction_file}\n\n"
                f"Run Step 22 first."
            )

        df = pd.read_csv(
            prediction_file
        )

        required_columns = [
            "Prediction_Day",
            "Date",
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
                f"Missing columns in "
                f"{filename}: "
                f"{missing_columns}"
            )

        output_file = create_future_plot(
            df,
            period_name
        )

        print(
            f"  Graph saved:"
        )

        print(
            f"  {output_file}"
        )

    print()
    print("=" * 70)
    print(
        "FUTURE VISUALIZATION COMPLETED SUCCESSFULLY"
    )
    print("=" * 70)

    print()
    print(
        "Graphs are saved in:"
    )

    print(
        PLOTS_PATH
    )