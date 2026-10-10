"""
LSTM and GRU training/validation loss analysis.

This module:
1. Finds a training history containing validation loss.
2. Prefers the original tuning/training history when
   the final training history does not contain val_loss.
3. Saves a standardized history CSV.
4. Creates training vs validation loss graphs.

Important:
The final LSTM/GRU models were trained on combined
training + validation data, so their final history
contains only training loss.

Therefore, validation-loss graphs are created from
the earlier tuning/training run that contains val_loss.
"""


from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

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


# ============================================================
# DIRECTORY CREATION
# ============================================================

def create_output_directories():
    """
    Create required output directories.
    """

    METRICS_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    PLOTS_PATH.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# FIND HISTORY FILE
# ============================================================

def find_history_file(model_name):
    """
    Find a history CSV containing validation loss.

    Priority:
    1. Original training history with val_loss.
    2. Other history file with val_loss.

    The final history is checked first only to determine
    whether it actually contains validation loss.
    """

    model_name_upper = model_name.upper()

    all_csv_files = list(
        METRICS_PATH.glob("*.csv")
    )

    candidates = []

    for file in all_csv_files:

        filename_upper = file.name.upper()

        if model_name_upper not in filename_upper:
            continue

        if "HISTORY" not in filename_upper:
            continue

        candidates.append(file)

    if not candidates:

        raise FileNotFoundError(
            f"No training history file found for "
            f"{model_name}.\n\n"
            f"Check this folder:\n"
            f"{METRICS_PATH}"
        )

    # --------------------------------------------------------
    # Check every candidate for validation loss.
    # --------------------------------------------------------

    valid_candidates = []

    for file in candidates:

        try:

            df = pd.read_csv(file)

        except Exception:
            continue

        columns_lower = [
            column.lower()
            for column in df.columns
        ]

        has_training_loss = (
            "loss" in columns_lower
            or any(
                "training" in column
                and "loss" in column
                for column in columns_lower
            )
        )

        has_validation_loss = (
            "val_loss" in columns_lower
            or any(
                "validation" in column
                and "loss" in column
                for column in columns_lower
            )
        )

        if (
            has_training_loss
            and has_validation_loss
        ):
            valid_candidates.append(file)

    if not valid_candidates:

        raise ValueError(
            f"No {model_name} history file contains "
            f"both training loss and validation loss.\n\n"
            f"Available history files:\n"
            + "\n".join(
                f"  - {file.name}"
                for file in candidates
            )
        )

    # --------------------------------------------------------
    # Prefer the non-FINAL history because the final model
    # was trained without validation_data.
    # --------------------------------------------------------

    non_final_candidates = [
        file
        for file in valid_candidates
        if "FINAL" not in file.name.upper()
    ]

    if non_final_candidates:

        # Prefer the most descriptive original training file.
        return sorted(
            non_final_candidates,
            key=lambda file: file.name
        )[0]

    return valid_candidates[0]


# ============================================================
# LOAD TRAINING HISTORY
# ============================================================

def load_training_history(model_name):
    """
    Load and standardize training history.

    Returns:
        standardized DataFrame
        source history file
    """

    history_file = find_history_file(
        model_name
    )

    df = pd.read_csv(
        history_file
    )

    # --------------------------------------------------------
    # Find training loss
    # --------------------------------------------------------

    training_column = None

    for column in df.columns:

        column_lower = column.lower()

        if column_lower == "loss":

            training_column = column
            break

        if (
            "training" in column_lower
            and "loss" in column_lower
        ):

            training_column = column
            break

    if training_column is None:

        raise ValueError(
            f"Training loss column not found in:\n"
            f"{history_file}\n\n"
            f"Available columns:\n"
            f"{list(df.columns)}"
        )

    # --------------------------------------------------------
    # Find validation loss
    # --------------------------------------------------------

    validation_column = None

    for column in df.columns:

        column_lower = column.lower()

        if column_lower == "val_loss":

            validation_column = column
            break

        if (
            "validation" in column_lower
            and "loss" in column_lower
        ):

            validation_column = column
            break

    if validation_column is None:

        raise ValueError(
            f"Validation loss column not found in:\n"
            f"{history_file}\n\n"
            f"Available columns:\n"
            f"{list(df.columns)}"
        )

    # --------------------------------------------------------
    # Epoch column
    # --------------------------------------------------------

    if "epoch" in df.columns:

        epochs = df["epoch"]

    else:

        epochs = range(
            1,
            len(df) + 1
        )

    # --------------------------------------------------------
    # Standardized DataFrame
    # --------------------------------------------------------

    standardized_df = pd.DataFrame(
        {
            "Epoch": list(epochs),
            "Training_Loss": df[
                training_column
            ],
            "Validation_Loss": df[
                validation_column
            ],
        }
    )

    standardized_df = (
        standardized_df
        .reset_index(drop=True)
    )

    return (
        standardized_df,
        history_file
    )


# ============================================================
# SAVE STANDARDIZED HISTORY
# ============================================================

def save_standardized_history(
    df,
    model_name
):
    """
    Save standardized training history.
    """

    output_file = (
        METRICS_PATH
        / f"TCS_{model_name}_training_history.csv"
    )

    df.to_csv(
        output_file,
        index=False
    )

    return output_file


# ============================================================
# CREATE LOSS GRAPH
# ============================================================

def create_loss_plot(
    df,
    model_name
):
    """
    Create training vs validation loss graph.
    """

    plt.figure(
        figsize=(12, 6)
    )

    plt.plot(
        df["Epoch"],
        df["Training_Loss"],
        label="Training Loss"
    )

    plt.plot(
        df["Epoch"],
        df["Validation_Loss"],
        label="Validation Loss"
    )

    plt.title(
        f"TCS {model_name} "
        "Training and Validation Loss"
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Loss (MSE)"
    )

    plt.legend()

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    output_file = (
        PLOTS_PATH
        / f"TCS_{model_name}_"
        "training_validation_loss.png"
    )

    plt.savefig(
        output_file,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    return output_file


# ============================================================
# ANALYZE MODEL
# ============================================================

def analyze_model(
    model_name
):
    """
    Analyze LSTM or GRU training history.
    """

    print()

    print(
        f"Analyzing {model_name} training history..."
    )

    history_df, source_file = (
        load_training_history(
            model_name
        )
    )

    print()

    print(
        "Selected history file:"
    )

    print(
        f"  {source_file.name}"
    )

    print()

    standardized_file = (
        save_standardized_history(
            history_df,
            model_name
        )
    )

    plot_file = create_loss_plot(
        history_df,
        model_name
    )

    print(
        f"Epochs analyzed: "
        f"{len(history_df)}"
    )

    print()

    print(
        "Standardized history saved:"
    )

    print(
        f"  {standardized_file}"
    )

    print()

    print(
        "Loss graph saved:"
    )

    print(
        f"  {plot_file}"
    )

    return history_df


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 70)

    print(
        "LSTM / GRU TRAINING LOSS ANALYSIS"
    )

    print("=" * 70)

    create_output_directories()

    # --------------------------------------------------------
    # LSTM
    # --------------------------------------------------------

    lstm_history = analyze_model(
        "LSTM"
    )

    # --------------------------------------------------------
    # GRU
    # --------------------------------------------------------

    gru_history = analyze_model(
        "GRU"
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print()

    print("=" * 70)

    print(
        "TRAINING HISTORY SUMMARY"
    )

    print("=" * 70)

    print()

    print("LSTM:")

    print(
        f"  Epochs: "
        f"{len(lstm_history)}"
    )

    print(
        f"  Final training loss: "
        f"{lstm_history['Training_Loss'].iloc[-1]:.6f}"
    )

    print(
        f"  Final validation loss: "
        f"{lstm_history['Validation_Loss'].iloc[-1]:.6f}"
    )

    print()

    print("GRU:")

    print(
        f"  Epochs: "
        f"{len(gru_history)}"
    )

    print(
        f"  Final training loss: "
        f"{gru_history['Training_Loss'].iloc[-1]:.6f}"
    )

    print(
        f"  Final validation loss: "
        f"{gru_history['Validation_Loss'].iloc[-1]:.6f}"
    )

    print()

    print("=" * 70)

    print(
        "LOSS ANALYSIS COMPLETED SUCCESSFULLY"
    )

    print("=" * 70)