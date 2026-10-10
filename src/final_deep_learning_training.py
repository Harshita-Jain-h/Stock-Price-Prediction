"""
Final training pipeline for selected LSTM and GRU models.

This module:

1. Reads the best hyperparameter configuration from Step 15.
2. Combines training and validation data.
3. Fits a new scaler on training + validation data.
4. Creates final training sequences.
5. Creates test sequences using historical context only.
6. Builds the selected LSTM or GRU model.
7. Trains using the best epoch found during tuning.
8. Does NOT use test targets for training.
9. Saves the final model.
10. Saves the final scaler.
11. Saves the training history.

The test dataset remains completely untouched during training.
"""

from pathlib import Path

import joblib
import pandas as pd

from models.lstm_model import build_lstm_model
from models.gru_model import build_gru_model

from src.sequence_builder import (
    fit_scaler,
    transform_data,
    create_sequences,
    create_split_sequences,
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = (
    PROJECT_ROOT / "data" / "processed"
)

TUNING_RESULTS_PATH = (
    PROJECT_ROOT / "outputs" / "metrics"
)

SAVED_MODELS_PATH = (
    PROJECT_ROOT / "saved_models" / "final"
)

SCALER_PATH = (
    PROJECT_ROOT / "saved_models" / "scalers"
)

FINAL_HISTORY_PATH = (
    PROJECT_ROOT / "outputs" / "metrics"
)


# ============================================================
# IMPORT PROJECT CONFIGURATION
# ============================================================

from src.config import DEEP_LEARNING_FEATURES


# ============================================================
# LOAD BEST CONFIGURATION
# ============================================================

def load_best_configuration(
    stock_name,
    model_name,
):
    """
    Load the best hyperparameter configuration produced
    during Step 15.

    The configuration with the lowest validation loss
    is selected.
    """

    model_name = model_name.upper()

    tuning_file = (
        TUNING_RESULTS_PATH
        / f"{stock_name}_{model_name}_hyperparameter_tuning.csv"
    )

    if not tuning_file.exists():
        raise FileNotFoundError(
            f"Tuning result file not found: {tuning_file}"
        )

    results_df = pd.read_csv(tuning_file)

    successful_results = results_df[
        results_df["status"] == "SUCCESS"
    ].copy()

    if successful_results.empty:
        raise ValueError(
            f"No successful configurations found in "
            f"{tuning_file}"
        )

    successful_results = successful_results.sort_values(
        by="best_val_loss",
        ascending=True,
    )

    best = successful_results.iloc[0]

    configuration = {
        "sequence_length": int(
            best["sequence_length"]
        ),
        "units": int(
            best["units"]
        ),
        "layers": int(
            best["layers"]
        ),
        "batch_size": int(
            best["batch_size"]
        ),
        "learning_rate": float(
            best["learning_rate"]
        ),
        "max_epochs": int(
            best["epochs"]
        ),
        "best_epoch": int(
            best["best_epoch"]
        ),
        "best_val_loss": float(
            best["best_val_loss"]
        ),
    }

    return configuration


# ============================================================
# LOAD DATA
# ============================================================

def load_data(stock_name):
    """
    Load train, validation and test CSV files.
    """

    train_path = (
        PROCESSED_PATH
        / f"{stock_name}_train.csv"
    )

    validation_path = (
        PROCESSED_PATH
        / f"{stock_name}_validation.csv"
    )

    test_path = (
        PROCESSED_PATH
        / f"{stock_name}_test.csv"
    )

    for path in [
        train_path,
        validation_path,
        test_path,
    ]:

        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)
    test_df = pd.read_csv(test_path)

    return (
        train_df,
        validation_df,
        test_df,
    )


# ============================================================
# BUILD FINAL MODEL
# ============================================================

def build_final_model(
    model_name,
    input_shape,
    units,
    layers,
    learning_rate,
):
    """
    Build the selected LSTM or GRU model.
    """

    model_name = model_name.upper()

    if model_name == "LSTM":

        return build_lstm_model(
            input_shape=input_shape,
            units=units,
            layers=layers,
            learning_rate=learning_rate,
        )

    if model_name == "GRU":

        return build_gru_model(
            input_shape=input_shape,
            units=units,
            layers=layers,
            learning_rate=learning_rate,
        )

    raise ValueError(
        "model_name must be either 'LSTM' or 'GRU'."
    )


# ============================================================
# FINAL TRAINING
# ============================================================

def train_final_model(
    stock_name,
    model_name,
):
    """
    Train the final selected LSTM or GRU model.

    Training and validation data are combined after
    hyperparameter selection.

    The test dataset is never used as training data.
    """

    model_name = model_name.upper()

    print()
    print("=" * 70)
    print("FINAL DEEP LEARNING MODEL TRAINING")
    print("=" * 70)
    print()

    print("Stock:", stock_name)
    print("Model:", model_name)

    # --------------------------------------------------------
    # Load best configuration
    # --------------------------------------------------------

    configuration = load_best_configuration(
        stock_name=stock_name,
        model_name=model_name,
    )

    print()
    print("Selected configuration:")
    print()

    print(
        "Sequence length:",
        configuration["sequence_length"],
    )

    print(
        "Units:",
        configuration["units"],
    )

    print(
        "Layers:",
        configuration["layers"],
    )

    print(
        "Batch size:",
        configuration["batch_size"],
    )

    print(
        "Learning rate:",
        configuration["learning_rate"],
    )

    print(
        "Best epoch:",
        configuration["best_epoch"],
    )

    print(
        "Validation loss during tuning:",
        configuration["best_val_loss"],
    )

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    train_df, validation_df, test_df = load_data(
        stock_name
    )

    print()
    print("Original dataset sizes:")
    print("Training:", len(train_df))
    print("Validation:", len(validation_df))
    print("Test:", len(test_df))

    # --------------------------------------------------------
    # Combine training and validation
    # --------------------------------------------------------

    combined_train_df = pd.concat(
        [
            train_df,
            validation_df,
        ],
        ignore_index=True,
    )

    print()
    print(
        "Final training rows:",
        len(combined_train_df),
    )

    # --------------------------------------------------------
    # Fit scaler on final training data
    # --------------------------------------------------------
    #
    # At this stage validation data has already served its
    # purpose for hyperparameter selection.
    #
    # The test data is still excluded.
    # --------------------------------------------------------

    scaler = fit_scaler(
        combined_train_df
    )

    final_train_scaled = transform_data(
        combined_train_df,
        scaler,
    )

    test_scaled = transform_data(
        test_df,
        scaler,
    )

    # --------------------------------------------------------
    # Target index
    # --------------------------------------------------------

    target_index = (
        DEEP_LEARNING_FEATURES.index("Close")
    )

    sequence_length = (
        configuration["sequence_length"]
    )

    # --------------------------------------------------------
    # Final training sequences
    # --------------------------------------------------------

    X_train, y_train = create_sequences(
        scaled_data=final_train_scaled,
        sequence_length=sequence_length,
        target_index=target_index,
    )

    # --------------------------------------------------------
    # Test sequences
    # --------------------------------------------------------
    #
    # Only the historical observations immediately before
    # the test period are used as sequence context.
    #
    # No future test targets are used to construct inputs.
    # --------------------------------------------------------

    test_context = final_train_scaled[
        -sequence_length:
    ]

    X_test, y_test = create_split_sequences(
        target_scaled=test_scaled,
        context_scaled=test_context,
        sequence_length=sequence_length,
        target_index=target_index,
    )

    print()
    print("Final sequence shapes:")
    print()
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)

    # --------------------------------------------------------
    # Input shape
    # --------------------------------------------------------

    input_shape = (
        X_train.shape[1],
        X_train.shape[2],
    )

    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    model = build_final_model(
        model_name=model_name,
        input_shape=input_shape,
        units=configuration["units"],
        layers=configuration["layers"],
        learning_rate=configuration[
            "learning_rate"
        ],
    )

    print()
    print("Input shape:", input_shape)

    # --------------------------------------------------------
    # Final training
    # --------------------------------------------------------
    #
    # No validation_data is used here because the validation
    # period has already been incorporated into the final
    # training set.
    #
    # The best_epoch discovered during Step 15 determines
    # how long this final model is trained.
    # --------------------------------------------------------

    final_epochs = configuration[
        "best_epoch"
    ]

    if final_epochs < 1:
        raise ValueError(
            "Invalid best epoch value."
        )

    print()
    print("=" * 70)
    print("STARTING FINAL TRAINING")
    print("=" * 70)
    print()

    print("Final epochs:", final_epochs)
    print(
        "Batch size:",
        configuration["batch_size"],
    )

    print("Shuffle: False")

    history = model.fit(
        X_train,
        y_train,
        epochs=final_epochs,
        batch_size=configuration[
            "batch_size"
        ],
        shuffle=False,
        verbose=1,
    )

    # --------------------------------------------------------
    # Create directories
    # --------------------------------------------------------

    SAVED_MODELS_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    SCALER_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    FINAL_HISTORY_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Save final model
    # --------------------------------------------------------

    model_filename = (
        f"{stock_name}_"
        f"{model_name}_"
        f"FINAL_"
        f"seq{configuration['sequence_length']}_"
        f"units{configuration['units']}_"
        f"layers{configuration['layers']}_"
        f"lr{configuration['learning_rate']}_"
        f"batch{configuration['batch_size']}_"
        f"epochs{final_epochs}.keras"
    )

    model_path = (
        SAVED_MODELS_PATH
        / model_filename
    )

    model.save(model_path)

    # --------------------------------------------------------
    # Save final scaler
    # --------------------------------------------------------

    scaler_filename = (
        f"{stock_name}_"
        f"{model_name}_"
        f"FINAL_scaler_"
        f"seq{sequence_length}.pkl"
    )

    scaler_path = (
        SCALER_PATH
        / scaler_filename
    )

    joblib.dump(
        scaler,
        scaler_path,
    )

    # --------------------------------------------------------
    # Save final training history
    # --------------------------------------------------------

    history_df = pd.DataFrame(
        history.history
    )

    history_filename = (
        f"{stock_name}_"
        f"{model_name}_"
        f"FINAL_training_history.csv"
    )

    history_path = (
        FINAL_HISTORY_PATH
        / history_filename
    )

    history_df.to_csv(
        history_path,
        index=False,
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("FINAL MODEL TRAINING COMPLETED")
    print("=" * 70)
    print()

    print("Model saved to:")
    print(model_path)

    print()
    print("Scaler saved to:")
    print(scaler_path)

    print()
    print("Training history saved to:")
    print(history_path)

    print()
    print("Test sequences prepared:")
    print(X_test.shape)

    print()
    print(
        "IMPORTANT: Test targets were not used "
        "during final training."
    )

    print()
    print("=" * 70)

    return {
        "model": model,
        "scaler": scaler,
        "X_test": X_test,
        "y_test": y_test,
        "configuration": configuration,
        "model_path": model_path,
        "scaler_path": scaler_path,
        "history_path": history_path,
        "history_df": history_df,
    }


# ============================================================
# TEST RUN
# ============================================================

if __name__ == "__main__":

    STOCK_NAME = "TCS"

    # Train final LSTM
    train_final_model(
        stock_name=STOCK_NAME,
        model_name="LSTM",
    )

    # Train final GRU
    train_final_model(
        stock_name=STOCK_NAME,
        model_name="GRU",
    )

    print()
    print(
        "Final LSTM and GRU training completed successfully."
    )