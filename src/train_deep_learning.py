"""
Training pipeline for LSTM and GRU stock price prediction models.

This module:

1. Loads processed train/validation/test data.
2. Builds leakage-safe sequences.
3. Trains either an LSTM or GRU model.
4. Uses chronological training with shuffle=False.
5. Uses EarlyStopping based on validation loss.
6. Restores the best model weights.
7. Saves the trained model.
8. Saves training history as CSV.

The test dataset is prepared here for pipeline completeness,
but it is NOT used during training.

Test data will be used later for final evaluation.
"""

from pathlib import Path

import pandas as pd
from tensorflow.keras.callbacks import EarlyStopping

from models.lstm_model import build_lstm_model
from models.gru_model import build_gru_model

from src.sequence_builder import (
    prepare_sequence_data,
    save_scaler,
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "data" / "processed"

SAVED_MODELS_PATH = PROJECT_ROOT / "saved_models" / "deep_learning"

METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics"


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_deep_learning_model(
    stock_name,
    model_name,
    sequence_length=60,
    units=64,
    layers=1,
    learning_rate=0.001,
    batch_size=32,
    epochs=50,
    patience=10,
):
    """
    Train an LSTM or GRU model.

    Parameters
    ----------
    stock_name : str
        Stock name used in processed CSV filenames.

    model_name : str
        Either "LSTM" or "GRU".

    sequence_length : int
        Number of previous trading days used as input.

    units : int
        Number of units in each recurrent layer.

    layers : int
        Number of LSTM/GRU layers.

    learning_rate : float
        Adam optimizer learning rate.

    batch_size : int
        Number of samples processed in one batch.

    epochs : int
        Maximum number of training epochs.

    patience : int
        Number of epochs to wait for improvement in validation loss.

    Returns
    -------
    dict
        Contains trained model, history, scaler and metadata.
    """

    model_name = model_name.upper()

    if model_name not in ["LSTM", "GRU"]:
        raise ValueError(
            "model_name must be either 'LSTM' or 'GRU'."
        )

    # --------------------------------------------------------
    # Load processed data
    # --------------------------------------------------------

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

    if not train_path.exists():
        raise FileNotFoundError(
            f"Training file not found: {train_path}"
        )

    if not validation_path.exists():
        raise FileNotFoundError(
            f"Validation file not found: {validation_path}"
        )

    if not test_path.exists():
        raise FileNotFoundError(
            f"Test file not found: {test_path}"
        )

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)
    test_df = pd.read_csv(test_path)

    print()
    print("=" * 60)
    print("LOADING DATA")
    print("=" * 60)
    print()

    print("Stock:", stock_name)
    print("Model:", model_name)

    print()
    print("Training rows:", len(train_df))
    print("Validation rows:", len(validation_df))
    print("Test rows:", len(test_df))

    # --------------------------------------------------------
    # Prepare sequences
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("BUILDING SEQUENCES")
    print("=" * 60)
    print()

    sequence_data = prepare_sequence_data(
        train_df=train_df,
        validation_df=validation_df,
        test_df=test_df,
        sequence_length=sequence_length,
    )

    X_train = sequence_data["X_train"]
    y_train = sequence_data["y_train"]

    X_validation = sequence_data["X_validation"]
    y_validation = sequence_data["y_validation"]

    X_test = sequence_data["X_test"]
    y_test = sequence_data["y_test"]

    scaler = sequence_data["scaler"]

    print("Sequence length:", sequence_length)

    print()
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print()
    print("X_validation:", X_validation.shape)
    print("y_validation:", y_validation.shape)

    print()
    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)

    # --------------------------------------------------------
    # Determine input shape
    # --------------------------------------------------------

    input_shape = (
        X_train.shape[1],
        X_train.shape[2],
    )

    print()
    print("Input shape:", input_shape)

    # --------------------------------------------------------
    # Build selected model
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("BUILDING MODEL")
    print("=" * 60)
    print()

    if model_name == "LSTM":

        model = build_lstm_model(
            input_shape=input_shape,
            units=units,
            layers=layers,
            learning_rate=learning_rate,
        )

    else:

        model = build_gru_model(
            input_shape=input_shape,
            units=units,
            layers=layers,
            learning_rate=learning_rate,
        )

    print("Model:", model_name)
    print("Units:", units)
    print("Layers:", layers)
    print("Learning rate:", learning_rate)

    # --------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
        verbose=1,
    )

    # --------------------------------------------------------
    # Train model
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)
    print()

    print("Maximum epochs:", epochs)
    print("Batch size:", batch_size)
    print("Early stopping patience:", patience)
    print("Shuffle: False")
    print()

    history = model.fit(
        X_train,
        y_train,
        validation_data=(
            X_validation,
            y_validation,
        ),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        callbacks=[early_stopping],
        verbose=1,
    )

    # --------------------------------------------------------
    # Create output directories
    # --------------------------------------------------------

    SAVED_MODELS_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    METRICS_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    model_filename = (
        f"{stock_name}_"
        f"{model_name}_"
        f"seq{sequence_length}_"
        f"units{units}_"
        f"layers{layers}_"
        f"lr{learning_rate}_"
        f"batch{batch_size}_"
        f"epochs{epochs}.keras"
    )

    model_path = (
        SAVED_MODELS_PATH
        / model_filename
    )

    model.save(model_path)

    # --------------------------------------------------------
    # Save scaler
    # --------------------------------------------------------

    scaler_path = save_scaler(
        scaler=scaler,
        stock_name=stock_name,
        sequence_length=sequence_length,
    )

    # --------------------------------------------------------
    # Save training history
    # --------------------------------------------------------

    history_df = pd.DataFrame(
        history.history
    )

    history_filename = (
        f"{stock_name}_"
        f"{model_name}_"
        f"seq{sequence_length}_"
        f"units{units}_"
        f"layers{layers}_"
        f"lr{learning_rate}_"
        f"batch{batch_size}_"
        f"epochs{epochs}_history.csv"
    )

    history_path = (
        METRICS_PATH
        / history_filename
    )

    history_df.to_csv(
        history_path,
        index=False,
    )

    # --------------------------------------------------------
    # Training summary
    # --------------------------------------------------------

    best_epoch = (
        history_df["val_loss"].idxmin() + 1
    )

    best_val_loss = (
        history_df["val_loss"].min()
    )

    print()
    print("=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)
    print()

    print("Stock:", stock_name)
    print("Model:", model_name)

    print()
    print("Best epoch:", best_epoch)
    print("Best validation loss:", best_val_loss)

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
    print("=" * 60)

    return {
        "model": model,
        "history": history,
        "history_df": history_df,
        "scaler": scaler,
        "X_test": X_test,
        "y_test": y_test,
        "model_path": model_path,
        "scaler_path": scaler_path,
        "history_path": history_path,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
    }


# ============================================================
# TEST RUN
# ============================================================

if __name__ == "__main__":

    STOCK_NAME = "TCS"

    MODEL_NAME = "GRU"

    result = train_deep_learning_model(
        stock_name=STOCK_NAME,
        model_name=MODEL_NAME,
        sequence_length=60,
        units=64,
        layers=1,
        learning_rate=0.001,
        batch_size=32,
        epochs=50,
        patience=10,
    )

    print()
    print("Training pipeline test completed successfully.")