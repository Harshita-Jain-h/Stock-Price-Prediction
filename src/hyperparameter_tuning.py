"""
Hyperparameter tuning for LSTM and GRU stock prediction models.

This module:

1. Loads train and validation data.
2. Builds leakage-safe sequences.
3. Tests selected hyperparameter combinations.
4. Uses validation loss for comparison.
5. Does NOT use the test dataset for tuning.
6. Uses chronological training with shuffle=False.
7. Uses EarlyStopping.
8. Saves all tuning results to CSV.
9. Identifies the best configuration.

Hyperparameters:

- sequence_length
- units
- layers
- batch_size
- learning_rate
- epochs

The test dataset remains untouched.
"""

from itertools import product
from pathlib import Path

import pandas as pd
from tensorflow.keras.callbacks import EarlyStopping

from models.lstm_model import build_lstm_model
from models.gru_model import build_gru_model

from src.config import (
    SEQUENCE_LENGTHS,
    UNITS,
    LAYERS,
    BATCH_SIZES,
    LEARNING_RATES,
    EPOCHS,
)

from src.sequence_builder import prepare_sequence_data


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "data" / "processed"

METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics"


# ============================================================
# DEFAULT TUNING SETTINGS
# ============================================================

DEFAULT_PATIENCE = 10


# ============================================================
# LOAD DATA
# ============================================================

def load_stock_splits(stock_name):
    """
    Load training and validation data for a stock.

    The test dataset is intentionally not loaded here because
    it must remain completely untouched during hyperparameter
    tuning.
    """

    train_path = (
        PROCESSED_PATH
        / f"{stock_name}_train.csv"
    )

    validation_path = (
        PROCESSED_PATH
        / f"{stock_name}_validation.csv"
    )

    if not train_path.exists():
        raise FileNotFoundError(
            f"Training file not found: {train_path}"
        )

    if not validation_path.exists():
        raise FileNotFoundError(
            f"Validation file not found: {validation_path}"
        )

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)

    return train_df, validation_df


# ============================================================
# GENERATE CONFIGURATIONS
# ============================================================

def generate_configurations(
    sequence_lengths=None,
    units_list=None,
    layers_list=None,
    batch_sizes=None,
    learning_rates=None,
    epochs_list=None,
):
    """
    Generate hyperparameter combinations.

    Lists can be supplied to control the size of the search.
    """

    if sequence_lengths is None:
        sequence_lengths = SEQUENCE_LENGTHS

    if units_list is None:
        units_list = UNITS

    if layers_list is None:
        layers_list = LAYERS

    if batch_sizes is None:
        batch_sizes = BATCH_SIZES

    if learning_rates is None:
        learning_rates = LEARNING_RATES

    if epochs_list is None:
        epochs_list = EPOCHS

    configurations = list(
        product(
            sequence_lengths,
            units_list,
            layers_list,
            batch_sizes,
            learning_rates,
            epochs_list,
        )
    )

    return configurations


# ============================================================
# BUILD MODEL
# ============================================================

def build_selected_model(
    model_name,
    input_shape,
    units,
    layers,
    learning_rate,
):
    """
    Build either an LSTM or GRU model.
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
# TUNE ONE MODEL
# ============================================================

def tune_model(
    stock_name,
    model_name,
    configurations,
    patience=DEFAULT_PATIENCE,
):
    """
    Run hyperparameter tuning for one stock and one model.

    Parameters
    ----------
    stock_name : str
        Stock being tested.

    model_name : str
        LSTM or GRU.

    configurations : list
        Hyperparameter configurations.

    patience : int
        Early stopping patience.

    Returns
    -------
    pandas.DataFrame
        Tuning results sorted by validation loss.
    """

    model_name = model_name.upper()

    if model_name not in ["LSTM", "GRU"]:
        raise ValueError(
            "model_name must be either 'LSTM' or 'GRU'."
        )

    train_df, validation_df = load_stock_splits(
        stock_name
    )

    results = []

    total_configurations = len(configurations)

    print()
    print("=" * 70)
    print("HYPERPARAMETER TUNING")
    print("=" * 70)
    print()

    print("Stock:", stock_name)
    print("Model:", model_name)
    print("Configurations:", total_configurations)

    print()
    print("Test data is NOT used during tuning.")

    # --------------------------------------------------------
    # Run every configuration
    # --------------------------------------------------------

    for index, configuration in enumerate(
        configurations,
        start=1,
    ):

        (
            sequence_length,
            units,
            layers,
            batch_size,
            learning_rate,
            epochs,
        ) = configuration

        print()
        print("-" * 70)
        print(
            f"Configuration {index}/{total_configurations}"
        )
        print("-" * 70)

        print(
            f"Sequence length : {sequence_length}"
        )

        print(
            f"Units           : {units}"
        )

        print(
            f"Layers          : {layers}"
        )

        print(
            f"Batch size      : {batch_size}"
        )

        print(
            f"Learning rate   : {learning_rate}"
        )

        print(
            f"Max epochs      : {epochs}"
        )

        # ----------------------------------------------------
        # Build validation-compatible sequence data
        # ----------------------------------------------------

        try:

            # We only need train and validation here.
            # A copy of validation is supplied as the test
            # argument because prepare_sequence_data expects
            # all three splits.
            #
            # The test data is NOT used for tuning or training.

            dummy_test_df = validation_df.copy()

            sequence_data = prepare_sequence_data(
                train_df=train_df,
                validation_df=validation_df,
                test_df=dummy_test_df,
                sequence_length=sequence_length,
            )

        except ValueError as error:

            print()
            print(
                "Configuration skipped:"
            )
            print(error)

            results.append(
                {
                    "stock": stock_name,
                    "model": model_name,
                    "sequence_length": sequence_length,
                    "units": units,
                    "layers": layers,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "epochs": epochs,
                    "best_epoch": None,
                    "best_val_loss": float("inf"),
                    "status": "FAILED",
                    "error": str(error),
                }
            )

            continue

        X_train = sequence_data["X_train"]
        y_train = sequence_data["y_train"]

        X_validation = sequence_data[
            "X_validation"
        ]

        y_validation = sequence_data[
            "y_validation"
        ]

        # ----------------------------------------------------
        # Input shape
        # ----------------------------------------------------

        input_shape = (
            X_train.shape[1],
            X_train.shape[2],
        )

        # ----------------------------------------------------
        # Build model
        # ----------------------------------------------------

        model = build_selected_model(
            model_name=model_name,
            input_shape=input_shape,
            units=units,
            layers=layers,
            learning_rate=learning_rate,
        )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=0,
        )

        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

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
            verbose=0,
        )

        history_df = pd.DataFrame(
            history.history
        )

        best_epoch = (
            history_df["val_loss"].idxmin()
            + 1
        )

        best_val_loss = (
            history_df["val_loss"].min()
        )

        # ----------------------------------------------------
        # Save result
        # ----------------------------------------------------

        results.append(
            {
                "stock": stock_name,
                "model": model_name,
                "sequence_length": sequence_length,
                "units": units,
                "layers": layers,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "epochs": epochs,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "status": "SUCCESS",
                "error": "",
            }
        )

        print()
        print(
            f"Best epoch: {best_epoch}"
        )

        print(
            f"Best validation loss: "
            f"{best_val_loss:.8f}"
        )

    # --------------------------------------------------------
    # Convert results to DataFrame
    # --------------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="best_val_loss",
        ascending=True,
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    METRICS_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_filename = (
        f"{stock_name}_"
        f"{model_name}_"
        f"hyperparameter_tuning.csv"
    )

    results_path = (
        METRICS_PATH
        / results_filename
    )

    results_df.to_csv(
        results_path,
        index=False,
    )

    # --------------------------------------------------------
    # Display best configuration
    # --------------------------------------------------------

    successful_results = results_df[
        results_df["status"] == "SUCCESS"
    ]

    print()
    print("=" * 70)
    print("TUNING COMPLETED")
    print("=" * 70)
    print()

    print("Results saved to:")
    print(results_path)

    if not successful_results.empty:

        best_result = successful_results.iloc[0]

        print()
        print("BEST CONFIGURATION")
        print("-" * 70)

        print(
            "Sequence length:",
            int(best_result["sequence_length"]),
        )

        print(
            "Units:",
            int(best_result["units"]),
        )

        print(
            "Layers:",
            int(best_result["layers"]),
        )

        print(
            "Batch size:",
            int(best_result["batch_size"]),
        )

        print(
            "Learning rate:",
            best_result["learning_rate"],
        )

        print(
            "Maximum epochs:",
            int(best_result["epochs"]),
        )

        print(
            "Best epoch:",
            int(best_result["best_epoch"]),
        )

        print(
            "Validation loss:",
            best_result["best_val_loss"],
        )

    else:

        print()
        print(
            "No successful configurations were found."
        )

    print()

    return results_df


# ============================================================
# TEST RUN
# ============================================================

if __name__ == "__main__":

    STOCK_NAME = "TCS"

    MODEL_NAME = "GRU"

    # --------------------------------------------------------
    # TEST SEARCH SPACE
    # --------------------------------------------------------
    #
    # We intentionally use a small search first to verify
    # that the complete tuning pipeline works.
    #
    # The full project search space is defined in config.py.
    # We will expand the search later.
    # --------------------------------------------------------

    test_configurations = generate_configurations(
        sequence_lengths=[60],
        units_list=[32, 64],
        layers_list=[1],
        batch_sizes=[32],
        learning_rates=[0.001],
        epochs_list=[20],
    )

    print()
    print(
        "Number of test configurations:",
        len(test_configurations),
    )

    results = tune_model(
        stock_name=STOCK_NAME,
        model_name=MODEL_NAME,
        configurations=test_configurations,
        patience=5,
    )

    print()
    print("Hyperparameter tuning test completed.")