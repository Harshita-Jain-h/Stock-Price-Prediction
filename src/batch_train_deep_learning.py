"""
Batch Deep Learning Training
=============================

Trains LSTM and GRU models for all predefined stocks.

Markets:
    India:
        - TCS
        - Infosys
        - Reliance Industries
        - HDFC Bank
        - ICICI Bank

    US:
        - Apple
        - Microsoft
        - Alphabet (Google)
        - Amazon
        - NVIDIA

The script:
    1. Loads processed training and validation data.
    2. Scales the data using only training data.
    3. Creates time-series sequences.
    4. Builds LSTM and GRU models.
    5. Trains chronologically without shuffling.
    6. Uses EarlyStopping.
    7. Saves trained models.
    8. Saves scalers.
    9. Saves training histories.
   10. Prints a final training summary.

Test data is NOT used during training.
"""

from pathlib import Path
import sys
import traceback

import joblib
import pandas as pd

from tensorflow.keras.callbacks import EarlyStopping


# =====================================================================
# PROJECT PATH
# =====================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =====================================================================
# PROJECT IMPORTS
# =====================================================================

from src.sequence_builder import create_sequences

from models.lstm_model import build_lstm_model
from models.gru_model import build_gru_model


# =====================================================================
# PREDEFINED STOCKS
# =====================================================================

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


# =====================================================================
# PATHS
# =====================================================================

PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
)

SAVED_MODELS_PATH = (
    PROJECT_ROOT / "saved_models" / "batch"
)

SCALERS_PATH = (
    PROJECT_ROOT / "saved_models" / "scalers"
)

METRICS_PATH = (
    PROJECT_ROOT / "outputs" / "metrics"
)


# =====================================================================
# TRAINING CONFIGURATION
# =====================================================================

SEQUENCE_LENGTH = 60

UNITS = 64

LAYERS = 1

BATCH_SIZE = 32

LEARNING_RATE = 0.001

EPOCHS = 50

PATIENCE = 10


# =====================================================================
# CREATE REQUIRED DIRECTORIES
# =====================================================================

SAVED_MODELS_PATH.mkdir(
    parents=True,
    exist_ok=True,
)

SCALERS_PATH.mkdir(
    parents=True,
    exist_ok=True,
)

METRICS_PATH.mkdir(
    parents=True,
    exist_ok=True,
)


# =====================================================================
# STOCK NAME → FILE NAME
# =====================================================================

def stock_name_to_filename(stock_name):
    """
    Convert display stock name into the filename prefix
    used by the processed datasets.

    Examples:
        TCS
            -> TCS

        Reliance Industries
            -> Reliance_Industries

        HDFC Bank
            -> HDFC_Bank

        Alphabet (Google)
            -> Alphabet_Google
    """

    filename = stock_name.replace(
        " (Google)",
        "_Google",
    )

    filename = filename.replace(
        " ",
        "_",
    )

    return filename


# =====================================================================
# LOAD TRAINING DATA
# =====================================================================

def load_training_data(stock_name):
    """
    Load the processed training dataset.
    """

    filename = stock_name_to_filename(
        stock_name
    )

    train_file = (
        PROCESSED_DATA_PATH
        / f"{filename}_train.csv"
    )

    if not train_file.exists():

        raise FileNotFoundError(
            f"Training file not found:\n"
            f"{train_file}"
        )

    df = pd.read_csv(
        train_file
    )

    if "Date" in df.columns:

        df["Date"] = pd.to_datetime(
            df["Date"]
        )

    return df


# =====================================================================
# LOAD VALIDATION DATA
# =====================================================================

def load_validation_data(stock_name):
    """
    Load the processed validation dataset.
    """

    filename = stock_name_to_filename(
        stock_name
    )

    validation_file = (
        PROCESSED_DATA_PATH
        / f"{filename}_validation.csv"
    )

    if not validation_file.exists():

        raise FileNotFoundError(
            f"Validation file not found:\n"
            f"{validation_file}"
        )

    df = pd.read_csv(
        validation_file
    )

    if "Date" in df.columns:

        df["Date"] = pd.to_datetime(
            df["Date"]
        )

    return df


# =====================================================================
# PREPARE DATA
# =====================================================================

def prepare_data(
    train_df,
    validation_df,
):
    """
    Prepare scaled sequences for LSTM and GRU.

    Features:
        Open
        High
        Low
        Close
        Volume

    Target:
        Close

    The scaler is fitted ONLY on training data.
    """

    features = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    target = "Close"

    # ---------------------------------------------------------------
    # Import scaler
    # ---------------------------------------------------------------

    from sklearn.preprocessing import MinMaxScaler

    scaler = MinMaxScaler()

    # ---------------------------------------------------------------
    # Extract training values
    # ---------------------------------------------------------------

    train_values = train_df[
        features
    ].values

    # ---------------------------------------------------------------
    # Fit scaler ONLY on training data
    # ---------------------------------------------------------------

    scaler.fit(
        train_values
    )

    scaled_train = scaler.transform(
        train_values
    )

    # ---------------------------------------------------------------
    # Extract validation values
    # ---------------------------------------------------------------

    validation_values = validation_df[
        features
    ].values

    scaled_validation = scaler.transform(
        validation_values
    )

    # ---------------------------------------------------------------
    # Find target index
    # ---------------------------------------------------------------

    target_index = features.index(
        target
    )

    # ---------------------------------------------------------------
    # Create training sequences
    #
    # IMPORTANT:
    # The existing project function signature is:
    #
    # create_sequences(
    #     scaled_data,
    #     sequence_length,
    #     target_index
    # )
    # ---------------------------------------------------------------

    X_train, y_train = create_sequences(
        scaled_train,
        SEQUENCE_LENGTH,
        target_index,
    )

    # ---------------------------------------------------------------
    # Add training context before validation data.
    #
    # This allows validation sequences to use historical observations
    # immediately before the validation period.
    # ---------------------------------------------------------------

    context = train_df[
        features
    ].tail(
        SEQUENCE_LENGTH
    )

    combined_validation = pd.concat(
        [
            context,
            validation_df[features],
        ],
        ignore_index=True,
    )

    scaled_combined_validation = (
        scaler.transform(
            combined_validation.values
        )
    )

    # ---------------------------------------------------------------
    # Create validation sequences
    # ---------------------------------------------------------------

    X_validation_all, y_validation_all = (
        create_sequences(
            scaled_combined_validation,
            SEQUENCE_LENGTH,
            target_index,
        )
    )

    # ---------------------------------------------------------------
    # The first sequence_length observations are historical context.
    # Keep only sequences corresponding to validation observations.
    # ---------------------------------------------------------------

    X_validation = X_validation_all[
        -len(validation_df):
    ]

    y_validation = y_validation_all[
        -len(validation_df):
    ]

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        scaler,
    )


# =====================================================================
# SAVE TRAINING HISTORY
# =====================================================================

def save_training_history(
    history,
    stock_name,
    model_name,
):
    """
    Save Keras training history as CSV.
    """

    filename = stock_name_to_filename(
        stock_name
    )

    output_file = (
        METRICS_PATH
        / f"{filename}_{model_name}"
        f"_batch_training_history.csv"
    )

    history_df = pd.DataFrame(
        history.history
    )

    history_df.to_csv(
        output_file,
        index=False,
    )

    return output_file


# =====================================================================
# TRAIN LSTM
# =====================================================================

def train_lstm(
    stock_name,
    X_train,
    y_train,
    X_validation,
    y_validation,
):
    """
    Build and train an LSTM model.
    """

    print()
    print("-" * 70)
    print(
        f"Training LSTM: {stock_name}"
    )
    print("-" * 70)

    model = build_lstm_model(
        input_shape=(
            X_train.shape[1],
            X_train.shape[2],
        ),
        units=UNITS,
        layers=LAYERS,
        learning_rate=LEARNING_RATE,
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(
            X_validation,
            y_validation,
        ),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=False,
        callbacks=[
            early_stopping
        ],
        verbose=1,
    )

    filename = stock_name_to_filename(
        stock_name
    )

    model_file = (
        SAVED_MODELS_PATH
        / f"{filename}_LSTM"
        f"_seq{SEQUENCE_LENGTH}"
        f"_units{UNITS}"
        f"_layers{LAYERS}"
        f"_lr{LEARNING_RATE}"
        f"_batch{BATCH_SIZE}.keras"
    )

    model.save(
        model_file
    )

    history_file = save_training_history(
        history,
        stock_name,
        "LSTM",
    )

    return (
        model_file,
        history_file,
    )


# =====================================================================
# TRAIN GRU
# =====================================================================

def train_gru(
    stock_name,
    X_train,
    y_train,
    X_validation,
    y_validation,
):
    """
    Build and train a GRU model.
    """

    print()
    print("-" * 70)
    print(
        f"Training GRU: {stock_name}"
    )
    print("-" * 70)

    model = build_gru_model(
        input_shape=(
            X_train.shape[1],
            X_train.shape[2],
        ),
        units=UNITS,
        layers=LAYERS,
        learning_rate=LEARNING_RATE,
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(
            X_validation,
            y_validation,
        ),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=False,
        callbacks=[
            early_stopping
        ],
        verbose=1,
    )

    filename = stock_name_to_filename(
        stock_name
    )

    model_file = (
        SAVED_MODELS_PATH
        / f"{filename}_GRU"
        f"_seq{SEQUENCE_LENGTH}"
        f"_units{UNITS}"
        f"_layers{LAYERS}"
        f"_lr{LEARNING_RATE}"
        f"_batch{BATCH_SIZE}.keras"
    )

    model.save(
        model_file
    )

    history_file = save_training_history(
        history,
        stock_name,
        "GRU",
    )

    return (
        model_file,
        history_file,
    )


# =====================================================================
# TRAIN ONE STOCK
# =====================================================================

def train_stock(
    market,
    stock_name,
):
    """
    Train LSTM and GRU for one stock.
    """

    print()
    print("=" * 70)
    print(
        f"MARKET : {market.upper()}"
    )
    print(
        f"STOCK  : {stock_name}"
    )
    print("=" * 70)

    # ---------------------------------------------------------------
    # Load data
    # ---------------------------------------------------------------

    train_df = load_training_data(
        stock_name
    )

    validation_df = load_validation_data(
        stock_name
    )

    print(
        f"Training rows   : {len(train_df)}"
    )

    print(
        f"Validation rows : {len(validation_df)}"
    )

    # ---------------------------------------------------------------
    # Prepare sequences
    # ---------------------------------------------------------------

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        scaler,
    ) = prepare_data(
        train_df,
        validation_df,
    )

    print(
        f"X_train shape      : "
        f"{X_train.shape}"
    )

    print(
        f"y_train shape      : "
        f"{y_train.shape}"
    )

    print(
        f"X_validation shape : "
        f"{X_validation.shape}"
    )

    print(
        f"y_validation shape : "
        f"{y_validation.shape}"
    )

    # ---------------------------------------------------------------
    # Save scaler
    # ---------------------------------------------------------------

    filename = stock_name_to_filename(
        stock_name
    )

    scaler_file = (
        SCALERS_PATH
        / f"{filename}_batch_scaler"
        f"_seq{SEQUENCE_LENGTH}.pkl"
    )

    joblib.dump(
        scaler,
        scaler_file,
    )

    print(
        f"Scaler saved: {scaler_file}"
    )

    # ---------------------------------------------------------------
    # Train LSTM
    # ---------------------------------------------------------------

    (
        lstm_model_file,
        lstm_history_file,
    ) = train_lstm(
        stock_name,
        X_train,
        y_train,
        X_validation,
        y_validation,
    )

    print(
        f"LSTM model saved: "
        f"{lstm_model_file}"
    )

    print(
        f"LSTM history saved: "
        f"{lstm_history_file}"
    )

    # ---------------------------------------------------------------
    # Train GRU
    # ---------------------------------------------------------------

    (
        gru_model_file,
        gru_history_file,
    ) = train_gru(
        stock_name,
        X_train,
        y_train,
        X_validation,
        y_validation,
    )

    print(
        f"GRU model saved: "
        f"{gru_model_file}"
    )

    print(
        f"GRU history saved: "
        f"{gru_history_file}"
    )

    return True


# =====================================================================
# MAIN
# =====================================================================

def main():
    """
    Train LSTM and GRU for all predefined stocks.
    """

    print()
    print("=" * 70)
    print("BATCH LSTM + GRU TRAINING")
    print("=" * 70)

    print(
        f"Sequence length : {SEQUENCE_LENGTH}"
    )

    print(
        f"Units           : {UNITS}"
    )

    print(
        f"Layers          : {LAYERS}"
    )

    print(
        f"Batch size      : {BATCH_SIZE}"
    )

    print(
        f"Learning rate   : {LEARNING_RATE}"
    )

    print(
        f"Maximum epochs  : {EPOCHS}"
    )

    print(
        f"Early stopping patience : "
        f"{PATIENCE}"
    )

    print("=" * 70)

    successful = []

    failed = []

    # ---------------------------------------------------------------
    # Loop through all markets and stocks
    # ---------------------------------------------------------------

    for market, stocks in STOCKS.items():

        for stock_name in stocks.keys():

            try:

                train_stock(
                    market,
                    stock_name,
                )

                successful.append(
                    f"{market}: {stock_name}"
                )

                print()
                print(
                    f"[SUCCESS] "
                    f"{market}: "
                    f"{stock_name}"
                )

            except Exception as error:

                failed.append(
                    (
                        market,
                        stock_name,
                        str(error),
                    )
                )

                print()
                print(
                    f"[FAILED] "
                    f"{market}: "
                    f"{stock_name}"
                )

                print(
                    f"Error: {error}"
                )

                print()
                print(
                    "Full traceback:"
                )

                traceback.print_exc()

    # ---------------------------------------------------------------
    # Final summary
    # ---------------------------------------------------------------

    print()
    print("=" * 70)
    print("BATCH TRAINING SUMMARY")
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

    # ---------------------------------------------------------------
    # Successful
    # ---------------------------------------------------------------

    if successful:

        print()
        print("Successful:")

        for stock in successful:

            print(
                f"  [PASS] {stock}"
            )

    # ---------------------------------------------------------------
    # Failed
    # ---------------------------------------------------------------

    if failed:

        print()
        print("Failed:")

        for (
            market,
            stock,
            error,
        ) in failed:

            print(
                f"  [FAIL] "
                f"{market}: "
                f"{stock}"
            )

            print(
                f"         {error}"
            )

    print()

    # ---------------------------------------------------------------
    # Final status
    # ---------------------------------------------------------------

    if not failed:

        print(
            "ALL 10 STOCKS COMPLETED "
            "LSTM + GRU TRAINING "
            "SUCCESSFULLY."
        )

    else:

        print(
            "BATCH TRAINING COMPLETED "
            "WITH SOME FAILURES."
        )


# =====================================================================
# PROGRAM ENTRY POINT
# =====================================================================

if __name__ == "__main__":
    main()