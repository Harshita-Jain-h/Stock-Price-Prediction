"""
Sequence building and scaling utilities for LSTM and GRU models.

This module:

1. Fits the scaler ONLY on training data.
2. Uses the same scaler for validation and test data.
3. Creates training sequences.
4. Creates validation sequences using previous training
   observations as historical context.
5. Creates test sequences using previous training/validation
   observations as historical context.
6. Prevents future-data leakage.
7. Saves and loads scalers.

Features:
    Open, High, Low, Close, Volume

Target:
    Close
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import MinMaxScaler

from src.config import (
    DEEP_LEARNING_FEATURES,
    TARGET_COLUMN,
)


# =============================================================
# Project paths
# =============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SCALER_PATH = (
    PROJECT_ROOT
    / "saved_models"
    / "scalers"
)


# =============================================================
# Validation
# =============================================================

def validate_features(df):
    """
    Check that all required deep-learning features
    are present in the dataframe.
    """

    missing_columns = [
        column
        for column in DEEP_LEARNING_FEATURES
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required features: {missing_columns}"
        )


# =============================================================
# Scaler
# =============================================================

def create_scaler():
    """
    Create a MinMaxScaler.

    Values are scaled to the range 0 to 1.
    """

    return MinMaxScaler(
        feature_range=(0, 1)
    )


def fit_scaler(train_df):
    """
    Fit the scaler ONLY using training data.

    This is important because using validation or test
    information while fitting the scaler would cause
    data leakage.
    """

    validate_features(train_df)

    scaler = create_scaler()

    scaler.fit(
        train_df[DEEP_LEARNING_FEATURES]
    )

    return scaler


def transform_data(df, scaler):
    """
    Transform data using an already-fitted scaler.
    """

    validate_features(df)

    return scaler.transform(
        df[DEEP_LEARNING_FEATURES]
    )


# =============================================================
# Sequence creation
# =============================================================

def create_sequences(
    scaled_data,
    sequence_length,
    target_index
):
    """
    Create sequences from a single continuous dataset.

    Parameters
    ----------
    scaled_data : numpy.ndarray
        Scaled feature data.

    sequence_length : int
        Number of previous observations used as input.

    target_index : int
        Index of the target column.

    Returns
    -------
    X : numpy.ndarray
        Input sequences.

    y : numpy.ndarray
        Target values.
    """

    X = []
    y = []

    if len(scaled_data) <= sequence_length:
        raise ValueError(
            f"Not enough observations ({len(scaled_data)}) "
            f"for sequence length {sequence_length}."
        )

    for i in range(
        sequence_length,
        len(scaled_data)
    ):

        sequence = scaled_data[
            i - sequence_length:i
        ]

        target = scaled_data[
            i,
            target_index
        ]

        X.append(sequence)
        y.append(target)

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32)
    )


# =============================================================
# Context-aware sequence creation
# =============================================================

def create_split_sequences(
    target_scaled,
    context_scaled,
    sequence_length,
    target_index
):
    """
    Create sequences for a validation or test split.

    Parameters
    ----------
    target_scaled : numpy.ndarray
        Scaled observations belonging to the target split.

    context_scaled : numpy.ndarray
        Historical observations immediately before the
        target split.

    sequence_length : int
        Number of previous observations required for each
        sequence.

    target_index : int
        Index of the target column.

    Returns
    -------
    X : numpy.ndarray
        Input sequences.

    y : numpy.ndarray
        Target values.

    Explanation
    -----------
    For the first target observation, the sequence can use
    the final `sequence_length` observations from the
    preceding historical context.

    For later target observations, the sequence gradually
    includes observations from the target split itself.

    No future target observation is used.
    """

    if len(target_scaled) == 0:
        raise ValueError(
            "Target split is empty."
        )

    if len(context_scaled) < sequence_length:
        raise ValueError(
            "Not enough historical context for the "
            f"sequence length {sequence_length}."
        )

    # Combine historical context with the target split.
    combined = np.concatenate(
        [
            context_scaled,
            target_scaled
        ],
        axis=0
    )

    context_length = len(context_scaled)

    X = []
    y = []

    # Each target belongs only to target_scaled.
    for target_position in range(
        len(target_scaled)
    ):

        combined_target_index = (
            context_length + target_position
        )

        sequence_start = (
            combined_target_index
            - sequence_length
        )

        sequence_end = combined_target_index

        sequence = combined[
            sequence_start:sequence_end
        ]

        target = combined[
            combined_target_index,
            target_index
        ]

        if len(sequence) != sequence_length:
            raise ValueError(
                "Incorrect sequence length created."
            )

        X.append(sequence)
        y.append(target)

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32)
    )


# =============================================================
# Complete sequence preparation
# =============================================================

def prepare_sequence_data(
    train_df,
    validation_df,
    test_df,
    sequence_length=60
):
    """
    Prepare training, validation, and test sequences.

    Scaling rules
    -------------
    The scaler is fitted ONLY on training data.

    Sequence rules
    --------------
    Training:
        Uses only training observations.

    Validation:
        Uses the end of training as historical context.

    Test:
        Uses the end of training + validation as historical
        context.

    This preserves chronological order and avoids future
    information leakage.
    """

    # ---------------------------------------------------------
    # Validate input data
    # ---------------------------------------------------------

    validate_features(train_df)
    validate_features(validation_df)
    validate_features(test_df)

    # ---------------------------------------------------------
    # Fit scaler ONLY on training data
    # ---------------------------------------------------------

    scaler = fit_scaler(
        train_df
    )

    # ---------------------------------------------------------
    # Transform all splits using the training scaler
    # ---------------------------------------------------------

    train_scaled = transform_data(
        train_df,
        scaler
    )

    validation_scaled = transform_data(
        validation_df,
        scaler
    )

    test_scaled = transform_data(
        test_df,
        scaler
    )

    # ---------------------------------------------------------
    # Identify target column
    # ---------------------------------------------------------

    target_index = (
        DEEP_LEARNING_FEATURES.index(
            TARGET_COLUMN
        )
    )

    # ---------------------------------------------------------
    # Training sequences
    # ---------------------------------------------------------

    X_train, y_train = create_sequences(
        scaled_data=train_scaled,
        sequence_length=sequence_length,
        target_index=target_index
    )

    # ---------------------------------------------------------
    # Validation context
    #
    # Use the last sequence_length observations from
    # training data as historical context.
    # ---------------------------------------------------------

    validation_context = train_scaled[
        -sequence_length:
    ]

    X_validation, y_validation = (
        create_split_sequences(
            target_scaled=validation_scaled,
            context_scaled=validation_context,
            sequence_length=sequence_length,
            target_index=target_index
        )
    )

    # ---------------------------------------------------------
    # Test context
    #
    # Test sequences can use historical observations from
    # training + validation, but never future test values.
    # ---------------------------------------------------------

    test_context_source = np.concatenate(
        [
            train_scaled,
            validation_scaled
        ],
        axis=0
    )

    test_context = test_context_source[
        -sequence_length:
    ]

    X_test, y_test = create_split_sequences(
        target_scaled=test_scaled,
        context_scaled=test_context,
        sequence_length=sequence_length,
        target_index=target_index
    )

    return {
        "X_train": X_train,
        "y_train": y_train,

        "X_validation": X_validation,
        "y_validation": y_validation,

        "X_test": X_test,
        "y_test": y_test,

        "scaler": scaler,

        "sequence_length": sequence_length,

        "features": DEEP_LEARNING_FEATURES,

        "target": TARGET_COLUMN,

        "target_index": target_index,
    }


# =============================================================
# Scaler persistence
# =============================================================

def save_scaler(
    scaler,
    stock_name,
    sequence_length
):
    """
    Save a fitted scaler to disk.
    """

    SCALER_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    file_path = (
        SCALER_PATH
        / f"{stock_name}_scaler_{sequence_length}.pkl"
    )

    joblib.dump(
        scaler,
        file_path
    )

    return file_path


def load_scaler(
    stock_name,
    sequence_length
):
    """
    Load a previously saved scaler.
    """

    file_path = (
        SCALER_PATH
        / f"{stock_name}_scaler_{sequence_length}.pkl"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"Scaler not found: {file_path}"
        )

    return joblib.load(
        file_path
    )