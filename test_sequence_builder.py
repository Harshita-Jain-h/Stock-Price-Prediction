"""
Test the context-aware sequence-building pipeline.
"""

from pathlib import Path

import pandas as pd

from src.sequence_builder import (
    prepare_sequence_data,
    save_scaler,
)


# =============================================================
# Paths
# =============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = (
    PROJECT_ROOT / "data" / "processed"
)


# =============================================================
# Stock to test
# =============================================================

STOCK_NAME = "TCS"

SEQUENCE_LENGTH = 60


# =============================================================
# Load processed data
# =============================================================

train_path = (
    PROCESSED_PATH
    / f"{STOCK_NAME}_train.csv"
)

validation_path = (
    PROCESSED_PATH
    / f"{STOCK_NAME}_validation.csv"
)

test_path = (
    PROCESSED_PATH
    / f"{STOCK_NAME}_test.csv"
)


train_df = pd.read_csv(
    train_path
)

validation_df = pd.read_csv(
    validation_path
)

test_df = pd.read_csv(
    test_path
)


# =============================================================
# Prepare sequences
# =============================================================

sequence_data = prepare_sequence_data(
    train_df=train_df,
    validation_df=validation_df,
    test_df=test_df,
    sequence_length=SEQUENCE_LENGTH
)


# =============================================================
# Display results
# =============================================================

print()
print("========================================")
print("SEQUENCE PIPELINE TEST")
print("========================================")
print()

print("Stock:", STOCK_NAME)
print("Sequence length:", SEQUENCE_LENGTH)
print()

print("Training data:")
print("X_train shape:", sequence_data["X_train"].shape)
print("y_train shape:", sequence_data["y_train"].shape)
print()

print("Validation data:")
print(
    "X_validation shape:",
    sequence_data["X_validation"].shape
)

print(
    "y_validation shape:",
    sequence_data["y_validation"].shape
)

print()

print("Test data:")
print(
    "X_test shape:",
    sequence_data["X_test"].shape
)

print(
    "y_test shape:",
    sequence_data["y_test"].shape
)

print()

print(
    "Features:",
    sequence_data["features"]
)

print(
    "Target:",
    sequence_data["target"]
)

print()

# =============================================================
# Save scaler
# =============================================================

scaler_path = save_scaler(
    scaler=sequence_data["scaler"],
    stock_name=STOCK_NAME,
    sequence_length=SEQUENCE_LENGTH
)

print(
    "Scaler saved to:",
    scaler_path
)

print()

print("========================================")
print("SEQUENCE PIPELINE TEST COMPLETED")
print("========================================")