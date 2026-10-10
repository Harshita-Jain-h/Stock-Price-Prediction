"""
Final project verification.

This module checks whether all important models,
predictions, evaluation files, and visualizations
have been generated successfully.

No model training is performed here.
"""


from pathlib import Path

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SAVED_MODELS_PATH = (
    PROJECT_ROOT
    / "saved_models"
)

FINAL_MODELS_PATH = (
    SAVED_MODELS_PATH
    / "final"
)

DEEP_LEARNING_MODELS_PATH = (
    SAVED_MODELS_PATH
    / "deep_learning"
)

SCALERS_PATH = (
    SAVED_MODELS_PATH
    / "scalers"
)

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


# ============================================================
# VERIFICATION RESULT STORAGE
# ============================================================

passed_checks = []

failed_checks = []


# ============================================================
# CHECK FUNCTION
# ============================================================

def check_file(
    file_path,
    description
):
    """
    Check whether a file exists.
    """

    if file_path.exists():

        print(
            f"[PASS] {description}"
        )

        print(
            f"       {file_path}"
        )

        passed_checks.append(
            description
        )

        return True

    print(
        f"[FAIL] {description}"
    )

    print(
        f"       Missing: {file_path}"
    )

    failed_checks.append(
        description
    )

    return False


# ============================================================
# CHECK DIRECTORY
# ============================================================

def check_directory(
    directory_path,
    description
):
    """
    Check whether a directory exists.
    """

    if directory_path.exists():

        print(
            f"[PASS] {description}"
        )

        print(
            f"       {directory_path}"
        )

        passed_checks.append(
            description
        )

        return True

    print(
        f"[FAIL] {description}"
    )

    print(
        f"       Missing: {directory_path}"
    )

    failed_checks.append(
        description
    )

    return False


# ============================================================
# VERIFY FINAL MODELS
# ============================================================

def verify_final_models():

    print()
    print("=" * 70)
    print("1. FINAL MODEL VERIFICATION")
    print("=" * 70)

    # --------------------------------------------------------
    # ARIMA FINAL MODEL
    # --------------------------------------------------------

    check_file(
        FINAL_MODELS_PATH
        / "TCS_ARIMA_FINAL_p2_d1_q1.pkl",
        "Final ARIMA model"
    )

    # --------------------------------------------------------
    # LSTM FINAL MODEL
    # --------------------------------------------------------

    lstm_models = list(
        FINAL_MODELS_PATH.glob(
            "TCS_LSTM_FINAL_*.keras"
        )
    )

    if not lstm_models:

        lstm_models = list(
            FINAL_MODELS_PATH.glob(
                "*LSTM*FINAL*.keras"
            )
        )

    if lstm_models:

        print(
            "[PASS] Final LSTM model"
        )

        print(
            f"       {lstm_models[0]}"
        )

        passed_checks.append(
            "Final LSTM model"
        )

    else:

        print(
            "[FAIL] Final LSTM model"
        )

        failed_checks.append(
            "Final LSTM model"
        )

    # --------------------------------------------------------
    # GRU FINAL MODEL
    # --------------------------------------------------------

    gru_models = list(
        FINAL_MODELS_PATH.glob(
            "TCS_GRU_FINAL_*.keras"
        )
    )

    if not gru_models:

        gru_models = list(
            FINAL_MODELS_PATH.glob(
                "*GRU*FINAL*.keras"
            )
        )

    if gru_models:

        print(
            "[PASS] Final GRU model"
        )

        print(
            f"       {gru_models[0]}"
        )

        passed_checks.append(
            "Final GRU model"
        )

    else:

        print(
            "[FAIL] Final GRU model"
        )

        failed_checks.append(
            "Final GRU model"
        )
        

# ============================================================
# VERIFY SCALERS
# ============================================================

def verify_scalers():

    print()
    print("=" * 70)
    print("2. FINAL SCALER VERIFICATION")
    print("=" * 70)

    check_file(
        SCALERS_PATH
        / "TCS_LSTM_FINAL_scaler_seq60.pkl",
        "Final LSTM scaler"
    )

    check_file(
        SCALERS_PATH
        / "TCS_GRU_FINAL_scaler_seq60.pkl",
        "Final GRU scaler"
    )


# ============================================================
# VERIFY TEST PREDICTIONS
# ============================================================

def verify_test_predictions():

    print()
    print("=" * 70)
    print("3. TEST PREDICTION VERIFICATION")
    print("=" * 70)

    prediction_file = (
        PREDICTIONS_PATH
        / "TCS_test_predictions.csv"
    )

    if not check_file(
        prediction_file,
        "Test prediction file"
    ):
        return

    try:

        df = pd.read_csv(
            prediction_file
        )

        required_columns = [
            "Date",
            "Actual_Close",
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

            print(
                "[FAIL] Test prediction columns"
            )

            print(
                f"       Missing: {missing_columns}"
            )

            failed_checks.append(
                "Test prediction columns"
            )

        else:

            print(
                "[PASS] Test prediction columns"
            )

            print(
                f"       Rows: {len(df)}"
            )

            passed_checks.append(
                "Test prediction columns"
            )

    except Exception as error:

        print(
            "[FAIL] Test prediction file could not be read"
        )

        print(
            f"       Error: {error}"
        )

        failed_checks.append(
            "Test prediction file readability"
        )


# ============================================================
# VERIFY EVALUATION
# ============================================================

def verify_evaluation():

    print()
    print("=" * 70)
    print("4. MODEL EVALUATION VERIFICATION")
    print("=" * 70)

    evaluation_file = (
        METRICS_PATH
        / "TCS_model_evaluation.csv"
    )

    if not check_file(
        evaluation_file,
        "Model evaluation file"
    ):
        return

    try:

        df = pd.read_csv(
            evaluation_file
        )

        print()

        print(
            "Evaluation results:"
        )

        print()

        print(
            df.to_string(
                index=False
            )
        )

        required_columns = [
            "Model",
            "RMSE",
            "MAE",
            "MAPE",
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:

            print()

            print(
                "[FAIL] Evaluation columns"
            )

            print(
                f"       Missing: {missing_columns}"
            )

            failed_checks.append(
                "Evaluation columns"
            )

        else:

            print()

            print(
                "[PASS] Evaluation columns"
            )

            passed_checks.append(
                "Evaluation columns"
            )

    except Exception as error:

        print(
            "[FAIL] Evaluation file could not be read"
        )

        print(
            f"       Error: {error}"
        )

        failed_checks.append(
            "Evaluation file readability"
        )


# ============================================================
# VERIFY FUTURE PREDICTIONS
# ============================================================

def verify_future_predictions():

    print()
    print("=" * 70)
    print("5. FUTURE PREDICTION VERIFICATION")
    print("=" * 70)

    prediction_files = [
        "TCS_future_1_day.csv",
        "TCS_future_7_days.csv",
        "TCS_future_15_days.csv",
        "TCS_future_30_days.csv",
    ]

    for filename in prediction_files:

        file_path = (
            PREDICTIONS_PATH
            / filename
        )

        if not check_file(
            file_path,
            filename
        ):
            continue

        try:

            df = pd.read_csv(
                file_path
            )

            print(
                f"       Rows: {len(df)}"
            )

        except Exception as error:

            print(
                f"       Could not read file: {error}"
            )


# ============================================================
# VERIFY METRIC VISUALIZATIONS
# ============================================================

def verify_evaluation_plots():

    print()
    print("=" * 70)
    print("6. EVALUATION GRAPH VERIFICATION")
    print("=" * 70)

    plot_files = [
        "TCS_actual_vs_lstm.png",
        "TCS_actual_vs_gru.png",
        "TCS_actual_vs_arima.png",
        "TCS_rmse_comparison.png",
        "TCS_mae_comparison.png",
        "TCS_mape_comparison.png",
    ]

    for filename in plot_files:

        check_file(
            PLOTS_PATH / filename,
            filename
        )


# ============================================================
# VERIFY FUTURE PREDICTION GRAPHS
# ============================================================

def verify_future_plots():

    print()
    print("=" * 70)
    print("7. FUTURE PREDICTION GRAPH VERIFICATION")
    print("=" * 70)

    plot_files = [
        "TCS_future_1_day.png",
        "TCS_future_7_days.png",
        "TCS_future_15_days.png",
        "TCS_future_30_days.png",
    ]

    for filename in plot_files:

        check_file(
            PLOTS_PATH / filename,
            filename
        )


# ============================================================
# VERIFY TRAINING HISTORY
# ============================================================

def verify_training_history():

    print()
    print("=" * 70)
    print("8. TRAINING HISTORY VERIFICATION")
    print("=" * 70)

    history_files = [
        "TCS_LSTM_FINAL_training_history.csv",
        "TCS_GRU_FINAL_training_history.csv",
        "TCS_LSTM_training_history.csv",
        "TCS_GRU_training_history.csv",
    ]

    for filename in history_files:

        check_file(
            METRICS_PATH / filename,
            filename
        )


# ============================================================
# VERIFY HYPERPARAMETER RESULTS
# ============================================================

def verify_hyperparameter_results():

    print()
    print("=" * 70)
    print("9. HYPERPARAMETER TUNING VERIFICATION")
    print("=" * 70)

    tuning_files = [
        "TCS_LSTM_hyperparameter_tuning.csv",
        "TCS_GRU_hyperparameter_tuning.csv",
        "TCS_ARIMA_hyperparameter_tuning.csv",
    ]

    for filename in tuning_files:

        check_file(
            METRICS_PATH / filename,
            filename
        )


# ============================================================
# FINAL SUMMARY
# ============================================================

def print_final_summary():

    print()
    print("=" * 70)
    print("FINAL PROJECT VERIFICATION SUMMARY")
    print("=" * 70)

    print()

    print(
        f"Passed checks : {len(passed_checks)}"
    )

    print(
        f"Failed checks : {len(failed_checks)}"
    )

    print()

    if failed_checks:

        print(
            "Items requiring attention:"
        )

        for item in failed_checks:

            print(
                f"  - {item}"
            )

        print()

        print(
            "PROJECT VERIFICATION STATUS: "
            "INCOMPLETE"
        )

    else:

        print(
            "All required project outputs "
            "were found successfully."
        )

        print()

        print(
            "PROJECT VERIFICATION STATUS: "
            "SUCCESS"
        )

    print()

    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 70)

    print(
        "STOCK PRICE PREDICTION"
    )

    print(
        "FINAL PROJECT VERIFICATION"
    )

    print("=" * 70)

    verify_final_models()

    verify_scalers()

    verify_test_predictions()

    verify_evaluation()

    verify_future_predictions()

    verify_evaluation_plots()

    verify_future_plots()

    verify_training_history()

    verify_hyperparameter_results()

    print_final_summary()