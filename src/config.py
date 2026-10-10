"""
Central configuration for the Stock Price Prediction project.

This file contains:
- Supported markets
- Supported stocks
- Historical period options
- Prediction period options
"""

# ============================================================
# MARKET CONFIGURATION
# ============================================================

MARKETS = {
    "Indian Market": {
        "TCS": "TCS.NS",
        "Infosys": "INFY.NS",
        "Reliance Industries": "RELIANCE.NS",
        "HDFC Bank": "HDFCBANK.NS",
        "ICICI Bank": "ICICIBANK.NS",
    },

    "US Market": {
        "Apple": "AAPL",
        "Microsoft": "MSFT",
        "Alphabet (Google)": "GOOGL",
        "Amazon": "AMZN",
        "NVIDIA": "NVDA",
    },
}


# ============================================================
# HISTORICAL PERIOD OPTIONS
# ============================================================

HISTORICAL_PERIODS = [
    "1 Year",
    "2 Years",
    "3 Years",
    "5 Years",
    "10 Years",
    "Custom",
]


# ============================================================
# FUTURE PREDICTION PERIOD OPTIONS
# ============================================================

PREDICTION_PERIODS = {
    "1 Day": 1,
    "7 Days": 7,
    "15 Days": 15,
    "30 Days": 30,
}


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODELS = [
    "LSTM",
    "GRU",
    "ARIMA",
]


# ============================================================
# MODEL INPUT FEATURES
# ============================================================

DEEP_LEARNING_FEATURES = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
]

ARIMA_FEATURE = "Close"

TARGET_COLUMN = "Close"


# ============================================================
# LSTM / GRU HYPERPARAMETER OPTIONS
# ============================================================

SEQUENCE_LENGTHS = [30, 60, 90]

UNITS = [32, 64, 128]

LAYERS = [1, 2]

BATCH_SIZES = [16, 32, 64]

LEARNING_RATES = [0.001, 0.0005]

EPOCHS = [20, 50, 100]


# ============================================================
# ARIMA HYPERPARAMETER OPTIONS
# ============================================================

ARIMA_P_VALUES = [0, 1, 2]

ARIMA_D_VALUES = [0, 1]

ARIMA_Q_VALUES = [0, 1, 2]


# ============================================================
# EVALUATION METRICS
# ============================================================

EVALUATION_METRICS = [
    "RMSE",
    "MAE",
    "MAPE",
]


# ============================================================
# DATA SOURCE OPTIONS
# ============================================================

DATA_SOURCES = [
    "Fixed Dataset",
    "Dynamic Data",
]