from pathlib import Path
import sys
from datetime import date, timedelta

import pandas as pd
import streamlit as st
import plotly.express as px


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# PROJECT IMPORTS
# ============================================================

from src.dashboard import (
    load_stock_data_for_dashboard,
    load_test_predictions,
    create_prediction_chart,
    calculate_prediction_errors,
    create_error_chart,
    load_evaluation_results,
    load_future_predictions,
    create_future_prediction_chart,
    load_training_history,
    create_training_loss_chart,
)


# ============================================================
# PATHS
# ============================================================

OUTPUTS_PATH = PROJECT_ROOT / "outputs"
PREDICTIONS_PATH = OUTPUTS_PATH / "predictions"
METRICS_PATH = OUTPUTS_PATH / "metrics"
PLOTS_PATH = OUTPUTS_PATH / "plots"


# ============================================================
# STOCK CONFIGURATION
# ============================================================

STOCKS = {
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


HISTORICAL_PERIODS = [
    "1 Year",
    "2 Years",
    "3 Years",
    "5 Years",
    "10 Years",
    "Custom",
]


MODELS = [
    "LSTM",
    "GRU",
    "ARIMA",
]


PREDICTION_PERIODS = {
    "1 Day": 1,
    "7 Days": 7,
    "15 Days": 15,
    "30 Days": 30,
}


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Stock Price Prediction System",
    page_icon="📈",
    layout="wide",
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def stock_name_to_filename(stock_name):
    """
    Convert display stock name into the filename used
    by the project datasets and output files.
    """

    filename = stock_name.replace(" (Google)", "_Google")
    filename = filename.replace(" ", "_")

    return filename


def get_market_key(market_display_name):
    """
    Convert dashboard market name into the internal market name.
    """

    if market_display_name == "Indian Market":
        return "india"

    if market_display_name == "US Market":
        return "us"

    return None


def validate_stock_market(market_display_name, stock_name):
    """
    Make sure that the selected stock belongs to the selected market.
    """

    if market_display_name not in STOCKS:
        return False

    return stock_name in STOCKS[market_display_name]


def get_prediction_file(stock_name, model_name):
    """
    Return the expected test prediction file.
    """

    filename = stock_name_to_filename(stock_name)

    return (
        PREDICTIONS_PATH
        / f"{filename}_{model_name}_test_predictions.csv"
    )


def get_future_prediction_file(stock_name, model_name, prediction_days):
    """
    Return the expected future prediction file.
    """

    filename = stock_name_to_filename(stock_name)

    return (
        PREDICTIONS_PATH
        / f"{filename}_{model_name}_future_{prediction_days}_days.csv"
    )


def get_evaluation_file(stock_name):
    """
    Return the expected evaluation file.
    """

    filename = stock_name_to_filename(stock_name)

    return METRICS_PATH / f"{filename}_evaluation.csv"


def get_plot_file(stock_name, model_name):
    """
    Return the expected actual-vs-prediction plot.
    """

    filename = stock_name_to_filename(stock_name)

    return PLOTS_PATH / f"{filename}_actual_vs_{model_name.lower()}.png"


def display_dataframe(df):
    """
    Display dataframe using an integer width.

    This avoids the:
    TypeError: 'str' object cannot be interpreted as an integer
    error caused by width='stretch' in the installed Streamlit version.
    """

    if df is None or df.empty:
        st.info("No data available.")
        return

    st.dataframe(
        df,
        use_container_width=True,
        height=450,
    )


def format_date_for_display(value):
    """
    Safely convert dates into YYYY-MM-DD strings.
    """

    if value is None:
        return ""

    try:
        return pd.to_datetime(value).strftime("%Y-%m-%d")
    except Exception:
        return str(value)


# ============================================================
# TITLE
# ============================================================

st.title("📈 Stock Price Prediction System")

st.write(
    """
    A machine learning based stock price prediction system using
    LSTM, GRU and ARIMA models.
    """
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("⚙️ Configuration")


# ------------------------------------------------------------
# DATA SOURCE
# ------------------------------------------------------------

data_source = st.sidebar.selectbox(
    "Data Source",
    [
        "Select Data Source",
        "Fixed Dataset",
        "Dynamic Data",
    ],
)


# ------------------------------------------------------------
# MARKET
# ------------------------------------------------------------

market = st.sidebar.selectbox(
    "Market",
    [
        "Select Market",
        "Indian Market",
        "US Market",
    ],
)


# ------------------------------------------------------------
# STOCK
# ------------------------------------------------------------

if market in STOCKS:
    available_stocks = list(STOCKS[market].keys())

    stock = st.sidebar.selectbox(
        "Stock",
        [
            "Select Stock",
            *available_stocks,
        ],
    )
else:
    stock = st.sidebar.selectbox(
        "Stock",
        [
            "Select Stock",
        ],
        disabled=True,
    )


# ------------------------------------------------------------
# HISTORICAL PERIOD
# ------------------------------------------------------------

historical_period = st.sidebar.selectbox(
    "Historical Period",
    [
        "Select Historical Period",
        *HISTORICAL_PERIODS,
    ],
)


# ------------------------------------------------------------
# CUSTOM DATES
# ------------------------------------------------------------

custom_start_date = None
custom_end_date = None

if historical_period == "Custom":

    st.sidebar.subheader("Custom Date Range")

    custom_start_date = st.sidebar.date_input(
        "Start Date",
        value=date.today() - timedelta(days=365),
    )

    custom_end_date = st.sidebar.date_input(
        "End Date",
        value=date.today(),
    )


# ------------------------------------------------------------
# MODEL
# ------------------------------------------------------------

model = st.sidebar.selectbox(
    "Model",
    [
        "Select Model",
        *MODELS,
    ],
)


# ------------------------------------------------------------
# PREDICTION PERIOD
# ------------------------------------------------------------

prediction_period = st.sidebar.selectbox(
    "Prediction Period",
    [
        "Select Prediction Period",
        *PREDICTION_PERIODS.keys(),
    ],
)


# ------------------------------------------------------------
# LOAD DATA BUTTON
# ------------------------------------------------------------

load_data_clicked = st.sidebar.button(
    "Load Data"
)


# ============================================================
# LOAD DATA
# ============================================================

if load_data_clicked:

    # --------------------------------------------------------
    # Validate Data Source
    # --------------------------------------------------------

    if data_source == "Select Data Source":
        st.sidebar.error(
            "Please select a Data Source."
        )

    # --------------------------------------------------------
    # Validate Market
    # --------------------------------------------------------

    elif market == "Select Market":
        st.sidebar.error(
            "Please select a Market."
        )

    # --------------------------------------------------------
    # Validate Stock
    # --------------------------------------------------------

    elif stock == "Select Stock":
        st.sidebar.error(
            "Please select a Stock."
        )

    # --------------------------------------------------------
    # Validate Stock/Market Combination
    # --------------------------------------------------------

    elif not validate_stock_market(market, stock):
        st.sidebar.error(
            "The selected stock does not belong to the selected market. "
            "Please select the stock again."
        )

    # --------------------------------------------------------
    # Validate Historical Period
    # --------------------------------------------------------

    elif historical_period == "Select Historical Period":
        st.sidebar.error(
            "Please select a Historical Period."
        )

    # --------------------------------------------------------
    # Validate Custom Dates
    # --------------------------------------------------------

    elif historical_period == "Custom" and (
        custom_start_date is None
        or custom_end_date is None
    ):
        st.sidebar.error(
            "Please select both custom start and end dates."
        )

    elif historical_period == "Custom" and (
        custom_start_date >= custom_end_date
    ):
        st.sidebar.error(
            "Custom Start Date must be before Custom End Date."
        )

    elif historical_period == "Custom" and (
        custom_end_date > date.today()
    ):
        st.sidebar.error(
            "Custom End Date cannot be in the future."
        )

    # --------------------------------------------------------
    # Validate Model
    # --------------------------------------------------------

    elif model == "Select Model":
        st.sidebar.error(
            "Please select a Model."
        )

    # --------------------------------------------------------
    # Validate Prediction Period
    # --------------------------------------------------------

    elif prediction_period == "Select Prediction Period":
        st.sidebar.error(
            "Please select a Prediction Period."
        )

    # --------------------------------------------------------
    # Everything Valid
    # --------------------------------------------------------

    else:

        market_key = get_market_key(market)

        # Save the selected configuration.
        st.session_state["configuration"] = {
            "data_source": data_source,
            "market": market_key,
            "market_display": market,
            "stock": stock,
            "ticker": STOCKS[market][stock],
            "historical_period": historical_period,
            "custom_start_date": custom_start_date,
            "custom_end_date": custom_end_date,
            "model": model,
            "prediction_period": prediction_period,
            "prediction_days": PREDICTION_PERIODS[
                prediction_period
            ],
        }

        st.sidebar.success(
            "Configuration loaded successfully."
        )


# ============================================================
# CHECK WHETHER CONFIGURATION EXISTS
# ============================================================

configuration = st.session_state.get(
    "configuration",
    None,
)


if configuration is None:

    st.info(
        """
        👈 Please select your configuration from the sidebar
        and click **Load Data**.
        """
    )

    st.stop()


# ============================================================
# GET CONFIGURATION VALUES
# ============================================================

data_source = configuration["data_source"]
market_key = configuration["market"]
market_display = configuration["market_display"]
stock = configuration["stock"]
ticker = configuration["ticker"]
historical_period = configuration["historical_period"]
custom_start_date = configuration["custom_start_date"]
custom_end_date = configuration["custom_end_date"]
model = configuration["model"]
prediction_period = configuration["prediction_period"]
prediction_days = configuration["prediction_days"]


# ============================================================
# FINAL SAFETY VALIDATION
# ============================================================

if not validate_stock_market(
    market_display,
    stock,
):
    st.error(
        """
        Invalid stock/market configuration detected.

        Please select the correct market and stock from the sidebar
        and click **Load Data** again.
        """
    )

    st.stop()


# ============================================================
# LOAD HISTORICAL DATA
# ============================================================

historical_data = None
historical_error = None


try:

    historical_data = load_stock_data_for_dashboard(
        data_source=data_source,
        market=market_key,
        stock_name=stock,
        historical_period=historical_period,
        custom_start_date=custom_start_date,
        custom_end_date=custom_end_date,
    )

except Exception as error:

    historical_error = str(error)


# ============================================================
# TABS
# ============================================================

tab_configuration, tab_historical, tab_prediction, tab_evaluation = st.tabs(
    [
        "⚙️ Configuration",
        "📊 Historical Data",
        "🔮 Prediction",
        "📈 Evaluation",
    ]
)


# ============================================================
# CONFIGURATION TAB
# ============================================================

with tab_configuration:

    st.header("Selected Configuration")

    configuration_table = pd.DataFrame(
        {
            "Parameter": [
                "Data Source",
                "Market",
                "Stock",
                "Ticker",
                "Historical Period",
                "Model",
                "Prediction Period",
                "Prediction Days",
            ],
            "Selected Value": [
                data_source,
                market_display,
                stock,
                ticker,
                historical_period,
                model,
                prediction_period,
                prediction_days,
            ],
        }
    )

    display_dataframe(configuration_table)

    st.subheader("Data Source Information")

    if data_source == "Fixed Dataset":

        st.info(
            """
            **Fixed Dataset**

            Historical data is loaded from the locally stored CSV
            files inside `data/raw/`.

            Internet access is not required for the historical
            dataset after the data has been downloaded.
            """
        )

    else:

        st.info(
            """
            **Dynamic Data**

            Historical data is retrieved dynamically using Yahoo
            Finance through `yfinance`.

            Internet access is required.
            """
        )

    st.subheader("Selected Stock")

    st.write(
        f"**{stock}** ({ticker})"
    )

    if historical_error:

        st.error(
            f"Historical data could not be loaded:\n\n"
            f"{historical_error}"
        )


# ============================================================
# HISTORICAL DATA TAB
# ============================================================

with tab_historical:

    st.header("Historical Data")

    if historical_error:

        st.error(
            f"Historical data could not be loaded:\n\n"
            f"{historical_error}"
        )

        st.info(
            "Historical data is not available for the selected configuration."
        )

    elif historical_data is None or historical_data.empty:

        st.warning(
            "Historical data is not available for the selected configuration."
        )

    else:

        st.success(
            f"Historical data loaded successfully for {stock}."
        )

        # ----------------------------------------------------
        # Basic information
        # ----------------------------------------------------

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Rows",
                len(historical_data),
            )

        with col2:
            st.metric(
                "Columns",
                len(historical_data.columns),
            )

        with col3:
            if "Date" in historical_data.columns:
                first_date = format_date_for_display(
                    historical_data["Date"].min()
                )
            else:
                first_date = "N/A"

            st.metric(
                "Start Date",
                first_date,
            )

        with col4:
            if "Date" in historical_data.columns:
                last_date = format_date_for_display(
                    historical_data["Date"].max()
                )
            else:
                last_date = "N/A"

            st.metric(
                "End Date",
                last_date,
            )

        # ----------------------------------------------------
        # Price chart
        # ----------------------------------------------------

        st.subheader(
            f"{stock} Historical Closing Price"
        )

        if "Date" in historical_data.columns and "Close" in historical_data.columns:

            chart_data = historical_data.copy()

            chart_data["Date"] = pd.to_datetime(
                chart_data["Date"]
            )

            fig = px.line(
                chart_data,
                x="Date",
                y="Close",
                title=f"{stock} Closing Price",
            )

            fig.update_layout(
                xaxis_title="Date",
                yaxis_title="Closing Price",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        # ----------------------------------------------------
        # Historical table
        # ----------------------------------------------------

        st.subheader("Historical Data Table")

        display_dataframe(
            historical_data.tail(100)
        )


# ============================================================
# PREDICTION TAB
# ============================================================

with tab_prediction:

    st.header("Prediction")

    filename = stock_name_to_filename(stock)

    # --------------------------------------------------------
    # Test Prediction Results
    # --------------------------------------------------------

    st.subheader(
        "Test Prediction Results"
    )

    test_prediction_file = get_prediction_file(
        stock,
        model,
    )

    if not test_prediction_file.exists():

        st.warning(
            f"Test prediction file was not found:\n\n"
            f"{test_prediction_file}"
        )

        st.info(
            "Run the batch prediction generation step first."
        )

    else:

        try:

            test_predictions = pd.read_csv(
                test_prediction_file
            )

            if test_predictions.empty:

                st.warning(
                    "The test prediction file is empty."
                )

            else:

                st.success(
                    f"Test predictions loaded for {stock} using {model}."
                )

                display_dataframe(
                    test_predictions.tail(100)
                )

                # ------------------------------------------------
                # Prediction chart
                # ------------------------------------------------

                try:

                    prediction_fig = create_prediction_chart(
                        test_predictions,
                        model,
                        stock,
                    )

                    if prediction_fig is not None:

                        st.plotly_chart(
                            prediction_fig,
                            use_container_width=True,
                        )

                except Exception as chart_error:

                    st.warning(
                        f"Prediction chart could not be created: "
                        f"{chart_error}"
                    )

                # ------------------------------------------------
                # Error chart
                # ------------------------------------------------

                try:

                    error_data = calculate_prediction_errors(
                        test_predictions,
                        model,
                    )

                    if error_data is not None and not error_data.empty:

                        st.subheader(
                            "Prediction Errors"
                        )

                        display_dataframe(
                            error_data.tail(100)
                        )

                        error_fig = create_error_chart(
                            error_data,
                            stock,
                            model,
                        )

                        if error_fig is not None:

                            st.plotly_chart(
                                error_fig,
                                use_container_width=True,
                            )

                except Exception as error_chart_error:

                    st.warning(
                        f"Prediction error chart could not be created: "
                        f"{error_chart_error}"
                    )

        except Exception as error:

            st.error(
                f"Test prediction results could not be loaded: "
                f"{error}"
            )

    # --------------------------------------------------------
    # Future Prediction
    # --------------------------------------------------------

    st.subheader(
        f"Future Prediction — {prediction_period}"
    )

    future_prediction_file = get_future_prediction_file(
        stock,
        model,
        prediction_days,
    )

    if not future_prediction_file.exists():

        st.warning(
            f"Future prediction file was not found:\n\n"
            f"{future_prediction_file}"
        )

        st.info(
            "Run the batch prediction generation step first."
        )

    else:

        try:

            future_predictions = pd.read_csv(
                future_prediction_file
            )

            if future_predictions.empty:

                st.warning(
                    "The future prediction file is empty."
                )

            else:

                st.success(
                    f"{prediction_days}-day future prediction loaded."
                )

                display_dataframe(
                    future_predictions
                )

                try:

                    future_fig = create_future_prediction_chart(
                        future_predictions,
                        stock,
                    )

                    if future_fig is not None:

                        st.plotly_chart(
                            future_fig,
                            use_container_width=True,
                        )

                except Exception as future_chart_error:

                    st.warning(
                        f"Future prediction chart could not be created: "
                        f"{future_chart_error}"
                    )

        except Exception as error:

            st.error(
                f"Future prediction results could not be loaded: "
                f"{error}"
            )


# ============================================================
# EVALUATION TAB
# ============================================================

with tab_evaluation:

    st.header("Model Evaluation")

    evaluation_file = get_evaluation_file(
        stock
    )

    # --------------------------------------------------------
    # Evaluation Results
    # --------------------------------------------------------

    if not evaluation_file.exists():

        st.warning(
            f"Evaluation file was not found:\n\n"
            f"{evaluation_file}"
        )

        st.info(
            "Run the batch evaluation step first."
        )

    else:

        try:

            evaluation_results = pd.read_csv(
                evaluation_file
            )

            if evaluation_results.empty:

                st.warning(
                    "The evaluation file is empty."
                )

            else:

                st.subheader(
                    f"Evaluation Metrics — {stock}"
                )

                display_dataframe(
                    evaluation_results
                )

                # ------------------------------------------------
                # Metrics charts
                # ------------------------------------------------

                metric_columns = [
                    "RMSE",
                    "MAE",
                    "MAPE",
                ]

                available_metric_columns = [
                    column
                    for column in metric_columns
                    if column in evaluation_results.columns
                ]

                model_column = None

                for possible_column in [
                    "Model",
                    "model",
                    "Model Name",
                    "model_name",
                ]:

                    if possible_column in evaluation_results.columns:

                        model_column = possible_column
                        break

                if (
                    model_column is not None
                    and available_metric_columns
                ):

                    st.subheader(
                        "Metric Comparison"
                    )

                    for metric in available_metric_columns:

                        fig = px.bar(
                            evaluation_results,
                            x=model_column,
                            y=metric,
                            title=f"{metric} Comparison",
                        )

                        fig.update_layout(
                            xaxis_title="Model",
                            yaxis_title=metric,
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True,
                        )

        except Exception as error:

            st.error(
                f"Evaluation results could not be loaded: "
                f"{error}"
            )

    # ========================================================
    # TRAINING HISTORY
    # ========================================================

    st.subheader(
        "Deep Learning Training and Validation Loss"
    )

    if model in ["LSTM", "GRU"]:

        try:

            training_history = load_training_history(
                stock,
                model,
            )

            if (
                training_history is None
                or training_history.empty
            ):

                st.info(
                    f"No training history is available for "
                    f"{stock} {model}."
                )

            else:

                # --------------------------------------------
                # Training history table
                # --------------------------------------------

                display_dataframe(
                    training_history
                )

                # --------------------------------------------
                # Training loss chart
                # --------------------------------------------

                try:

                    loss_fig = create_training_loss_chart(
                        training_history,
                        model,
                    )

                    if loss_fig is not None:

                        st.plotly_chart(
                            loss_fig,
                            use_container_width=True,
                        )

                except Exception as loss_error:

                    st.warning(
                        f"Training loss chart could not be created: "
                        f"{loss_error}"
                    )

        except Exception as error:

            st.warning(
                f"Training history could not be loaded: "
                f"{error}"
            )

    else:

        # ----------------------------------------------------
        # ARIMA
        # ----------------------------------------------------

        st.info(
            """
            ARIMA does not use neural-network epochs.

            Therefore, a training/validation loss graph is not
            displayed for ARIMA.
            """
        )


# ============================================================
# FOOTER
# ============================================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "Stock Price Prediction System"
)

st.sidebar.caption(
    "LSTM • GRU • ARIMA"
)