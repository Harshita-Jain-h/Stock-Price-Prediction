"""
ARIMA model for stock price prediction.

ARIMA uses only the historical Close price.

ARIMA parameters:
    p = AutoRegressive order
    d = Differencing order
    q = Moving Average order

The model is configurable so that it can later be
used for hyperparameter tuning.
"""

import warnings

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


def build_arima_model(
    train_data,
    p=1,
    d=1,
    q=1
):
    """
    Create and fit an ARIMA model.

    Parameters
    ----------
    train_data : pandas.Series
        Historical Close prices used for training.

    p : int
        Autoregressive order.

    d : int
        Differencing order.

    q : int
        Moving average order.

    Returns
    -------
    fitted_model
        Fitted ARIMA model.
    """

    # Make sure the input is a pandas Series
    if not isinstance(train_data, pd.Series):
        train_data = pd.Series(train_data)

    # Convert values to numeric
    train_data = pd.to_numeric(
        train_data,
        errors="coerce"
    )

    # Remove missing values
    train_data = train_data.dropna()

    # Check that enough data is available
    if len(train_data) < 20:
        raise ValueError(
            "Not enough data to fit the ARIMA model."
        )

    # Suppress convergence warnings during model testing.
    # Later, tuning code will handle unsuccessful
    # configurations separately.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        model = ARIMA(
            train_data,
            order=(p, d, q)
        )

        fitted_model = model.fit()

    return fitted_model


def forecast_arima(
    fitted_model,
    steps
):
    """
    Generate future forecasts using a fitted ARIMA model.

    Parameters
    ----------
    fitted_model
        Previously fitted ARIMA model.

    steps : int
        Number of future observations to forecast.

    Returns
    -------
    pandas.Series
        Forecasted Close prices.
    """

    if steps <= 0:
        raise ValueError(
            "Forecast steps must be greater than zero."
        )

    forecast = fitted_model.forecast(
        steps=steps
    )

    return forecast


def evaluate_arima_order(
    train_data,
    validation_data,
    p,
    d,
    q
):
    """
    Fit an ARIMA configuration and calculate validation RMSE.

    This function will later be used for ARIMA
    hyperparameter tuning.

    Parameters
    ----------
    train_data : pandas.Series
        Training Close prices.

    validation_data : pandas.Series
        Validation Close prices.

    p, d, q : int
        ARIMA parameters.

    Returns
    -------
    float
        Validation RMSE.
    """

    from sklearn.metrics import mean_squared_error
    import numpy as np

    try:

        model = build_arima_model(
            train_data=train_data,
            p=p,
            d=d,
            q=q
        )

        forecast = forecast_arima(
            model,
            steps=len(validation_data)
        )

        actual = np.asarray(
            validation_data,
            dtype=float
        )

        predicted = np.asarray(
            forecast,
            dtype=float
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual,
                predicted
            )
        )

        return float(rmse)

    except Exception:

        # If a particular ARIMA configuration fails,
        # return infinity so that tuning can ignore it.
        return float("inf")


# -------------------------------------------------------------
# Test the ARIMA model when this file is executed directly
# -------------------------------------------------------------

if __name__ == "__main__":

    print()
    print("========================================")
    print("ARIMA MODEL TEST")
    print("========================================")
    print()

    # Create sample historical Close prices.
    #
    # This is ONLY a technical test of the ARIMA
    # implementation. It is NOT stock data and will
    # NOT be used in our project.
    sample_close = pd.Series(
        [
            100.0,
            101.0,
            102.0,
            101.5,
            103.0,
            104.0,
            103.5,
            105.0,
            106.0,
            107.0,
            106.5,
            108.0,
            109.0,
            110.0,
            109.5,
            111.0,
            112.0,
            113.0,
            112.5,
            114.0,
            115.0,
            116.0,
            115.5,
            117.0,
            118.0,
            119.0,
            118.5,
            120.0,
            121.0,
            122.0,
            121.5,
            123.0,
            124.0,
            125.0,
            124.5,
            126.0,
            127.0,
            128.0,
            127.5,
            129.0,
            130.0,
            131.0,
            130.5,
            132.0,
            133.0,
            134.0,
            133.5,
            135.0,
            136.0,
            137.0,
            138.0,
        ]
    )

    # Build ARIMA(1,1,1)
    model = build_arima_model(
        train_data=sample_close,
        p=1,
        d=1,
        q=1
    )

    print("ARIMA model created successfully!")
    print()
    print("Model configuration:")
    print("p =", 1)
    print("d =", 1)
    print("q =", 1)
    print()

    # Forecast the next 5 observations
    forecast = forecast_arima(
        model,
        steps=5
    )

    print("Next 5 forecast values:")
    print("----------------------------------------")
    print(forecast)
    print()

    print("ARIMA test completed successfully!")