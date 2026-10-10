"""
LSTM model for stock price prediction.

Input features:
    Open, High, Low, Close, Volume

Target:
    Close

The model is configurable so that it can later be used
for hyperparameter tuning.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam


def build_lstm_model(
    input_shape,
    units=64,
    layers=1,
    learning_rate=0.001,
    dropout_rate=0.2
):
    """
    Build and compile an LSTM model.

    Parameters
    ----------
    input_shape : tuple
        Shape of input data.

        Example:
            (60, 5)

        60 = sequence length
        5  = number of features

    units : int
        Number of LSTM units.

    layers : int
        Number of LSTM layers.

    learning_rate : float
        Learning rate for Adam optimizer.

    dropout_rate : float
        Dropout rate used to reduce overfitting.

    Returns
    -------
    model
        Compiled Keras LSTM model.
    """

    # Create Sequential model
    model = Sequential()

    # ---------------------------------------------------------
    # One LSTM layer
    # ---------------------------------------------------------
    if layers == 1:

        model.add(
            LSTM(
                units=units,
                input_shape=input_shape,
                return_sequences=False
            )
        )

        model.add(
            Dropout(dropout_rate)
        )

    # ---------------------------------------------------------
    # Multiple LSTM layers
    # ---------------------------------------------------------
    else:

        # First LSTM layer must return sequences
        model.add(
            LSTM(
                units=units,
                input_shape=input_shape,
                return_sequences=True
            )
        )

        model.add(
            Dropout(dropout_rate)
        )

        # Add remaining LSTM layers
        for layer_number in range(1, layers):

            # Final LSTM layer returns one output
            if layer_number == layers - 1:
                return_sequences = False
            else:
                return_sequences = True

            model.add(
                LSTM(
                    units=units,
                    return_sequences=return_sequences
                )
            )

            model.add(
                Dropout(dropout_rate)
            )

    # ---------------------------------------------------------
    # Output layer
    # ---------------------------------------------------------

    # We predict one value:
    # the next closing price.
    model.add(
        Dense(1)
    )

    # ---------------------------------------------------------
    # Optimizer
    # ---------------------------------------------------------

    optimizer = Adam(
        learning_rate=learning_rate
    )

    # ---------------------------------------------------------
    # Compile model
    # ---------------------------------------------------------

    model.compile(
        optimizer=optimizer,
        loss="mse",
        metrics=["mae"]
    )

    return model


# -------------------------------------------------------------
# Test the model when this file is executed directly
# -------------------------------------------------------------

if __name__ == "__main__":

    # Example configuration
    sequence_length = 60
    number_of_features = 5

    input_shape = (
        sequence_length,
        number_of_features
    )

    # Build example LSTM
    model = build_lstm_model(
        input_shape=input_shape,
        units=64,
        layers=1,
        learning_rate=0.001
    )

    print()
    print("========================================")
    print("LSTM MODEL CREATED SUCCESSFULLY")
    print("========================================")
    print()

    print("Input shape:", input_shape)
    print("LSTM units:", 64)
    print("LSTM layers:", 1)
    print("Learning rate:", 0.001)
    print()

    print("Model Summary:")
    print("----------------------------------------")

    model.summary()