"""
GRU model for stock price prediction.

Input features:
    Open, High, Low, Close, Volume

Target:
    Close

The model is configurable so that it can later be used
for hyperparameter tuning.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.optimizers import Adam


def build_gru_model(
    input_shape,
    units=64,
    layers=1,
    learning_rate=0.001,
    dropout_rate=0.2
):
    """
    Build and compile a GRU model.

    Parameters
    ----------
    input_shape : tuple
        Shape of input data.

        Example:
            (60, 5)

        60 = sequence length
        5  = number of features

    units : int
        Number of GRU units.

    layers : int
        Number of GRU layers.

    learning_rate : float
        Learning rate for Adam optimizer.

    dropout_rate : float
        Dropout rate used to reduce overfitting.

    Returns
    -------
    model
        Compiled Keras GRU model.
    """

    # Create Sequential model
    model = Sequential()

    # ---------------------------------------------------------
    # One GRU layer
    # ---------------------------------------------------------
    if layers == 1:

        model.add(
            GRU(
                units=units,
                input_shape=input_shape,
                return_sequences=False
            )
        )

        model.add(
            Dropout(dropout_rate)
        )

    # ---------------------------------------------------------
    # Multiple GRU layers
    # ---------------------------------------------------------
    else:

        # First GRU layer must return sequences
        model.add(
            GRU(
                units=units,
                input_shape=input_shape,
                return_sequences=True
            )
        )

        model.add(
            Dropout(dropout_rate)
        )

        # Add remaining GRU layers
        for layer_number in range(1, layers):

            # Final GRU layer returns one output
            if layer_number == layers - 1:
                return_sequences = False
            else:
                return_sequences = True

            model.add(
                GRU(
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

    # One output = predicted Close price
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

    # Build example GRU
    model = build_gru_model(
        input_shape=input_shape,
        units=64,
        layers=1,
        learning_rate=0.001
    )

    print()
    print("========================================")
    print("GRU MODEL CREATED SUCCESSFULLY")
    print("========================================")
    print()

    print("Input shape:", input_shape)
    print("GRU units:", 64)
    print("GRU layers:", 1)
    print("Learning rate:", 0.001)
    print()

    print("Model Summary:")
    print("----------------------------------------")

    model.summary()