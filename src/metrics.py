import numpy as np


def forecast_errors(actual, predicted):
    """Mean absolute error, root mean squared error and mean percentage error."""
    # Plain arrays: pandas would line the two up by index and return NaN when they differ.
    actual, predicted = np.asarray(actual, float).ravel(), np.asarray(predicted, float).ravel()
    if len(actual) != len(predicted):
        raise ValueError("actual and predicted must have the same length")
    error = predicted - actual
    return {
        'MAE': np.abs(error).mean(),
        'RMSE': np.sqrt((error ** 2).mean()),
        'MAPE': np.abs(error / actual).mean() * 100,
    }
