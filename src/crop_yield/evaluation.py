from __future__ import annotations
import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error
) 


def regression_metrics(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        'mae': float(mean_absolute_error(observed, predicted)),
        'rmse': float(root_mean_squared_error(observed, predicted)),
        'r2': float(r2_score(observed, predicted))
    }

def prediction_diagnostics(predicted: np.ndarray) -> dict[str, float|int]:
    predicted_array = np.asarray(predicted, dtype = float)
    negative_count = int((predicted_array < 0).sum())

    return {
        "negative prediction count": negative_count,
        "negative prediction rate": float(negative_count / len(predicted)),
        "maximum prediction": predicted_array.max(),
        "minimum prediction": predicted_array.min()
    }
