from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor

from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor
)

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from crop_yield.preprocessing import build_preprocessor


class CropMedianRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, crop_column: str = "item")-> None:
        self.crop_column = crop_column

    def fit(self, features: pd.DataFrame, target: pd.Series | np.ndarray) -> CropMedianRegressor:

        if not isinstance(features, pd.DataFrame):
            raise TypeError("CropMedianRegressor requires a pandas DataFrame.")
        if self.crop_column not in features.columns:
            raise ValueError(f"Missing crop column: {self.crop_column}")
        if len(features) != len(target):
            raise ValueError("Features and target must contain equal rows.")

        target_series = pd.Series(np.asarray(target), index = features.index, dtype = float)

        training_pair = pd.DataFrame(
            {
                "crop": features[self.crop_column],
                "target": target_series
            },
            index = features.index
        )

        self.global_median = float(target_series.median())
        self.crop_medians = training_pair.groupby("crop")["target"].median()

        self.n_features = features.shape[1]
        self.features_names = np.asarray(features.columns, dtype = object)

        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:

        check_is_fitted(
            self,
            attributes=["global_median", "crop_medians"],
        )
        if not isinstance(features, pd.DataFrame):
            raise TypeError("CropMedianRegressor requires a pandas DataFrame.")
        if self.crop_column not in features.columns:
            raise ValueError(f"Missing crop column: {self.crop_column}")

        predictions = features[self.crop_column].astype(str).map(self.crop_medians).fillna(self.global_median)

        return predictions.to_numpy(dtype = float)


def build_global_median_baseline() -> DummyRegressor:
    return DummyRegressor(strategy= "median")

def build_linear_regression_pipeline() -> Pipeline:
    return Pipeline(
        steps = [
            ("preprocess", build_preprocessor()),
            ("model", LinearRegression())
        ]
    )

def build_log_target_ridge_pipeline() -> TransformedTargetRegressor:
    regression_pipeline = Pipeline(
        steps = [
            ("preprocess", build_preprocessor()),
            ("model", Ridge(alpha= 1.0))
        ]
    )

    return TransformedTargetRegressor(
        regressor= regression_pipeline,
        func= np.log,
        inverse_func= np.exp
    )

def build_random_forest_pipeline(
        *,
        n_estimators: int = 300,
        max_depth: int | None = None,
        min_samples_leaf: int = 2,
        max_features: float = 0.8,
        random_state: int = 42,
        n_jobs: int = -1,) -> Pipeline:

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    max_features=max_features,
                    random_state=random_state,
                    n_jobs=n_jobs,
                ),
            ),
        ]
    )

def build_tuned_random_forest_pipeline() -> Pipeline:
    """Return the random forest selected by temporal hyperparameter tuning."""
    return build_random_forest_pipeline(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=1,
        max_features=0.8,
        random_state=42,
        n_jobs=-1,
    )

def build_poisson_gradient_boosting_pipeline() -> Pipeline:
    """Return positive-output gradient boosting for non-negative yield."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                HistGradientBoostingRegressor(
                    loss="poisson",
                    max_iter=300,
                    learning_rate=0.05,
                    max_leaf_nodes=31,
                    l2_regularization=1.0,
                    random_state=42,
                ),
            ),
        ]
    )






