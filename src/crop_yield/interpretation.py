from __future__ import annotations
from _collections_abc import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

def grouped_permutation_importance(model: object,
                                features: pd.DataFrame,
                                target: pd.series|np.ndarray,
                                *,
                                n_repeats: int = 10,
                                random_state: int = 42
                                ) -> pd.DataFrame:
    """Check how much the model depends on each feature by shuffling its values.

    A bigger increase in MAE means the model relies more on that feature.
    """

    if not isinstance(features, pd.DataFrame):
        raise TypeError("features must be a pandas DataFrame.")
    if len(features) != len(target):
        raise ValueError("Features and target must contain equal rows.")
    if n_repeats < 2:
        raise ValueError("n_repeats must be at least 2.")
    
    observed = np.asarray(target, dtype = float)
    baseline_prediction = np.asarray(model.predict(features), dtype = float)
    baseline_mae = float(mean_absolute_error(observed, baseline_prediction))
    random_generator = np.random.default_rng(random_state)
    rows = []

    for feature in features.columns:
        mae_increases = []
        for _ in range(n_repeats):
            permuted = features.copy()

            permuted[feature] = random_generator.permutation(
                permuted[feature].to_numpy()
            )

            permuted_prediction = np.asarray(model.predict(permuted), dtype = float)
            permuted_mae = float(mean_absolute_error(observed, permuted_prediction))

            mae_increases.append(float(permuted_mae - baseline_mae))

        rows.append(
            {
                "feature": feature,
                "baseline_mae": baseline_mae,
                "mae_increase_mean": float(np.mean(mae_increases)),
                "mae_increase_std": float(np.std(mae_increases, ddof = 1)),
                "mae_increase_max": float(np.max(mae_increases)),
                "mae_increase_min": float(np.min(mae_increases))
            }
        )    

    return (pd.DataFrame(rows).sort_values("mae_increase_mean", ascending= False).reset_index(drop = True))


def grouped_native_feature_importance(model: object) -> pd.DataFrame:
    """Get feature importance scores from the trained Random Forest model.

    Combine the scores of encoded columns that belong to the same original
    feature.
    """
    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]

    transformed_names = preprocessor.get_feature_names_out()
    native_importance = estimator.feature_importances_

    if len(transformed_names) != len(native_importance):
        raise RuntimeError("Transformed feature names and model importances do not align.")

    def original_group(transformed_name: str) -> str:
        if transformed_name.startswith("area_"):
            return "area"
        elif transformed_name.startswith("item_"):
            return "item"

        return transformed_name

    importance_table = pd.DataFrame(
        {
            "transformed_feature": transformed_names,
            "native_importance": native_importance
        }
    )

    importance_table["feature"] = importance_table["transformed_feature"].map(original_group)

    return (
        importance_table.groupby("feature", as_index= False)["native_importance"]
        .sum()
        .sort_values("native_importance", ascending= False)
        .reset_index(drop=True)
    )


def prediction_sensitivity(
        model: object,
        observation: pd.DataFrame,
        *,
        feature: str,
        values: Iterable [float|int]) -> pd.DataFrame:
    
    """Check how predictions change when we change one feature's value.

    Keep all other features unchanged and compare the resulting predictions.
    """
    scenarios = []
    for value in values:
        scenario = observation.copy()
        scenario.loc[:, feature] = value

        scenarios.append(scenario)

    combined = pd.concat(scenarios, ignore_index = True)

    return pd.DataFrame(
        {
            feature: combined[feature].to_numpy(),
            "prediction": np.asarray(
                model.predict(combined),
                dtype=float,
            ),
        }
    )






            