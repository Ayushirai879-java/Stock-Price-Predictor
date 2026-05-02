from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_model_registry(random_state: int = 42) -> dict[str, Any]:
    return {
        "linear_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=400,
            max_depth=12,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=1,
        ),
        "gradient_boosting": GradientBoostingRegressor(random_state=random_state),
    }


def time_series_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    current_close: pd.Series,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    split_idx = int(len(X) * (1 - test_size))
    if split_idx < 1 or split_idx >= len(X):
        raise ValueError("Invalid split index. Increase data length or adjust test_size.")

    return (
        X.iloc[:split_idx],
        X.iloc[split_idx:],
        y.iloc[:split_idx],
        y.iloc[split_idx:],
        current_close.iloc[:split_idx],
        current_close.iloc[split_idx:],
    )


def evaluate_predictions(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    current_close: pd.Series | np.ndarray,
) -> dict[str, float]:
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    close_arr = np.asarray(current_close, dtype=float)

    nonzero = np.where(y_true_arr != 0, np.abs((y_true_arr - y_pred_arr) / y_true_arr), np.nan)
    direction_true = np.sign(y_true_arr - close_arr)
    direction_pred = np.sign(y_pred_arr - close_arr)

    return {
        "MAE": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr))),
        "MAPE": float(np.nanmean(nonzero) * 100),
        "R2": float(r2_score(y_true_arr, y_pred_arr)),
        "DirectionalAccuracy": float((direction_true == direction_pred).mean() * 100),
    }


def train_and_evaluate(
    models: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    close_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, np.ndarray]]:
    metrics_rows: list[dict[str, float | str]] = []
    trained_models: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        scores = evaluate_predictions(y_test, y_pred, close_test)
        metrics_rows.append({"Model": model_name, **scores})
        trained_models[model_name] = model
        predictions[model_name] = y_pred

    metrics_df = pd.DataFrame(metrics_rows).sort_values("RMSE").reset_index(drop=True)
    return metrics_df, trained_models, predictions
