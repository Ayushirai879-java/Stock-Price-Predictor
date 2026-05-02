import numpy as np
import pandas as pd

from src.config import FeatureConfig
from src.features import build_training_frame, get_feature_columns
from src.modeling import build_model_registry, time_series_train_test_split, train_and_evaluate


def _synthetic_stock_data(periods: int = 220) -> pd.DataFrame:
    idx = pd.bdate_range("2023-01-01", periods=periods)
    trend = np.linspace(75, 130, periods)
    cyclical = np.sin(np.arange(periods) / 5.0) * 2.4
    noise = np.cos(np.arange(periods) / 11.0) * 0.5
    close = trend + cyclical + noise

    return pd.DataFrame(
        {
            "Open": close * 0.996,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": 1_200_000,
        },
        index=idx,
    )


def test_train_and_evaluate_outputs_metrics_and_models() -> None:
    cfg = FeatureConfig(lags=10, sma_short=5, sma_long=20, ema_span=10, volatility_window=10)
    stock_df = _synthetic_stock_data()
    frame = build_training_frame(stock_df, cfg)
    feature_cols = get_feature_columns(cfg)

    X = frame[feature_cols]
    y = frame["target"]
    close = frame["Close"]

    X_train, X_test, y_train, y_test, _, close_test = time_series_train_test_split(
        X, y, close, test_size=0.2
    )

    models = build_model_registry(random_state=42)
    metrics_df, trained_models, predictions = train_and_evaluate(
        models=models,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        close_test=close_test,
    )

    assert {"Model", "MAE", "RMSE", "MAPE", "R2", "DirectionalAccuracy"}.issubset(metrics_df.columns)
    assert len(trained_models) == len(models)
    assert set(predictions.keys()) == set(models.keys())
    assert metrics_df["RMSE"].gt(0).all()
    assert all(len(pred) == len(y_test) for pred in predictions.values())

