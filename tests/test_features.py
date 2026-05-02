import numpy as np
import pandas as pd

from src.config import FeatureConfig
from src.features import build_training_frame, get_feature_columns, make_feature_vector_from_history


def _synthetic_stock_data(periods: int = 160) -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-01", periods=periods)
    base = np.linspace(100, 140, periods)
    seasonal = np.sin(np.arange(periods) / 6.0) * 1.8
    close = base + seasonal
    return pd.DataFrame(
        {
            "Open": close * 0.995,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": 1_000_000,
        },
        index=idx,
    )


def test_build_training_frame_has_expected_columns() -> None:
    cfg = FeatureConfig(lags=8, sma_short=5, sma_long=20, ema_span=10, volatility_window=10)
    stock_df = _synthetic_stock_data()
    frame = build_training_frame(stock_df, cfg)
    expected_cols = {"Close", "target", *get_feature_columns(cfg)}

    assert expected_cols.issubset(frame.columns)
    assert not frame.isna().any().any()
    assert len(frame) > 50


def test_make_feature_vector_matches_schema() -> None:
    cfg = FeatureConfig(lags=8, sma_short=5, sma_long=20, ema_span=10, volatility_window=10)
    close_history = _synthetic_stock_data()["Close"].tolist()
    row = make_feature_vector_from_history(close_history, cfg)

    assert set(row.keys()) == set(get_feature_columns(cfg))
    assert np.isfinite(np.array(list(row.values()), dtype=float)).all()

