from typing import Iterable

import numpy as np
import pandas as pd

from .config import FeatureConfig


def get_feature_columns(config: FeatureConfig) -> list[str]:
    return [
        "return_1d",
        "log_return_1d",
        *[f"lag_{lag}" for lag in range(1, config.lags + 1)],
        f"sma_{config.sma_short}",
        f"sma_{config.sma_long}",
        f"ema_{config.ema_span}",
        f"volatility_{config.volatility_window}",
    ]


def _calculate_feature_frame(close: pd.Series, config: FeatureConfig) -> pd.DataFrame:
    returns = close.pct_change()
    features = pd.DataFrame(index=close.index)
    features["return_1d"] = returns
    features["log_return_1d"] = np.log1p(returns.replace(-1, np.nan))

    for lag in range(1, config.lags + 1):
        features[f"lag_{lag}"] = close.shift(lag)

    features[f"sma_{config.sma_short}"] = close.rolling(config.sma_short).mean()
    features[f"sma_{config.sma_long}"] = close.rolling(config.sma_long).mean()
    features[f"ema_{config.ema_span}"] = close.ewm(span=config.ema_span, adjust=False).mean()
    features[f"volatility_{config.volatility_window}"] = returns.rolling(
        config.volatility_window
    ).std()
    return features


def build_training_frame(stock_df: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    config.validate()
    if "Close" not in stock_df.columns:
        raise ValueError("Input stock dataframe must include a Close column.")

    close = stock_df["Close"].astype(float)
    features = _calculate_feature_frame(close, config)
    frame = pd.concat([stock_df[["Close"]], features], axis=1)
    frame["target"] = close.shift(-1)
    return frame.dropna().copy()


def make_feature_vector_from_history(
    close_history: Iterable[float], config: FeatureConfig
) -> dict[str, float]:
    config.validate()
    history = pd.Series(list(close_history), dtype=float)
    if len(history) < config.min_history:
        raise ValueError(
            f"Need at least {config.min_history} close values; received {len(history)}."
        )

    returns = history.pct_change()
    row: dict[str, float] = {
        "return_1d": float(returns.iloc[-1]),
        "log_return_1d": float(np.log1p(returns.iloc[-1])),
    }
    for lag in range(1, config.lags + 1):
        row[f"lag_{lag}"] = float(history.iloc[-lag])

    row[f"sma_{config.sma_short}"] = float(history.iloc[-config.sma_short :].mean())
    row[f"sma_{config.sma_long}"] = float(history.iloc[-config.sma_long :].mean())
    row[f"ema_{config.ema_span}"] = float(
        history.ewm(span=config.ema_span, adjust=False).mean().iloc[-1]
    )
    row[f"volatility_{config.volatility_window}"] = float(
        returns.iloc[-config.volatility_window :].std()
    )
    return row

