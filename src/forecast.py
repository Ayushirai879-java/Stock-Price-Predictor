from typing import Any

import pandas as pd

from .config import FeatureConfig
from .features import get_feature_columns, make_feature_vector_from_history


def forecast_future_prices(
    model: Any, close_series: pd.Series, config: FeatureConfig, steps: int = 7
) -> pd.DataFrame:
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if close_series.empty:
        raise ValueError("close_series cannot be empty")

    history = close_series.astype(float).tolist()
    feature_columns = get_feature_columns(config)
    forecast_rows: list[dict[str, object]] = []

    next_dates = pd.bdate_range(start=close_series.index[-1] + pd.Timedelta(days=1), periods=steps)
    for date_value in next_dates:
        row = make_feature_vector_from_history(history, config)
        next_features = pd.DataFrame([row], columns=feature_columns)
        next_close = float(model.predict(next_features)[0])
        forecast_rows.append({"Date": date_value, "PredictedClose": next_close})
        history.append(next_close)

    return pd.DataFrame(forecast_rows).set_index("Date")

