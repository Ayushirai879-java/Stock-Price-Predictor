from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _prep_output(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def plot_actual_vs_predicted(
    dates: pd.Index,
    y_true: pd.Series,
    y_pred: list[float] | pd.Series,
    output_path: Path,
    ticker: str,
    model_name: str,
) -> None:
    _prep_output(output_path)
    plt.figure(figsize=(12, 5))
    plt.plot(dates, y_true, label="Actual Next-Day Close", linewidth=2)
    plt.plot(dates, y_pred, label="Predicted Next-Day Close", linestyle="--")
    plt.title(f"{ticker.upper()} - Test Performance ({model_name})")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_forecast(
    historical_close: pd.Series,
    forecast_df: pd.DataFrame,
    output_path: Path,
    ticker: str,
) -> None:
    _prep_output(output_path)
    recent_history = historical_close.tail(80)

    plt.figure(figsize=(12, 5))
    plt.plot(recent_history.index, recent_history.values, label="Historical Close", linewidth=2)
    plt.plot(
        forecast_df.index,
        forecast_df["PredictedClose"].values,
        label="Forecasted Close",
        linestyle="--",
        marker="o",
    )
    plt.title(f"{ticker.upper()} - Future Price Forecast")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_feature_importance(
    model: Any, feature_names: list[str], output_path: Path, model_name: str
) -> bool:
    importances = None
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "named_steps") and "model" in model.named_steps:
        maybe_linear_model = model.named_steps["model"]
        if hasattr(maybe_linear_model, "coef_"):
            importances = abs(maybe_linear_model.coef_)

    if importances is None:
        return False

    _prep_output(output_path)
    ranking = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(15)

    plt.figure(figsize=(10, 6))
    ranking.sort_values().plot(kind="barh")
    plt.title(f"Top Feature Importances ({model_name})")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
    return True
