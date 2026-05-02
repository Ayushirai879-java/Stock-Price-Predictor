import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib

from src.config import FeatureConfig, TrainingConfig
from src.data import download_stock_data, load_dataframe, save_dataframe
from src.features import build_training_frame, get_feature_columns
from src.forecast import forecast_future_prices
from src.modeling import build_model_registry, time_series_train_test_split, train_and_evaluate

PROJECT_ROOT = Path(__file__).resolve().parent
MPL_CONFIG_DIR = PROJECT_ROOT / ".mplconfig"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

from src.visualization import plot_actual_vs_predicted, plot_feature_importance, plot_forecast


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end stock price prediction pipeline.")
    parser.add_argument("--ticker", type=str, default="AAPL", help="Stock ticker symbol.")
    parser.add_argument("--period", type=str, default="5y", help="Lookback period for download.")
    parser.add_argument("--interval", type=str, default="1d", help="Data interval.")
    parser.add_argument(
        "--input-csv",
        type=str,
        default="",
        help="Optional path to local stock CSV. If set, skips online download.",
    )
    parser.add_argument("--forecast-days", type=int, default=7, help="Number of future business days.")

    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction for test split.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility.")

    parser.add_argument("--lags", type=int, default=10, help="Lag features count.")
    parser.add_argument("--sma-short", type=int, default=5, help="Short SMA window.")
    parser.add_argument("--sma-long", type=int, default=20, help="Long SMA window.")
    parser.add_argument("--ema-span", type=int, default=10, help="EMA span.")
    parser.add_argument("--vol-window", type=int, default=10, help="Volatility window.")
    return parser.parse_args()


def ensure_directories(project_root: Path) -> None:
    for rel_path in [
        "data/raw",
        "data/processed",
        "outputs/models",
        "outputs/plots",
        "outputs/reports",
    ]:
        (project_root / rel_path).mkdir(parents=True, exist_ok=True)


def run_pipeline(args: argparse.Namespace) -> dict:
    project_root = PROJECT_ROOT
    ensure_directories(project_root)

    feature_config = FeatureConfig(
        lags=args.lags,
        sma_short=args.sma_short,
        sma_long=args.sma_long,
        ema_span=args.ema_span,
        volatility_window=args.vol_window,
    )
    training_config = TrainingConfig(test_size=args.test_size, random_state=args.random_state)
    feature_config.validate()
    training_config.validate()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_ticker = args.ticker.upper()

    if args.input_csv:
        input_path = Path(args.input_csv)
        if not input_path.exists():
            raise FileNotFoundError(f"Input CSV not found: {input_path}")
        print(f"Loading local dataset from: {input_path}")
        stock_df = load_dataframe(input_path)
        raw_path = input_path
    else:
        print(f"Downloading {safe_ticker} historical data...")
        stock_df = download_stock_data(ticker=safe_ticker, period=args.period, interval=args.interval)
        raw_path = (
            project_root / "data" / "raw" / f"{safe_ticker}_{args.period}_{args.interval}_{timestamp}.csv"
        )
        save_dataframe(stock_df, raw_path)

    print("Building features...")
    training_frame = build_training_frame(stock_df, feature_config)
    feature_columns = get_feature_columns(feature_config)
    processed_path = (
        project_root / "data" / "processed" / f"{safe_ticker}_features_{args.interval}_{timestamp}.csv"
    )
    save_dataframe(training_frame, processed_path)

    X = training_frame[feature_columns]
    y = training_frame["target"]
    close = training_frame["Close"]

    X_train, X_test, y_train, y_test, _, close_test = time_series_train_test_split(
        X, y, close, test_size=training_config.test_size
    )

    print("Training and evaluating models...")
    models = build_model_registry(random_state=training_config.random_state)
    metrics_df, trained_models, predictions = train_and_evaluate(
        models=models,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        close_test=close_test,
    )

    best_model_name = str(metrics_df.iloc[0]["Model"])
    best_model = trained_models[best_model_name]
    best_predictions = predictions[best_model_name]

    model_bundle = {
        "model": best_model,
        "ticker": safe_ticker,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "best_model_name": best_model_name,
        "feature_config": feature_config.to_dict(),
        "feature_columns": feature_columns,
    }
    model_path = project_root / "outputs" / "models" / f"{safe_ticker}_model_{timestamp}.joblib"
    joblib.dump(model_bundle, model_path)

    metrics_path = project_root / "outputs" / "reports" / f"{safe_ticker}_metrics_{timestamp}.csv"
    metrics_df.to_csv(metrics_path, index=False)

    actual_vs_predicted_plot = (
        project_root / "outputs" / "plots" / f"{safe_ticker}_actual_vs_predicted_{timestamp}.png"
    )
    plot_actual_vs_predicted(
        dates=y_test.index,
        y_true=y_test,
        y_pred=best_predictions,
        output_path=actual_vs_predicted_plot,
        ticker=safe_ticker,
        model_name=best_model_name,
    )

    forecast_df = forecast_future_prices(
        model=best_model,
        close_series=stock_df["Close"],
        config=feature_config,
        steps=args.forecast_days,
    )
    forecast_path = project_root / "outputs" / "reports" / f"{safe_ticker}_forecast_{timestamp}.csv"
    forecast_df.to_csv(forecast_path, index_label="Date")

    forecast_plot_path = project_root / "outputs" / "plots" / f"{safe_ticker}_forecast_{timestamp}.png"
    plot_forecast(stock_df["Close"], forecast_df, forecast_plot_path, safe_ticker)

    feature_plot_path = project_root / "outputs" / "plots" / f"{safe_ticker}_feature_importance_{timestamp}.png"
    importance_created = plot_feature_importance(
        best_model,
        feature_names=feature_columns,
        output_path=feature_plot_path,
        model_name=best_model_name,
    )

    summary = {
        "ticker": safe_ticker,
        "period": args.period,
        "interval": args.interval,
        "forecast_days": args.forecast_days,
        "samples_used": int(len(training_frame)),
        "best_model": best_model_name,
        "metrics": metrics_df.to_dict(orient="records"),
        "artifacts": {
            "raw_data": str(raw_path),
            "processed_data": str(processed_path),
            "model": str(model_path),
            "metrics_csv": str(metrics_path),
            "forecast_csv": str(forecast_path),
            "actual_vs_predicted_plot": str(actual_vs_predicted_plot),
            "forecast_plot": str(forecast_plot_path),
            "feature_importance_plot": str(feature_plot_path) if importance_created else None,
        },
        "forecast_preview": [
            {
                "Date": date_value.strftime("%Y-%m-%d"),
                "PredictedClose": float(predicted_close),
            }
            for date_value, predicted_close in forecast_df.head(5)["PredictedClose"].items()
        ],
    }

    summary_path = project_root / "outputs" / "reports" / f"{safe_ticker}_summary_{timestamp}.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nBest model:", best_model_name)
    print("Metrics:")
    print(metrics_df.to_string(index=False))
    print("\nNext predicted closes:")
    print(forecast_df.head(5).round(2).to_string())
    print(f"\nRun summary saved to: {summary_path}")

    return summary


if __name__ == "__main__":
    run_pipeline(parse_args())
