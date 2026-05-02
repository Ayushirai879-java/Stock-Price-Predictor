from pathlib import Path

import pandas as pd
import yfinance as yf


EXPECTED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def download_stock_data(ticker: str, period: str = "5y", interval: str = "1d") -> pd.DataFrame:
    data = yf.download(
        ticker.upper(),
        period=period,
        interval=interval,
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if data.empty:
        # Fallback for environments where yf.download intermittently returns empty data.
        data = yf.Ticker(ticker.upper()).history(
            period=period,
            interval=interval,
            auto_adjust=False,
        )
    if data.empty:
        raise ValueError(
            f"No stock data returned for ticker={ticker}, period={period}, interval={interval}."
        )

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [col[0] for col in data.columns]

    if "Close" not in data.columns:
        raise ValueError("Downloaded dataset does not include a 'Close' column.")

    cleaned = data.copy().sort_index()
    cleaned.index = pd.to_datetime(cleaned.index).tz_localize(None)
    cleaned = cleaned[~cleaned.index.duplicated(keep="last")]
    cleaned = cleaned.dropna(subset=["Close"])

    for col in ["Open", "High", "Low"]:
        if col not in cleaned.columns:
            cleaned[col] = cleaned["Close"]
    if "Volume" not in cleaned.columns:
        cleaned["Volume"] = 0

    cleaned = cleaned[EXPECTED_COLUMNS]
    return cleaned


def save_dataframe(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index_label="Date")


def load_dataframe(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["Date"], index_col="Date")
