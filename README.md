# Stock Price Predictor (AI Project)

This project builds a stock price prediction pipeline using historical market data.
It trains multiple models, compares their performance, selects the best one, and forecasts future prices.

## What This Project Includes

- Historical stock data download from Yahoo Finance (`yfinance`)
- Feature engineering for time-series signals:
  - Lag features
  - Daily returns
  - Short/long moving averages
  - EMA
  - Rolling volatility
- Model training with:
  - Linear Regression (baseline)
  - Random Forest Regressor (advanced)
  - Gradient Boosting Regressor (advanced)
- Chronological train/test split (time-series safe)
- Metrics:
  - MAE
  - RMSE
  - MAPE
  - R²
  - Directional accuracy
- Future price forecasting for upcoming business days
- Saved artifacts:
  - Trained model (`.joblib`)
  - Metrics CSV
  - Forecast CSV
  - Plots
  - JSON run summary
- Basic tests with `pytest`

## Project Structure

```text
stock-price-predictor/
  main.py
  requirements.txt
  README.md
  src/
    config.py
    data.py
    features.py
    modeling.py
    forecast.py
    visualization.py
  tests/
    test_features.py
    test_modeling.py
  data/
    raw/
    processed/
  outputs/
    models/
    plots/
    reports/
```

## Setup

```bash
cd stock-price-predictor
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the Full Pipeline

```bash
python main.py --ticker AAPL --period 5y --interval 1d --forecast-days 7
```

### Run in offline/local-data mode

```bash
python main.py --ticker AAPL --input-csv data/raw/AAPL_1y_1d_20260430_235742.csv --forecast-days 5
```

### Example with custom feature config

```bash
python main.py --ticker MSFT --period 10y --interval 1d --forecast-days 14 --lags 15 --sma-short 7 --sma-long 30 --ema-span 12 --vol-window 14
```

## Run Tests

```bash
pytest -q
```

## Outputs

After each run, generated artifacts are saved in:

- `data/raw/` - downloaded historical data
- `data/processed/` - engineered dataset
- `outputs/models/` - trained model bundle
- `outputs/reports/` - metrics, forecast CSV, summary JSON
- `outputs/plots/` - charts (actual vs predicted, forecast, feature importance)

## Notes

- This project predicts **next-day close** during model evaluation and can recursively forecast upcoming days.
- Financial markets are noisy. Use this for learning and prototyping, not direct investment decisions.
- You can improve accuracy by adding macro data, sentiment features, hyperparameter tuning, or deep learning models (LSTM/Transformers).
