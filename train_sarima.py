"""Train and evaluate the standalone classical Index SARIMA model.

This script runs the leakage-safe seven-year backtest and writes the official
12-month submission forecast to ``output/predictions.csv``.
"""
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.data import load_monthly_features, TARGET
from src.models import metrics

ROOT = Path(__file__).parent
OUT = ROOT / "output"
frame = load_monthly_features(ROOT / "data" / "raw")


def forecast(origin):
    """Generate 12-step forecast from a given origin date.
    
    Args:
        origin: Forecast origin timestamp (last observed month).
        
    Returns:
        Array of 12 monthly YoY inflation forecasts (%).
    """
    index = frame.loc[:origin, "FAO_23013"].dropna()
    prior = index.iloc[-12:].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(index, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12),
                      enforce_stationarity=False,
                      enforce_invertibility=False).fit(disp=False, maxiter=200)
    return 100 * (np.asarray(fit.forecast(12)) / prior - 1)


# --- 7-year backtest (2017-2023) ---
rows = []
for year in range(2017, 2024):
    prediction = forecast(pd.Timestamp(f"{year-1}-12-01"))
    actual = frame.loc[f"{year}-01-01":f"{year}-12-01", TARGET].to_numpy()
    rows.append({"forecast_year": year, **metrics(actual, prediction)})
backtests = pd.DataFrame(rows)
backtests.to_csv(OUT / "sarima_backtests.csv", index=False)

# --- Official 2024 submission forecast ---
future = forecast(pd.Timestamp("2023-12-01"))
dates = pd.date_range("2024-01-01", periods=12, freq="MS").strftime("%Y-%m")
pd.DataFrame({"year_month": dates, "forecast": future}).to_csv(
    OUT / "predictions.csv", index=False)

result = {
    "selected_model": "index_sarima",
    "protocol": "Seven non-overlapping January-December forecast years; no target crosses its origin.",
    "mean_rmse": float(backtests.rmse.mean()),
    "median_rmse": float(backtests.rmse.median()),
    "worst_rmse": float(backtests.rmse.max()),
}
(OUT / "sarima_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
