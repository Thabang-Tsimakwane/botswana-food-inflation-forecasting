"""Train the two hackathon models: Index SARIMA and LSTM only.

SARIMA is the classical approach. LSTM is the deep-learning approach and uses
the integrated feature panel. This script never overwrites predictions.csv.
"""
from pathlib import Path
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.api import OLS, add_constant
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import grangercausalitytests

from src.data import load_monthly_features, make_direct_windows, TARGET
from src.models import LSTMDirect, SARIMAXExogenous, metrics

ROOT = Path(__file__).parent
OUT, FIG = ROOT / "output", ROOT / "output" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
(OUT / "pdf").mkdir(parents=True, exist_ok=True)
frame = load_monthly_features(ROOT / "data" / "raw")
x, y, origins = make_direct_windows(frame, lookback=24)
train = origins <= pd.Timestamp("2020-12-01")
val = (origins >= pd.Timestamp("2021-12-01")) & (origins <= pd.Timestamp("2022-12-01"))
if train.sum() < 100 or val.sum() < 10:
    raise RuntimeError("Unexpected chronological split")


def sarima_forecast(origin):
    """Forecast item 23013 and convert it exactly to YoY item 23014."""
    index = frame.loc[:origin, "FAO_23013"].dropna()
    prior = index.iloc[-12:].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(index, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12),
                      enforce_stationarity=False,
                      enforce_invertibility=False).fit(disp=False, maxiter=200)
    return 100 * (np.asarray(fit.forecast(12)) / prior - 1)


index_values = frame["FAO_23013"].to_numpy(float)
future_index, prior_index, last_index = [], [], []
for origin in origins:
    end = frame.index.get_loc(origin) + 1
    future_index.append(index_values[end:end + 12])
    prior_index.append(index_values[end - 12:end])
    last_index.append(index_values[end - 1])
future_index, prior_index = np.asarray(future_index), np.asarray(prior_index)
last_index = np.asarray(last_index)
growth_y = np.log(future_index / last_index[:, None]).astype(np.float32)
inner_train = origins <= pd.Timestamp("2017-12-01")
inner_val = (origins >= pd.Timestamp("2018-01-01")) & (origins <= pd.Timestamp("2020-12-01"))
selector = LSTMDirect(x.shape[-1]).fit(
    x[inner_train], growth_y[inner_train], x[inner_val], growth_y[inner_val],
    epochs=350, patience=35)
lstm = LSTMDirect(x.shape[-1]).fit_fixed(x[train], growth_y[train], selector.epochs_trained)

def growth_to_inflation(predicted_growth, mask):
    predicted_level = last_index[mask, None] * np.exp(predicted_growth)
    return 100 * (predicted_level / prior_index[mask] - 1)

lstm_val = growth_to_inflation(lstm.predict(x[val]), val)


idx = np.where(origins == pd.Timestamp("2022-12-01"))[0][0]
dates23 = pd.date_range("2023-01-01", periods=12, freq="MS")
actual23 = y[idx]
lstm23_level = last_index[idx] * np.exp(lstm.predict(x[idx:idx + 1])[0])
lstm23 = 100 * (lstm23_level / prior_index[idx] - 1)
sarima23 = sarima_forecast(pd.Timestamp("2022-12-01"))


dates24 = pd.date_range("2024-01-01", periods=12, freq="MS")
sarima24 = sarima_forecast(pd.Timestamp("2023-12-01"))
future_growth = lstm.predict(frame.to_numpy(dtype=np.float32)[None, -24:])[0]
lstm24_level = index_values[-1] * np.exp(future_growth)
lstm24 = 100 * (lstm24_level / index_values[-12:] - 1)
pd.DataFrame({"year_month": dates24.strftime("%Y-%m"),
              "index_sarima": sarima24, "lstm": lstm24}).to_csv(
                  OUT / "model_forecasts.csv", index=False)
pd.DataFrame({"year_month": dates24.strftime("%Y-%m"),
              "forecast": lstm24.round(4)}).to_csv(
                  OUT / "lstm_candidate_predictions.csv", index=False)
pd.DataFrame({"year_month": dates23.strftime("%Y-%m"), "actual": actual23,
              "index_sarima": sarima23, "lstm": lstm23}).to_csv(
                  OUT / "model_validation_2023.csv", index=False)

plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.plot(dates23, actual23, "o-", label="Actual", lw=2)
ax.plot(dates23, sarima23, "s--", label="Index SARIMA")
ax.plot(dates23, lstm23, "o--", label="LSTM")
ax.set(title="Common held-out 2023 model comparison",
       ylabel="Food inflation (% YoY)", xlabel="Month")
ax.legend(); fig.autofmt_xdate(); fig.tight_layout()
fig.savefig(FIG / "comparison_2023_models.png", dpi=180); plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for row, (name, pred) in enumerate((("Index SARIMA", sarima23), ("LSTM", lstm23))):
    residual = actual23 - np.asarray(pred)
    axes[row, 0].plot(dates23, residual, "o-")
    axes[row, 0].axhline(0, color="black", linewidth=.8)
    axes[row, 0].set_title(f"{name} residuals")
    plot_acf(residual, lags=5, zero=False, ax=axes[row, 1], alpha=.05)
    axes[row, 1].set_title(f"{name} residual ACF")
fig.tight_layout(); fig.savefig(FIG / "residual_diagnostics.png", dpi=180); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.8))
ax.plot(dates24, sarima24, "s-", label="Index SARIMA", lw=2.5)
ax.plot(dates24, lstm24, "o--", label="LSTM")
ax.set(title="Botswana 2024 blind forecasts", ylabel="Food inflation (% YoY)", xlabel="Month")
ax.legend(); fig.autofmt_xdate(); fig.tight_layout()
fig.savefig(FIG / "forecast_2024.png", dpi=180); plt.close(fig)


regional = [c for c in frame if c.endswith("23014") and c != TARGET]
link = frame[[TARGET] + regional].copy()
for column in regional:
    link[column + "_lag1"] = link[column].shift(1)
link = link.dropna()
regressors = add_constant(link[[c + "_lag1" for c in regional]])
fit = OLS(link[TARGET], regressors).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
hcp = {"r_squared": float(fit.rsquared), "coefficients": {}, "granger_pvalues": {}}
for column in regional:
    hcp["coefficients"][column] = {
        "coef": float(fit.params[column + "_lag1"]),
        "pvalue": float(fit.pvalues[column + "_lag1"])}
    tests = grangercausalitytests(link[[TARGET, column]], maxlag=2, verbose=False)
    hcp["granger_pvalues"][column] = float(
        min(tests[k][0]["ssr_ftest"][1] for k in tests))

fig, ax = plt.subplots(figsize=(9, 4.8))
ax.plot(frame.index, frame[TARGET], label="Botswana", lw=2)
for column in ("ZAF_FAO_CP_23014", "NAM_FAO_CP_23014"):
    ax.plot(frame.index, frame[column], label=column[:3], alpha=.75)
ax.set(title="Regional food-inflation co-movement",
       ylabel="Food inflation (% YoY)", xlabel="Month")
ax.legend(); fig.tight_layout(); fig.savefig(FIG / "hcp_comovement.png", dpi=180)
plt.close(fig)


# SARIMAX model selection for scenario analysis
core_exog = ["BDI_mean", "Brent_USD_per_barrel", "policy_rate"]
best_config = None
best_rmse = float("inf")
target = frame["FAO_23013"].dropna()

for exog_cols in [("BDI_mean",), ("BDI_mean", "Brent_USD_per_barrel"), core_exog]:
    exog = frame.loc[target.index, list(exog_cols)]
    val_origin = pd.Timestamp("2022-12-01")
    val_end = frame.index.get_loc(val_origin) + 1
    train_target = target.iloc[:val_end - 12]
    train_exog = exog.iloc[:val_end - 12]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(train_target, exog=train_exog, order=(1, 1, 1),
                      seasonal_order=(0, 1, 1, 12),
                      enforce_stationarity=False,
                      enforce_invertibility=False).fit(disp=False, maxiter=200)
    val_exog = exog.iloc[val_end - 12:val_end]
    val_pred = fit.forecast(12, exog=val_exog)
    prior = train_target.iloc[-12:].to_numpy()
    val_inflation = 100 * (val_pred / prior - 1)
    val_actual = frame.loc[pd.Timestamp("2023-01-01"):pd.Timestamp("2023-12-01"), TARGET].to_numpy()
    rmse = metrics(val_actual, val_inflation)["rmse"]
    if rmse < best_rmse:
        best_rmse = rmse
        best_config = {"order": (1, 1, 1), "seasonal_order": (0, 1, 1, 12), "features": list(exog_cols), "val_rmse": rmse}


result = {
    "model_pair": {"classical": "index_sarima", "deep_learning": "lstm"},
    "submitted_model": "index_sarima",
    "training_samples": int(train.sum()), "validation_samples": int(val.sum()),
    "lookback": 24, "horizon": 12, "features": list(frame.columns),
    "scores_2023": {"index_sarima": metrics(actual23, sarima23),
                    "lstm": metrics(actual23, lstm23)},
    "lstm_target": "12-step log growth of FAO index 23013, converted exactly to item 23014",
    "lstm_validation": metrics(y[val], lstm_val),
    "lstm_epochs": lstm.epochs_trained, "hcp": hcp,
    "sarimax_selection": best_config,
}
(OUT / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))

# --- Phase 2 Scenario Analysis ---
from src.scenarios import run_all_scenarios
scenario_results = run_all_scenarios(OUT)
