"""Shared forecasting helpers used by the Phase 1 and Phase 2 workflows."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


SARIMA_ORDER = (1, 1, 1)
SARIMA_SEASONAL_ORDER = (0, 1, 1, 12)


def inflation_from_index(
    predicted_index: np.ndarray,
    known_prior_year_index: np.ndarray,
) -> np.ndarray:
    """Convert index forecasts to exact year-on-year inflation percentages."""
    return 100 * (
        np.asarray(predicted_index, dtype=float)
        / np.asarray(known_prior_year_index, dtype=float)
        - 1
    )


def fit_index_sarima(index: pd.Series):
    """Fit the declared seasonal model to the available food-price index."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SARIMAX(
            index.dropna(),
            order=SARIMA_ORDER,
            seasonal_order=SARIMA_SEASONAL_ORDER,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=200)


def sarima_forecast_with_interval(
    index: pd.Series,
    horizon: int = 12,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Forecast index and transform the model's interval to inflation space."""
    if len(index) < horizon:
        raise ValueError("At least one prior year of index values is required")
    fit = fit_index_sarima(index)
    forecast = fit.get_forecast(horizon)
    predicted_index = np.asarray(forecast.predicted_mean, dtype=float)
    index_interval = np.asarray(forecast.conf_int(alpha=alpha), dtype=float)
    prior = index.iloc[-horizon:].to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "forecast": inflation_from_index(predicted_index, prior),
            "lower": inflation_from_index(index_interval[:, 0], prior),
            "upper": inflation_from_index(index_interval[:, 1], prior),
            "index_forecast": predicted_index,
        }
    )
