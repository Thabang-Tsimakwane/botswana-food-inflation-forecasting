"""Leakage-safe second-stage tuning for Botswana import-cost SARIMAX.

The 2023 result has already been observed, so this script never uses it for
selection. Candidate transformations, orders, and subsets are ranked on four
expanding-window 12-month forecasts ending before 2023. The frozen winner is
then reported on 2023 as a retrospective benchmark, not an untouched holdout.
"""
from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from src.data import TARGET, load_monthly_features
from src.models import SARIMAXExogenous, metrics


ROOT = Path(__file__).parent
OUT = ROOT / "output"
SEASONAL_ORDER = (0, 1, 1, 12)
ORDERS = ((0, 1, 1), (1, 1, 0), (1, 1, 1), (2, 1, 0))
SELECTION_ORIGINS = tuple(
    pd.Timestamp(f"{year}-12-01") for year in range(2018, 2022)
)


def make_publication_safe_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return transformations whose row at time t uses information through t-1.

    A one-month shift is a conservative publication-delay assumption. Log
    changes reduce scale drift, while the BDI–Brent interaction represents a
    joint shipping-and-fuel pressure channel.
    """
    raw = pd.DataFrame(index=frame.index)
    raw["bdi_level"] = frame["BDI_mean"]
    raw["bdi_log"] = np.log(frame["BDI_mean"].clip(lower=1))
    raw["bdi_yoy"] = raw["bdi_log"].diff(12) * 100
    raw["bdi_momentum_3m"] = frame["BDI_momentum_3m"] * 100
    raw["bdi_volatility"] = frame["BDI_std"]
    raw["brent_log"] = np.log(frame["Brent_USD_per_barrel"].clip(lower=1))
    raw["brent_yoy"] = raw["brent_log"].diff(12) * 100
    raw["policy_rate"] = frame["policy_rate"]
    raw["shipping_fuel"] = raw["bdi_log"] * raw["brent_log"]
    for name in (
        "WB_Maize_yoy", "WB_Wheat_yoy", "WB_Rice_yoy",
        "WB_Palm_oil_yoy", "WB_Soybeans_yoy",
    ):
        raw[name.lower()] = frame[name]
    return raw.shift(1)


def candidate_subsets() -> dict[str, tuple[str, ...]]:
    """Define compact, policy-interpretable exogenous candidate groups."""
    foods = (
        "wb_maize_yoy", "wb_wheat_yoy", "wb_rice_yoy",
        "wb_palm_oil_yoy", "wb_soybeans_yoy",
    )
    return {
        "bdi_level_lag1": ("bdi_level",),
        "bdi_log_lag1": ("bdi_log",),
        "bdi_yoy_lag1": ("bdi_yoy",),
        "bdi_momentum_lag1": ("bdi_momentum_3m",),
        "bdi_level_volatility_lag1": ("bdi_level", "bdi_volatility"),
        "shipping_fuel_lag1": ("bdi_log", "brent_log", "shipping_fuel"),
        "shipping_policy_lag1": ("bdi_log", "brent_log", "policy_rate"),
        "food_pass_through_lag1": foods,
        "bdi_food_lag1": ("bdi_log",) + foods,
        "all_compact_lag1": (
            "bdi_log", "brent_log", "policy_rate", "shipping_fuel"
        ) + foods,
    }


def forecast_at_origin(
    frame: pd.DataFrame,
    features: pd.DataFrame,
    origin: pd.Timestamp,
    order: tuple[int, int, int],
    columns: tuple[str, ...],
) -> np.ndarray:
    """Make a 12-month forecast using only rows available at the origin."""
    index = frame.loc[:origin, "FAO_23013"].dropna()
    exog = features.loc[index.index, list(columns)]
    prior = index.iloc[-12:].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAXExogenous(order, SEASONAL_ORDER, columns).fit(index, exog)
    return 100 * (model.forecast_last_known(12) / prior - 1)


def tune() -> dict[str, object]:
    """Tune on pre-2023 rolling origins and evaluate the frozen winner."""
    frame = load_monthly_features(ROOT / "data" / "raw")
    features = make_publication_safe_features(frame)
    rows: list[dict[str, object]] = []
    for subset_name, columns in candidate_subsets().items():
        for order in ORDERS:
            fold_scores: list[float] = []
            for origin in SELECTION_ORIGINS:
                predicted = forecast_at_origin(
                    frame, features, origin, order, columns
                )
                start = frame.index.get_loc(origin) + 1
                actual = frame[TARGET].iloc[start:start + 12].to_numpy()
                fold_scores.append(metrics(actual, predicted)["rmse"])
            rows.append({
                "subset": subset_name,
                "order": repr(order),
                "seasonal_order": repr(SEASONAL_ORDER),
                "mean_rmse": float(np.mean(fold_scores)),
                "median_rmse": float(np.median(fold_scores)),
                "worst_rmse": float(np.max(fold_scores)),
                "fold_rmse": "|".join(f"{score:.8f}" for score in fold_scores),
                "features": "|".join(columns),
            })
    grid = pd.DataFrame(rows).sort_values(
        ["mean_rmse", "worst_rmse"]
    ).reset_index(drop=True)
    grid.to_csv(OUT / "sarimax_tuning_grid.csv", index=False)

    winner = grid.iloc[0]
    winner_order = tuple(
        int(value) for value in str(winner["order"]).strip("()").split(",")
    )
    winner_features = tuple(str(winner["features"]).split("|"))
    benchmark_prediction = forecast_at_origin(
        frame, features, pd.Timestamp("2022-12-01"),
        winner_order, winner_features,
    )
    actual_2023 = frame.loc["2023-01-01":"2023-12-01", TARGET].to_numpy()
    benchmark_metrics = metrics(actual_2023, benchmark_prediction)
    pd.DataFrame({
        "year_month": pd.date_range(
            "2023-01-01", periods=12, freq="MS"
        ).strftime("%Y-%m"),
        "actual": actual_2023,
        "forecast": benchmark_prediction,
    }).to_csv(OUT / "sarimax_tuned_2023_benchmark.csv", index=False)
    result: dict[str, object] = {
        "selection_data_cutoff": "2022-12-01",
        "selection_origins": [
            origin.strftime("%Y-%m-%d") for origin in SELECTION_ORIGINS
        ],
        "order": winner_order,
        "seasonal_order": SEASONAL_ORDER,
        "subset": winner["subset"],
        "features": winner_features,
        "selection_mean_rmse": float(winner["mean_rmse"]),
        "benchmark_2023": benchmark_metrics,
        "benchmark_status": (
            "retrospective benchmark; 2023 was observed before this experiment"
        ),
        "future_exog_policy": (
            "one-month publication lag, then repeat the final available row"
        ),
    }
    (OUT / "sarimax_tuning_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


if __name__ == "__main__":
    print(json.dumps(tune(), indent=2))
