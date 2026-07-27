"""Run the complete Phase 2 baseline, scenario, uncertainty and sensitivity flow."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

from src.data import load_monthly_features, make_direct_windows
from src.forecasting import (
    SARIMA_ORDER,
    SARIMA_SEASONAL_ORDER,
    sarima_forecast_with_interval,
)
from src.models import LSTMDirect, metrics
from src.scenarios import (
    MANDATORY_HORMUZ,
    REGIONAL_DROUGHT,
    ScenarioBridge,
    apply_scenario,
)
from train_lstm import aligned_index_targets, growth_to_inflation


ROOT = Path(__file__).parent
OUT = ROOT / "output"
FIG = OUT / "figures" / "phase2"
DATES_2024 = pd.date_range("2024-01-01", periods=12, freq="MS")


def _lstm_products(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    windows, actual_inflation, origins = make_direct_windows(frame)
    index, growth_target, prior_index, last_index = aligned_index_targets(
        frame, origins
    )

    inner_train = origins <= pd.Timestamp("2017-12-01")
    inner_validation = (
        (origins >= pd.Timestamp("2018-01-01"))
        & (origins <= pd.Timestamp("2020-12-01"))
    )
    selector = LSTMDirect(windows.shape[-1]).fit(
        windows[inner_train],
        growth_target[inner_train],
        windows[inner_validation],
        growth_target[inner_validation],
        epochs=350,
        patience=35,
    )

    evaluation_train = origins <= pd.Timestamp("2020-12-01")
    evaluation_model = LSTMDirect(windows.shape[-1]).fit_fixed(
        windows[evaluation_train],
        growth_target[evaluation_train],
        selector.epochs_trained,
    )
    residual_origins = (
        (origins >= pd.Timestamp("2021-12-01"))
        & (origins <= pd.Timestamp("2022-12-01"))
    )
    residual_forecasts = growth_to_inflation(
        evaluation_model.predict(windows[residual_origins]),
        last_index[residual_origins],
        prior_index[residual_origins],
    )
    residuals = actual_inflation[residual_origins] - residual_forecasts

    validation_row = np.where(origins == pd.Timestamp("2022-12-01"))[0][0]
    validation_forecast = residual_forecasts[-1]
    validation_metrics = metrics(
        actual_inflation[validation_row], validation_forecast
    )

    # Once architecture and epoch count are frozen, refit the production model
    # on every fully observed origin through December 2022.
    production_model = LSTMDirect(windows.shape[-1]).fit_fixed(
        windows, growth_target, selector.epochs_trained
    )
    future_window = frame.to_numpy(dtype=np.float32)[None, -24:]
    future_growth = production_model.predict(future_window)[0]
    future_index = index[-1] * np.exp(future_growth)
    point = 100 * (future_index / index[-12:] - 1)
    lower_residual = np.quantile(residuals, 0.025, axis=0)
    upper_residual = np.quantile(residuals, 0.975, axis=0)
    lower = point + lower_residual
    upper = point + upper_residual
    baseline = pd.DataFrame(
        {
            "forecast": point,
            "lower": np.minimum(lower, point),
            "upper": np.maximum(upper, point),
            "index_forecast": future_index,
        }
    )
    metadata = {
        "selected_epochs": int(selector.epochs_trained),
        "production_training_windows": int(len(windows)),
        "production_last_origin": str(origins.max().date()),
        "interval_method": (
            "2.5% and 97.5% horizon-specific quantiles of 13 chronological "
            "rolling-origin residuals; empirical predictive interval"
        ),
        "residual_origins": [
            str(value.date()) for value in origins[residual_origins]
        ],
        "common_2023_metrics": validation_metrics,
    }
    return baseline, metadata


def _stationarity_diagnostics(index: pd.Series) -> dict:
    variants = {
        "level": index.dropna(),
        "first_difference": index.diff().dropna(),
        "seasonal_difference_12": index.diff(12).dropna(),
        "first_plus_seasonal_difference": index.diff().diff(12).dropna(),
    }
    result = {}
    for name, values in variants.items():
        statistic, pvalue, used_lag, nobs, critical, _ = adfuller(
            values, autolag="AIC"
        )
        result[name] = {
            "adf_statistic": float(statistic),
            "pvalue": float(pvalue),
            "used_lag": int(used_lag),
            "observations": int(nobs),
            "critical_values": {
                key: float(value) for key, value in critical.items()
            },
        }
    return result


def _order_selection_diagnostics(index: pd.Series) -> dict:
    """Compare a compact pre-holdout SARIMA grid using AIC."""
    selection_sample = index.loc[:"2020-12-01"].dropna()
    candidates = []
    for p, q, seasonal_q in itertools.product(range(3), range(3), range(2)):
        if p == q == seasonal_q == 0:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = SARIMAX(
                    selection_sample,
                    order=(p, 1, q),
                    seasonal_order=(0, 1, seasonal_q, 12),
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit(disp=False, maxiter=100)
            candidates.append(
                {
                    "order": [p, 1, q],
                    "seasonal_order": [0, 1, seasonal_q, 12],
                    "aic": float(fit.aic),
                }
            )
        except Exception as exc:
            candidates.append(
                {
                    "order": [p, 1, q],
                    "seasonal_order": [0, 1, seasonal_q, 12],
                    "error": type(exc).__name__,
                }
            )
    ranked = sorted(
        [row for row in candidates if "aic" in row],
        key=lambda row: row["aic"],
    )
    declared = next(
        row
        for row in ranked
        if row["order"] == list(SARIMA_ORDER)
        and row["seasonal_order"] == list(SARIMA_SEASONAL_ORDER)
    )
    return {
        "criterion": "AIC on data ending 2020-12, before the common 2023 holdout",
        "candidate_count": int(len(candidates)),
        "best_candidate": ranked[0],
        "declared_candidate": declared,
        "declared_rank": int(ranked.index(declared) + 1),
        "top_five": ranked[:5],
    }


def _save_scenario_chart(
    combined: pd.DataFrame,
    scenario_name: str,
    filename: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.4))
    colors = {"index_sarima": "#174A7E", "lstm": "#E56B34"}
    for model, group in combined.groupby("model"):
        group = group.sort_values("year_month")
        x = pd.to_datetime(group["year_month"])
        color = colors[model]
        ax.plot(x, group["forecast"], marker="o", lw=2.2,
                label=model.replace("_", " ").title(), color=color)
        ax.fill_between(
            x,
            group["lower"].to_numpy(float),
            group["upper"].to_numpy(float),
            alpha=0.16,
            color=color,
        )
    ax.set(
        title=scenario_name,
        xlabel="Month",
        ylabel="Food inflation (% YoY)",
    )
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG / filename, dpi=190)
    plt.close(fig)


def run(bootstrap_samples: int = 400, print_results: bool = True) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    frame = load_monthly_features(ROOT / "data" / "raw")
    index = frame["FAO_23013"]

    sarima = sarima_forecast_with_interval(index)
    lstm, lstm_metadata = _lstm_products(frame)
    bridge = ScenarioBridge().fit(
        frame, bootstrap_samples=bootstrap_samples
    )

    baseline_rows, scenario_rows = [], []
    for model_name, baseline in (
        ("index_sarima", sarima),
        ("lstm", lstm),
    ):
        model_frame = baseline.copy()
        model_frame.insert(0, "year_month", DATES_2024.strftime("%Y-%m"))
        model_frame.insert(1, "model", model_name)
        baseline_rows.append(model_frame)

    baseline_output = pd.concat(baseline_rows, ignore_index=True)
    baseline_output.to_csv(OUT / "phase2_baseline_forecasts.csv", index=False)

    scenario_summaries = {}
    for scenario, slug in (
        (MANDATORY_HORMUZ, "hormuz"),
        (REGIONAL_DROUGHT, "regional_drought"),
    ):
        effect = bridge.effect(scenario)
        model_results = []
        for model_name, baseline in (
            ("index_sarima", sarima),
            ("lstm", lstm),
        ):
            stressed = apply_scenario(baseline, effect)
            stressed.insert(0, "year_month", DATES_2024.strftime("%Y-%m"))
            stressed.insert(1, "model", model_name)
            stressed.insert(2, "scenario", scenario.name)
            model_results.append(stressed)
            scenario_rows.append(stressed)
        combined = pd.concat(model_results, ignore_index=True)
        combined.to_csv(OUT / f"scenario_{slug}.csv", index=False)
        _save_scenario_chart(
            combined, scenario.name, f"scenario_{slug}.png"
        )
        scenario_summaries[slug] = {
            "assumptions": scenario.to_dict(),
            "bridge_effect": {
                "mean_percentage_points": float(effect["effect"].mean()),
                "peak_percentage_points": float(effect["effect"].max()),
                "peak_month": int(effect["effect"].to_numpy().argmax() + 1),
            },
            "model_results": {
                model: {
                    "annual_mean": float(
                        combined.loc[combined["model"] == model, "forecast"].mean()
                    ),
                    "peak": float(
                        combined.loc[combined["model"] == model, "forecast"].max()
                    ),
                    "peak_month": str(
                        combined.loc[
                            combined.loc[combined["model"] == model, "forecast"].idxmax(),
                            "year_month",
                        ]
                    ),
                }
                for model in ("index_sarima", "lstm")
            },
        }

    pd.concat(scenario_rows, ignore_index=True).to_csv(
        OUT / "phase2_scenario_forecasts.csv", index=False
    )

    sensitivity_frames = [
        bridge.sensitivity(
            "brent_pct", [20, 30, 40, 55, 70], MANDATORY_HORMUZ
        ),
        bridge.sensitivity(
            "bdi_pct", [-40, -30, -20, -10, 0], MANDATORY_HORMUZ
        ),
        bridge.sensitivity(
            "food_pct", [5, 10, 18, 25, 35], MANDATORY_HORMUZ
        ),
    ]
    sensitivity = pd.concat(sensitivity_frames, ignore_index=True)
    sensitivity.to_csv(OUT / "scenario_sensitivity.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    labels = {
        "brent_pct": "Brent shock (%)",
        "bdi_pct": "BDI shock (%)",
        "food_pct": "Food-basket shock (%)",
    }
    for ax, (variable, group) in zip(axes, sensitivity.groupby("variable")):
        ax.plot(group["shock_pct"], group["mean_12m_effect"], "o-", lw=2)
        ax.set(
            xlabel=labels[variable],
            ylabel="Mean inflation effect (pp)",
            title=variable.replace("_pct", "").title(),
        )
        ax.axhline(0, color="black", lw=0.7)
    fig.suptitle("Mandatory-scenario one-way sensitivity")
    fig.tight_layout()
    fig.savefig(FIG / "scenario_sensitivity.png", dpi=190)
    plt.close(fig)

    result = {
        "models": {
            "index_sarima": {
                "order": SARIMA_ORDER,
                "seasonal_order": SARIMA_SEASONAL_ORDER,
                "interval_method": (
                    "95% statsmodels SARIMA forecast interval transformed "
                    "from index levels to year-on-year inflation"
                ),
            },
            "lstm": lstm_metadata,
        },
        "stationarity": _stationarity_diagnostics(index),
        "sarima_order_selection": _order_selection_diagnostics(index),
        "scenario_bridge": bridge.metadata(),
        "scenarios": scenario_summaries,
        "methodological_boundary": (
            "The scenarios are common empirical overlays on each model's "
            "baseline. They are associative stress tests, not causal claims "
            "and not evidence that SARIMA natively consumes macro variables."
        ),
    }
    (OUT / "phase2_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    if print_results:
        print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=400,
        help="Moving-block bootstrap replications for scenario uncertainty.",
    )
    args = parser.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run(bootstrap_samples=args.bootstrap_samples)


if __name__ == "__main__":
    main()
