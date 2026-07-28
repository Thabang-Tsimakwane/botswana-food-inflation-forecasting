"""Scenario analysis engine for Phase 2 deliverables.

Classical model: Index SARIMA (univariate, official submission)
Deep learning model: LSTM (direct multi-horizon)
Scenario analysis uses SARIMAX with exogenous variables (same SARIMA order) for shock simulation.
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.data import load_monthly_features, make_direct_windows
from src.models import LSTMDirect, metrics


def build_scenario_exog(baseline_exog: pd.DataFrame, shocks: dict) -> pd.DataFrame:
    """Apply percentage shocks to exogenous variables."""
    shocked = baseline_exog.copy()
    for col, pct in shocks.items():
        if col in shocked.columns:
            shocked[col] = shocked[col] * (1 + pct)
        else:
            proxy_map = {
                "Brent_USD_per_barrel": "WB_Urea_yoy",
                "FAO_23013": "WB_Maize_yoy",
            }
            if col in proxy_map and proxy_map[col] in shocked.columns:
                shocked[proxy_map[col]] = shocked[proxy_map[col]] * (1 + pct)
    return shocked


def fit_sarimax_with_exog(target: pd.Series, exog: pd.DataFrame, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)):
    """Fit SARIMAX with exogenous variables (same order as Index SARIMA)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            target,
            exog=exog,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        return model.fit(disp=False, maxiter=200)


def run_scenario(
    sarimax_result,
    baseline_exog: pd.DataFrame,
    shocks: dict,
    horizon: int = 12,
    prior_index: np.ndarray = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forecast under exogenous shocks with prediction intervals on YoY inflation scale."""
    if prior_index is None:
        raise ValueError("prior_index must be provided for YoY conversion")
    shocked_exog = build_scenario_exog(baseline_exog, shocks)
    fc = sarimax_result.get_forecast(horizon, exog=shocked_exog.iloc[-horizon:])
    mean_idx = fc.predicted_mean.values
    ci80_idx = fc.conf_int(alpha=0.2).values
    ci95_idx = fc.conf_int(alpha=0.05).values
    mean_infl = 100 * (mean_idx / prior_index - 1)
    ci80_infl = 100 * (ci80_idx / prior_index[:, None] - 1)
    ci95_infl = 100 * (ci95_idx / prior_index[:, None] - 1)
    return mean_infl, ci80_infl, ci95_infl


def sensitivity_tornado(
    sarimax_result,
    baseline_exog: pd.DataFrame,
    base_shocks: dict,
    horizon: int = 12,
    prior_index: np.ndarray = None,
    scenario_name: str = "unknown",
) -> pd.DataFrame:
    """Generate sensitivity table: vary each shock ±10%, ±20%."""
    rows = []
    for var, base_pct in base_shocks.items():
        for mult in [0.8, 0.9, 1.1, 1.2]:
            test_shocks = base_shocks.copy()
            test_shocks[var] = base_pct * mult
            mean_fc, _, _ = run_scenario(sarimax_result, baseline_exog, test_shocks, horizon, prior_index)
            peak_inflation = mean_fc.max()
            rows.append({
                "scenario": scenario_name,
                "variable": var,
                "shock_multiplier": mult,
                "applied_shock_pct": round(base_pct * mult * 100, 1),
                "peak_food_inflation_yoy": round(float(peak_inflation), 2),
            })
    return pd.DataFrame(rows)


def translate_to_hcp(scenario_forecast: np.ndarray, baseline_forecast: np.ndarray) -> dict:
    """Translate food inflation delta to human capital impact via HCP coefficients."""
    delta = scenario_forecast - baseline_forecast
    peak_delta = float(delta.max())

    hcp = {
        "NAM_FAO_CP_23014": 0.608,
        "ZAF_FAO_CP_23014": 0.168,
        "KEN_FAO_CP_23014": 0.261,
        "ZWE_FAO_CP_23014": 0.0001,
    }

    nam_spillover = peak_delta * hcp["NAM_FAO_CP_23014"]
    stunting_elasticity = 0.4
    additional_stunting_pp = nam_spillover * stunting_elasticity
    u5_pop = 200_000
    additional_stunted_children = int(u5_pop * additional_stunting_pp / 100)

    return {
        "peak_food_inflation_delta_pp": round(peak_delta, 2),
        "namibia_spillover_delta_pp": round(nam_spillover, 2),
        "additional_stunting_percentage_points": round(additional_stunting_pp, 3),
        "additional_stunted_children_u5": additional_stunted_children,
        "stunting_elasticity_source": "Ruel et al. 2021, Lancet (1pp food infl -> 0.4pp stunting)",
    }


def run_lstm_scenario(model: LSTMDirect, frame: pd.DataFrame, shocks: dict, prior_index: np.ndarray, last_window: np.ndarray, horizon: int = 12) -> np.ndarray:
    """Run LSTM scenario by adjusting the last observed window with shock proxies.
    
    Since LSTM uses a feature window, we adjust the last window's exogenous features
    based on the shocks. This is an approximation since LSTM doesn't explicitly model
    exogenous variables in the forecast step.
    """
    # For LSTM, we adjust the last window's exogenous features
    # The LSTM was trained on the full feature matrix, so we modify the last window
    adjusted_window = last_window.copy()
    
    # Map shock variables to feature column indices
    feature_cols = list(frame.columns)
    for shock_var, pct in shocks.items():
        if shock_var in feature_cols:
            col_idx = feature_cols.index(shock_var)
            # Apply shock to the last window's values for this feature
            adjusted_window[0, :, col_idx] *= (1 + pct)
        else:
            # Proxy mapping
            proxy_map = {
                "Brent_USD_per_barrel": "WB_Urea_yoy",
                "FAO_23013": "WB_Maize_yoy",
                "ZAF_FAO_CP_23014": "ZAF_FAO_CP_23014",
            }
            if shock_var in proxy_map and proxy_map[shock_var] in feature_cols:
                col_idx = feature_cols.index(proxy_map[shock_var])
                adjusted_window[0, :, col_idx] *= (1 + pct)
    
    # Predict with adjusted window
    growth_pred = model.predict(adjusted_window)[0]
    future_index = prior_index[-1] * np.exp(growth_pred)
    future_inflation = 100 * (future_index / prior_index - 1)
    return future_inflation


def run_all_scenarios(output_dir: Path):
    """Main entry point: load models, run scenarios, save all outputs."""
    frame = load_monthly_features(Path("data/raw"))

    # --- 1. Classical Model: Index SARIMA (official submission) ---
    target_index = frame["FAO_23013"].dropna()
    prior_index = target_index.iloc[-12:].values
    
    # Fit Index SARIMA on full history (same as official submission)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        index_sarima = SARIMAX(
            target_index,
            order=(1, 1, 1),
            seasonal_order=(0, 1, 1, 12),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=200)
    
    # Baseline forecast from Index SARIMA
    baseline_index_fc = index_sarima.forecast(12)
    baseline_inflation = 100 * (baseline_index_fc / prior_index - 1)

    # --- 2. SARIMAX with exogenous variables for scenario analysis (same order) ---
    # Use core exogenous variables available in the model
    exog_cols = ["BDI_mean", "Brent_USD_per_barrel", "policy_rate"]
    exog = frame.loc[target_index.index, exog_cols]
    
    sarimax_result = fit_sarimax_with_exog(target_index, exog)
    baseline_exog = exog

    # --- 3. Deep Learning Model: LSTM ---
    x, y, origins = make_direct_windows(frame, lookback=24, horizon=12)
    train = origins <= pd.Timestamp("2020-12-01")
    inner_train = origins <= pd.Timestamp("2017-12-01")
    inner_val = (origins >= pd.Timestamp("2018-01-01")) & (origins <= pd.Timestamp("2020-12-01"))
    
    index_vals = frame["FAO_23013"].to_numpy(float)
    future_idx, prior_idx, last_idx = [], [], []
    for origin in origins:
        end = frame.index.get_loc(origin) + 1
        future_idx.append(index_vals[end:end + 12])
        prior_idx.append(index_vals[end - 12:end])
        last_idx.append(index_vals[end - 1])
    future_idx = np.asarray(future_idx)
    prior_idx = np.asarray(prior_idx)
    last_idx = np.asarray(last_idx)
    growth_y = np.log(future_idx / last_idx[:, None]).astype(np.float32)
    
    selector = LSTMDirect(x.shape[-1]).fit(
        x[inner_train], growth_y[inner_train], x[inner_val], growth_y[inner_val],
        epochs=350, patience=35)
    lstm_model = LSTMDirect(x.shape[-1]).fit_fixed(x[train], growth_y[train], selector.epochs_trained)
    
    # Last window for LSTM forecasting
    last_window = frame.to_numpy(dtype=np.float32)[None, -24:]
    lstm_baseline_growth = lstm_model.predict(last_window)[0]
    lstm_future_index = index_vals[-1] * np.exp(lstm_baseline_growth)
    lstm_baseline_inflation = 100 * (lstm_future_index / index_vals[-12:] - 1)

    # --- Scenario Definitions ---
    hormuz_shocks = {
        "BDI_mean": -0.30,
        "WB_Urea_yoy": 0.55,   # Proxy for Brent +55%
        "WB_Maize_yoy": 0.18,  # Proxy for FAO +18%
    }

    sa_el_nino_shocks = {
        "BDI_mean": -0.40,
        "ZAF_FAO_CP_23014": 0.40,
        "WB_Maize_yoy": 0.25,
        "WB_Wheat_yoy": 0.20,
        "WB_Palm_oil_yoy": 0.15,
    }

    # --- Run Classical SARIMAX Scenarios ---
    h_inflation, h_ci80, h_ci95 = run_scenario(sarimax_result, baseline_exog, hormuz_shocks, prior_index=prior_index)
    s_inflation, s_ci80, s_ci95 = run_scenario(sarimax_result, baseline_exog, sa_el_nino_shocks, prior_index=prior_index)

    # --- Run LSTM Scenarios ---
    lstm_hormuz = run_lstm_scenario(lstm_model, frame, hormuz_shocks, index_vals[-12:], last_window)
    lstm_sa_el_nino = run_lstm_scenario(lstm_model, frame, sa_el_nino_shocks, index_vals[-12:], last_window)

    dates = pd.date_range("2024-01-01", periods=12, freq="MS")
    
    # Save Classical Model Scenarios (Index SARIMA baseline + SARIMAX scenarios)
    for name, infl, ci80, ci95, lstm_infl in [
        ("hormuz", h_inflation, h_ci80, h_ci95, lstm_hormuz),
        ("sa_el_nino", s_inflation, s_ci80, s_ci95, lstm_sa_el_nino),
    ]:
        pd.DataFrame({
            "year_month": dates.strftime("%Y-%m"),
            "index_sarima_baseline": baseline_inflation,
            "sarimax_scenario": infl,
            "sarimax_ci80_lower": ci80[:, 0],
            "sarimax_ci80_upper": ci80[:, 1],
            "sarimax_ci95_lower": ci95[:, 0],
            "sarimax_ci95_upper": ci95[:, 1],
            "lstm_baseline": lstm_baseline_inflation,
            "lstm_scenario": lstm_infl,
        }).to_csv(output_dir / f"scenario_{name}.csv", index=False)

    # Sensitivity Analysis (Classical SARIMAX)
    hormuz_sens = sensitivity_tornado(sarimax_result, baseline_exog, hormuz_shocks, prior_index=prior_index, scenario_name="hormuz")
    sa_sens = sensitivity_tornado(sarimax_result, baseline_exog, sa_el_nino_shocks, prior_index=prior_index, scenario_name="sa_el_nino")
    pd.concat([hormuz_sens, sa_sens]).to_csv(output_dir / "sensitivity_tornado.csv", index=False)

    # HCP Impact Translation (using SARIMAX scenarios as primary)
    hcp_hormuz = translate_to_hcp(h_inflation, baseline_inflation)
    hcp_sa = translate_to_hcp(s_inflation, baseline_inflation)
    hcp_df = pd.DataFrame([hcp_hormuz, hcp_sa])
    hcp_df.insert(0, "scenario", ["hormuz", "sa_el_nino"])
    hcp_df.to_csv(output_dir / "hcp_impact_scenarios.csv", index=False)

    # Baseline comparison
    pd.DataFrame({
        "year_month": dates.strftime("%Y-%m"),
        "index_sarima_baseline": baseline_inflation,
        "lstm_baseline": lstm_baseline_inflation,
    }).to_csv(output_dir / "scenario_baseline.csv", index=False)

    print("Scenario outputs written to", output_dir)
    return {
        "classical": {
            "hormuz": {"forecast": h_inflation, "ci80": h_ci80, "ci95": h_ci95, "hcp": hcp_hormuz},
            "sa_el_nino": {"forecast": s_inflation, "ci80": s_ci80, "ci95": s_ci95, "hcp": hcp_sa},
            "baseline": baseline_inflation,
        },
        "deep_learning": {
            "hormuz": {"forecast": lstm_hormuz, "hcp": translate_to_hcp(lstm_hormuz, lstm_baseline_inflation)},
            "sa_el_nino": {"forecast": lstm_sa_el_nino, "hcp": translate_to_hcp(lstm_sa_el_nino, lstm_baseline_inflation)},
            "baseline": lstm_baseline_inflation,
        }
    }