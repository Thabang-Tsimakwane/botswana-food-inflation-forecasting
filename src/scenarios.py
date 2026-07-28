"""Scenario analysis engine for Phase 2 deliverables.

Classical model: Index SARIMA (univariate, official submission)
Deep learning model: LSTM (direct multi-horizon)
Scenario analysis uses SARIMAX with exogenous variables (same SARIMA order) for shock simulation.

Outputs (saved to output_dir):
- scenario_hormuz.csv, scenario_sa_el_nino.csv: 12-month forecasts with 80%/95% PIs for both models
- scenario_baseline.csv: Baseline forecasts (no shocks) for both models
- sensitivity_tornado.csv: ±10%/±20% shock sensitivity for each scenario variable
- hcp_impact_scenarios.csv: Human capital impact translation (inflation -> stunting -> children)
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
    """Apply percentage shocks to exogenous variables for scenario simulation.
    
    Handles proxy mapping for variables not directly in the SARIMAX exog set:
    - Brent crude -> WB_Urea_yoy (energy-intensive fertilizer proxy)
    - FAO index -> WB_Maize_yoy (food commodity proxy)
    
    Args:
        baseline_exog: DataFrame of exogenous variables (historical, aligned with target).
        shocks: Dict mapping variable name -> percentage shock (e.g., 0.55 for +55%).
        
    Returns:
        Shocked exogenous DataFrame (same shape as input).
    """
    shocked = baseline_exog.copy()
    for col, pct in shocks.items():
        if col in shocked.columns:
            shocked[col] = shocked[col] * (1 + pct)
        else:
            # Proxy mapping for variables not in SARIMAX exog set
            proxy_map = {
                "Brent_USD_per_barrel": "WB_Urea_yoy",
                "FAO_23013": "WB_Maize_yoy",
            }
            if col in proxy_map and proxy_map[col] in shocked.columns:
                shocked[proxy_map[col]] = shocked[proxy_map[col]] * (1 + pct)
    return shocked


def fit_sarimax_with_exog(target: pd.Series, exog: pd.DataFrame, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)):
    """Fit SARIMAX with exogenous variables (same order as Index SARIMA).
    
    Uses (1,1,1) x (0,1,1,12) with no stationarity/invertibility enforcement
    to match the official Index SARIMA specification.
    
    Args:
        target: Endogenous series (FAO_23013 food price index).
        exog: Exogenous DataFrame aligned with target.
        order: ARIMA order (default matches Index SARIMA).
        seasonal_order: Seasonal ARIMA order (default matches Index SARIMA).
        
    Returns:
        Fitted SARIMAXResults object.
    """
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
    """Forecast under exogenous shocks with prediction intervals on YoY inflation scale.
    
    Converts SARIMAX index-level forecasts to YoY % change using the exact formula:
    100 * (forecast_index / prior_12m_index - 1)
    
    Args:
        sarimax_result: Fitted SARIMAXResults object.
        baseline_exog: Historical exogenous variables (for last-window extraction).
        shocks: Dict of variable -> percentage shock.
        horizon: Forecast horizon in months (default 12).
        prior_index: Last 12 months of FAO_23013 index (denominator for YoY).
        
    Returns:
        Tuple of (mean_forecast, ci80, ci95) all on YoY inflation scale.
        Each is np.ndarray of shape (horizon,) or (horizon, 2) for CIs.
    """
    if prior_index is None:
        raise ValueError("prior_index must be provided for YoY conversion")
    shocked_exog = build_scenario_exog(baseline_exog, shocks)
    fc = sarimax_result.get_forecast(horizon, exog=shocked_exog.iloc[-horizon:])
    mean_idx = fc.predicted_mean.values
    ci80_idx = fc.conf_int(alpha=0.2).values
    ci95_idx = fc.conf_int(alpha=0.05).values
    # Convert index forecasts to YoY inflation: 100 * (forecast / prior_12m - 1)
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
    """Generate sensitivity table: vary each shock ±10%, ±20%.
    
    For each shock variable, tests multipliers [0.8, 0.9, 1.1, 1.2] on the base shock.
    Records peak food inflation (YoY) across the 12-month horizon.
    
    Args:
        sarimax_result: Fitted SARIMAXResults.
        baseline_exog: Historical exogenous DataFrame.
        base_shocks: Base shock dictionary for this scenario.
        horizon: Forecast horizon.
        prior_index: Last 12 months of FAO_23013 index.
        scenario_name: Label for output ("hormuz" or "sa_el_nino").
        
    Returns:
        DataFrame with columns: scenario, variable, shock_multiplier, 
        applied_shock_pct, peak_food_inflation_yoy.
    """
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
    """Translate food inflation delta to human capital impact via HCP coefficients.
    
    Pathway: Peak ΔFood Inflation -> Namibia Spillover (β=0.608*, p=0.024) 
    -> Stunting (elasticity 0.4pp per 1pp food inflation, Ruel et al. 2021) 
    -> Children Affected (Botswana U5 pop ≈ 200,000).
    
    Uses Namibia as primary channel (significant Granger p=0.045, significant coef).
    SA/Kenya/Zimbabwe coefficients included but not significant channels.
    
    Args:
        scenario_forecast: 12-month YoY forecast under scenario.
        baseline_forecast: 12-month YoY baseline forecast (no shocks).
        
    Returns:
        Dict with peak delta, Namibia spillover, stunting increase, children affected.
    """
    delta = scenario_forecast - baseline_forecast
    peak_delta = float(delta.max())

    # HCP coefficients from results.json (Granger + OLS)
    hcp = {
        "NAM_FAO_CP_23014": 0.608,   # Significant (p=0.024), Granger p=0.045
        "ZAF_FAO_CP_23014": 0.168,   # Not significant (p=0.51), Granger p=0.0004
        "KEN_FAO_CP_23014": 0.261,   # Significant (p=0.001), Granger p=0.53
        "ZWE_FAO_CP_23014": 0.0001,  # Null (p=0.96)
    }

    nam_spillover = peak_delta * hcp["NAM_FAO_CP_23014"]
    stunting_elasticity = 0.4  # 1pp food inflation -> 0.4pp stunting (Ruel et al. 2021)
    additional_stunting_pp = nam_spillover * stunting_elasticity
    u5_pop = 200_000  # Botswana under-5 population (UN 2024 est.)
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
    
    Since LSTM uses a fixed feature window (not explicit exogenous forecasts),
    we approximate shock effects by perturbing the last window's feature values.
    This is a heuristic - LSTM doesn't explicitly model exogenous variable paths.
    
    Args:
        model: Trained LSTMDirect model.
        frame: Full feature DataFrame (for column indexing).
        shocks: Dict of shock variable -> percentage.
        prior_index: Last 12 months of FAO_23013 index (for YoY denominator).
        last_window: Last 24-month feature window [1, 24, n_features].
        horizon: Forecast horizon (12).
        
    Returns:
        12-month YoY inflation forecast under shocks.
    """
    # Copy last window to avoid mutating original
    adjusted_window = last_window.copy()
    
    # Map shock variables to feature column indices
    feature_cols = list(frame.columns)
    for shock_var, pct in shocks.items():
        if shock_var in feature_cols:
            col_idx = feature_cols.index(shock_var)
            # Apply shock to entire 24-month window for this feature
            adjusted_window[0, :, col_idx] *= (1 + pct)
        else:
            # Proxy mapping for variables not directly in features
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
    """Main entry point: load models, run scenarios, save all outputs.
    
    Orchestrates the full scenario analysis pipeline:
    1. Load data and fit Index SARIMA (official univariate model)
    2. Fit SARIMAX with exogenous variables (for shock simulation)
    3. Train LSTM (deep learning candidate)
    4. Run two scenarios: Hormuz closure, SA Port + El Niño
    5. Generate sensitivity analysis (tornado charts)
    6. Translate to human capital impact (HCP)
    7. Save all CSVs to output_dir.
    
    Args:
        output_dir: Path to output directory (e.g., Path("output")).
        
    Returns:
        Dict with classical and deep_learning scenario results.
    """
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
    # Core exogenous variables available in the feature set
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
    
    # Inner CV to select epoch count
    selector = LSTMDirect(x.shape[-1]).fit(
        x[inner_train], growth_y[inner_train], x[inner_val], growth_y[inner_val],
        epochs=350, patience=35)
    # Refit on full training set with selected epochs
    lstm_model = LSTMDirect(x.shape[-1]).fit_fixed(x[train], growth_y[train], selector.epochs_trained)
    
    # Last window for LSTM forecasting
    last_window = frame.to_numpy(dtype=np.float32)[None, -24:]
    lstm_baseline_growth = lstm_model.predict(last_window)[0]
    lstm_future_index = index_vals[-1] * np.exp(lstm_baseline_growth)
    lstm_baseline_inflation = 100 * (lstm_future_index / index_vals[-12:] - 1)

    # --- Scenario Definitions ---
    # Mandatory: Strait of Hormuz closure
    hormuz_shocks = {
        "BDI_mean": -0.30,        # -30% shipping (tanker rerouting)
        "WB_Urea_yoy": 0.55,      # Proxy for Brent +55% (energy->fertilizer)
        "WB_Maize_yoy": 0.18,     # Proxy for FAO +18% (energy->fertilizer->food, 3-6mo lag)
    }

    # Self-designed: SA Port Collapse + El Niño (grounded in 2022-2024 events)
    sa_el_nino_shocks = {
        "BDI_mean": -0.40,               # Durban floods Apr 2022: -40% container throughput
        "ZAF_FAO_CP_23014": 0.40,        # SA food inflation peak Mar 2023: 14.4% YoY
        "WB_Maize_yoy": 0.25,            # El Niño 2023/24: SA maize -20%
        "WB_Wheat_yoy": 0.20,            # SA imports 90% wheat + global tightness
        "WB_Palm_oil_yoy": 0.15,         # Substitution from maize/wheat shortfall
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