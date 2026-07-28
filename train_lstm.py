"""Train and evaluate the declared standalone deep-learning LSTM model.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.data import load_monthly_features, make_direct_windows
from src.models import LSTMDirect, metrics


ROOT = Path(__file__).parent
OUTPUT = ROOT / "output"
LOOKBACK = 24
HORIZON = 12


def aligned_index_targets(frame, origins):
    """Build leakage-safe future index growth and known YoY denominators.
    
    Args:
        frame: Feature matrix with FAO_23013 index column.
        origins: Array of forecast origin timestamps.
        
    Returns:
        Tuple of (index_values, log_growth_targets, prior_12m_index, last_index).
    """
    index = frame["FAO_23013"].to_numpy(float)
    future_index, prior_index, last_index = [], [], []
    for origin in origins:
        end = frame.index.get_loc(origin) + 1
        future_index.append(index[end:end + HORIZON])
        prior_index.append(index[end - HORIZON:end])
        last_index.append(index[end - 1])
    future_index = np.asarray(future_index)
    prior_index = np.asarray(prior_index)
    last_index = np.asarray(last_index)
    growth = np.log(future_index / last_index[:, None]).astype(np.float32)
    return index, growth, prior_index, last_index


def growth_to_inflation(growth, last_index, prior_index):
    """Convert predicted index growth to the required YoY inflation target.
    
    Args:
        growth: Predicted log-growth of index over horizon.
        last_index: Index value at forecast origin.
        prior_index: Index values 12 months prior to each horizon step.
        
    Returns:
        YoY inflation forecasts (%) matching FAO_23014 definition.
    """
    predicted_index = last_index[:, None] * np.exp(growth)
    return 100 * (predicted_index / prior_index - 1)


def main():
    """Main training and evaluation pipeline."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame = load_monthly_features(ROOT / "data" / "raw")
    windows, actual_inflation, origins = make_direct_windows(
        frame, lookback=LOOKBACK, horizon=HORIZON
    )
    index, growth_target, prior_index, last_index = aligned_index_targets(
        frame, origins
    )

    # --- Inner CV: select epoch count on early chronological period ---
    # Train <= 2017, Validate 2018-2020 (no future leakage)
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

    # --- Refit on full training period (<=2020) with selected epochs ---
    training = origins <= pd.Timestamp("2020-12-01")
    model = LSTMDirect(windows.shape[-1]).fit_fixed(
        windows[training], growth_target[training], selector.epochs_trained
    )
    
    # --- 2023 held-out validation (origin Dec 2022) ---
    validation_row = np.where(origins == pd.Timestamp("2022-12-01"))[0][0]
    validation_growth = model.predict(windows[validation_row : validation_row + 1])
    validation_forecast = growth_to_inflation(
        validation_growth,
        last_index[validation_row : validation_row + 1],
        prior_index[validation_row : validation_row + 1],
    )[0]
    validation_scores = metrics(
        actual_inflation[validation_row], validation_forecast
    )

    # --- Blind 2024 forecast from final observed window ---
    future_window = frame.to_numpy(dtype=np.float32)[None, -LOOKBACK:]
    future_growth = model.predict(future_window)[0]
    future_index = index[-1] * np.exp(future_growth)
    future_inflation = 100 * (future_index / index[-HORIZON:] - 1)
    dates = pd.date_range("2024-01-01", periods=HORIZON, freq="MS")
    pd.DataFrame(
        {
            "year_month": dates.strftime("%Y-%m"),
            "forecast": future_inflation,
        }
    ).to_csv(OUTPUT / "lstm_predictions.csv", index=False)

    result = {
        "model": "lstm",
        "role": "deep_learning_candidate",
        "official_submission_unchanged": "output/predictions.csv",
        "lookback": LOOKBACK,
        "horizon": HORIZON,
        "hidden_units": 24,
        "dropout": 0.30,
        "selected_epochs": selector.epochs_trained,
        "validation_year": 2023,
        "validation_metrics": validation_scores,
    }
    (OUTPUT / "lstm_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
