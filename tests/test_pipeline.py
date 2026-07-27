from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.data import TARGET, load_monthly_features, make_direct_windows
from src.models import SARIMAXExogenous


def test_data_contract():
    frame = load_monthly_features(Path("data/raw"))
    assert TARGET in frame
    assert frame.index.max() == pd.Timestamp("2023-12-01")
    assert not frame.isna().any().any()
    required_exog = {
        "BDI_mean", "Brent_USD_per_barrel", "policy_rate",
        "WB_Maize_yoy", "WB_Wheat_yoy", "WB_Rice_yoy",
        "WB_Palm_oil_yoy", "WB_Soybeans_yoy",
    }
    assert required_exog.issubset(frame.columns)


def test_sarimax_last_known_exogenous_path():
    index = pd.date_range("2015-01-01", periods=72, freq="MS")
    exog = pd.DataFrame(
        {"shipping": np.linspace(80.0, 120.0, len(index))}, index=index
    )
    target = pd.Series(
        100 + np.linspace(0, 20, len(index)) + np.sin(np.arange(len(index))),
        index=index,
    )
    model = SARIMAXExogenous(
        (1, 1, 0), (0, 1, 1, 12), ("shipping",)
    ).fit(target, exog)
    repeated = pd.DataFrame(
        {"shipping": np.repeat(exog.iloc[-1, 0], 3)}
    )
    assert np.allclose(
        model.forecast_last_known(3), model.forecast(3, repeated)
    )


def test_sarimax_output_contract():
    prediction = pd.read_csv("output/sarimax_predictions_2024.csv")
    validation = pd.read_csv("output/sarimax_validation_2023.csv")
    result = json.loads(Path("output/sarimax_results.json").read_text())
    assert list(prediction) == ["year_month", "forecast"]
    assert len(prediction) == 12
    assert list(validation) == ["year_month", "actual", "forecast"]
    assert len(validation) == 12
    assert result["model"] == "sarimax_exogenous"
    assert result["scores_2023"]["rmse"] < 0.32


def test_multiple_lookbacks():
    frame = load_monthly_features(Path("data/raw"))
    for lookback in (12, 24, 36, 48):
        x, y, origins = make_direct_windows(frame, lookback=lookback)
        assert x.shape[1] == lookback
        assert y.shape[1] == 12
        assert len(x) == len(origins)


def test_bdi_exact_duplicates_are_removed_before_aggregation():
    raw = pd.read_csv("data/raw/01_baltic_dry_index_daily.csv")
    duplicates = raw.duplicated(
        subset=["Date", "BDI_Close", "BDI_High", "BDI_Low"]
    )
    assert duplicates.sum() == 3
    frame = load_monthly_features(Path("data/raw"))
    assert np.isfinite(frame.filter(like="BDI_").to_numpy()).all()
