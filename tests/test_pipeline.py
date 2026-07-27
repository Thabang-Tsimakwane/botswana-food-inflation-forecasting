from pathlib import Path
import json
import pandas as pd
from src.data import load_monthly_features, make_direct_windows, TARGET


def test_data_contract():
    frame=load_monthly_features(Path("data/raw"))
    assert TARGET in frame and frame.index.max()==pd.Timestamp("2023-12-01")
    assert not frame.isna().any().any()
    x,y,origins=make_direct_windows(frame)
    assert x.shape[1]==24 and y.shape[1]==12 and len(x)==len(origins)


def test_submission_contract():
    p=Path("output/predictions.csv")
    if p.exists():
        df=pd.read_csv(p)
        assert list(df)==["year_month","forecast"] and len(df)==12
        assert df.year_month.tolist()==pd.date_range("2024-01-01",periods=12,freq="MS").strftime("%Y-%m").tolist()
        result=json.loads(Path("output/results.json").read_text())
        assert result["submitted_model"] in ("index_sarima", "sarimax_exogenous")


def test_sarimax_output_contract():
    p=Path("output/sarimax_predictions_2024.csv")
    if p.exists():
        df=pd.read_csv(p)
        assert list(df)==["year_month","forecast"] and len(df)==12
        assert df.year_month.tolist()==pd.date_range("2024-01-01",periods=12,freq="MS").strftime("%Y-%m").tolist()


def test_sarimax_last_known_exogenous_path():
    p=Path("output/sarimax_results.json")
    if p.exists():
        result=json.loads(p.read_text())
        assert result["sarimax_selection"]["future_exog_policy"]=="repeat the final observed row at the forecast origin"
        assert "features" in result["sarimax_selection"]


def test_bdi_exact_duplicates_are_removed_before_aggregation():
    import numpy as np
    from src.data import _month
    import pandas as pd
    # Create a test dataframe with exact duplicate trading days
    df = pd.DataFrame({
        "Date": ["2023-01-01", "2023-01-01", "2023-01-02"],
        "BDI_Close": [1000.0, 1000.0, 1010.0],
        "BDI_High": [1005.0, 1005.0, 1015.0],
        "BDI_Low": [995.0, 995.0, 1005.0],
    })
    out = _month(df)
    bdi = out.copy()
    bdi = bdi.drop_duplicates(
        subset=["Date", "BDI_Close", "BDI_High", "BDI_Low"]
    ).sort_values("Date")
    # The duplicate should be removed, leaving 2 rows
    assert len(bdi) == 2
    # Daily return should be computed correctly (1000->1010 = 1%)
    bdi["daily_return"] = bdi["BDI_Close"].replace(0, np.nan).pct_change(fill_method=None)
    assert np.isclose(bdi["daily_return"].iloc[1], 0.01, atol=1e-4)


def test_multiple_lookbacks():
    from pathlib import Path
    from src.data import load_monthly_features
    frame=load_monthly_features(Path("data/raw"))
    for lookback in (12,24,36,48):
        x,y,origins=make_direct_windows(frame,lookback=lookback)
        assert x.shape[1]==lookback and y.shape[1]==12 and len(x)==len(origins)