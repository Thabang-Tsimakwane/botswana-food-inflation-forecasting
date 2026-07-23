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
        result=json.loads(Path("output/sarima_results.json").read_text())
        assert result["selected_model"]=="index_sarima"


def test_multiple_lookbacks():
    frame=load_monthly_features(Path("data/raw"))
    for lookback in (12,24,36,48):
        x,y,origins=make_direct_windows(frame,lookback=lookback)
        assert x.shape[1]==lookback and y.shape[1]==12 and len(x)==len(origins)
