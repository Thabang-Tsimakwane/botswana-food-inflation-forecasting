"""Data loading and feature engineering for Botswana food inflation forecasting.

This module handles the vintage-locked data pipeline:
- Loads 5 competition CSV files + World Bank Pink Sheet (Dec 4, 2023 snapshot)
- Creates monthly features from daily BDI data
- Enforces vintage checks to prevent future data leakage
- Builds supervised learning windows for direct multi-horizon forecasting
"""
from pathlib import Path
import numpy as np
import pandas as pd

TARGET = "FAO_23014"  # Official target: FAO item 23014 (YoY % change)


def _month(df):
    """Convert daily Date column to monthly PeriodIndex timestamp."""
    out = df.copy()
    out["year_month"] = pd.to_datetime(out["Date"]).dt.to_period("M").dt.to_timestamp()
    return out


def load_monthly_features(data_dir: Path) -> pd.DataFrame:
    """Load and merge all five vintage-locked data sources into a unified feature matrix.
    
    Performs forward-filling in chronological order only - never imports future information.
    Enforces Pink Sheet vintage lock (must be Dec 4, 2023 snapshot ending 2023M11).
    
    Args:
        data_dir: Path to directory containing the 5 raw CSV files.
        
    Returns:
        DataFrame with monthly features indexed by year_month (2001-01 to 2023-12).
        
    Raises:
        ValueError: If Pink Sheet vintage check fails or target coverage is invalid.
    """
    # 1. Baltic Dry Index (daily -> monthly aggregates)
    bdi = _month(pd.read_csv(data_dir / "01_baltic_dry_index_daily.csv"))
    # Three identical trading-day rows are duplicated in the supplied file.
    # Remove exact duplicates before returns and monthly counts are calculated so
    # those days do not receive extra weight.
    bdi = bdi.drop_duplicates(
        subset=["Date", "BDI_Close", "BDI_High", "BDI_Low"]
    ).sort_values("Date")
    bdi["daily_return"] = bdi["BDI_Close"].replace(0, np.nan).pct_change(fill_method=None)
    bdi["extreme"] = bdi["daily_return"].abs().gt(0.03).astype(float)
    bm = bdi.groupby("year_month").agg(
        BDI_mean=("BDI_Close", "mean"), BDI_std=("BDI_Close", "std"),
        BDI_high=("BDI_High", "max"), BDI_low=("BDI_Low", "min"),
        BDI_first=("BDI_Close", "first"), BDI_last=("BDI_Close", "last"),
        BDI_extreme_days=("extreme", "sum"))
    # Derived monthly BDI features
    bm["BDI_cv"] = bm["BDI_std"] / bm["BDI_mean"]  # Coefficient of variation
    bm["BDI_range"] = bm.pop("BDI_high") - bm.pop("BDI_low")  # High-low range
    bm["BDI_month_return"] = bm.pop("BDI_last") / bm.pop("BDI_first") - 1  # Monthly return
    bm["BDI_momentum_3m"] = bm["BDI_mean"].pct_change(3)  # 3-month momentum
    
    # 2. Brent crude oil price (monthly)
    brent = _month(pd.read_csv(data_dir / "02_brent_crude_monthly.csv")).set_index("year_month")
    
    # 3. Botswana policy rate (monthly)
    policy = _month(pd.read_csv(data_dir / "03_botswana_policy_rate.csv")).set_index("year_month")
    
    # 4. FAO Botswana prices - pivot on Item Code
    fao = _month(pd.read_csv(data_dir / "04_fao_botswana_prices.csv"))
    fao["feature"] = "FAO_" + fao["Item Code"].astype(str)
    fao = fao.pivot_table(index="year_month", columns="feature", values="Value", aggfunc="first")
    
    # 5. Human Capital Project - regional food inflation series (23014)
    hcp = _month(pd.read_csv(data_dir / "05_human_capital_project.csv"))
    hcp["feature"] = hcp["REF_AREA"] + "_" + hcp["INDICATOR"]
    hcp = hcp.pivot_table(index="year_month", columns="feature", values="Value", aggfunc="first")
    regional = hcp[[c for c in hcp if c.endswith("23014") and not c.startswith("BWA_")]]
    
    # Merge core sources
    frame = bm.join([brent[["Brent_USD_per_barrel"]], policy[["policy_rate"]], fao, regional], how="outer")
    
    # 6. World Bank Pink Sheet (external, vintage-locked to Dec 4, 2023)
    external_dir = data_dir.parent / "external"
    pink_sheet = external_dir / "world_bank_pink_sheet_2023-12-04.xlsx"
    if pink_sheet.exists():
        raw = pd.read_excel(pink_sheet, sheet_name="Monthly Prices", header=None)
        update_note = str(raw.iloc[3, 0])
        # Vintage enforcement: must match exact Dec 4, 2023 snapshot
        if update_note != "Updated on December 04, 2023":
            raise ValueError(f"Unexpected Pink Sheet vintage: {update_note}")
        ext = pd.read_excel(pink_sheet, sheet_name="Monthly Prices", header=4)
        ext = ext.rename(columns={ext.columns[0]: "Date"})
        # Filter to YYYYMXX format
        ext = ext[ext["Date"].astype(str).str.fullmatch(r"\d{4}M\d{2}")].copy()
        # Must end at 2023M11 (no 2024 data)
        if ext["Date"].max() != "2023M11":
            raise ValueError("Archived Pink Sheet must end at 2023M11")
        ext["Date"] = pd.to_datetime(ext["Date"].str.replace("M", "-"), format="%Y-%m")
        ext = ext.set_index("Date").sort_index()
        ext.columns = [str(column).strip() for column in ext.columns]
        # Select key commodities
        selected = ["Maize", "Sorghum", "Rice, Thai 5%", "Wheat, US SRW", "Palm oil",
                    "Soybeans", "Sugar, world", "DAP", "Urea", "Potassium chloride **"]
        ext = ext[[c for c in selected if c in ext]].replace("â€¦", np.nan).apply(pd.to_numeric, errors="coerce")
        ext.columns = ["WB_" + c.replace(" ", "_").replace(",", "").replace("*", "") for c in ext]
        # Add 12-month YoY % changes
        ext = pd.concat([ext, ext.pct_change(12, fill_method=None).add_suffix("_yoy") * 100], axis=1)
        # Stable policy-facing aliases decouple the model contract from the
        # World Bank workbook's variety-specific labels.
        ext["WB_Wheat_yoy"] = ext["WB_Wheat_US_SRW_yoy"]
        ext["WB_Rice_yoy"] = ext["WB_Rice_Thai_5%_yoy"]
        frame = frame.join(ext, how="left")
    
    # Final cleaning: forward-fill chronologically, drop NaN, restrict to 2001-2023
    frame = frame.sort_index().loc["2001-01-01":"2023-12-01"].ffill().dropna()
    
    # Import ban indicator (2022-2023)
    frame["import_ban"] = ((frame.index >= "2022-01-01") & (frame.index <= "2023-12-01")).astype(float)
    
    # Optional BWP/ZAR exchange rate
    currency = external_dir / "bwp_zar_monthly.csv"
    if currency.exists():
        rates = _month(pd.read_csv(currency)).set_index("year_month")
        value_column = next((c for c in rates if c not in {"Date", "year_month"}), None)
        if value_column is None:
            raise ValueError("bwp_zar_monthly.csv must contain a numeric rate column")
        frame["BWP_ZAR"] = pd.to_numeric(rates[value_column], errors="raise").reindex(frame.index).ffill()
        if frame["BWP_ZAR"].isna().any():
            raise ValueError("BWP/ZAR data must cover the model period")
    
    # Final validation
    if frame.index.max() != pd.Timestamp("2023-12-01") or TARGET not in frame:
        raise ValueError("Input coverage or target is invalid")
    return frame


def make_direct_windows(frame, lookback=24, horizon=12):
    """Create supervised learning windows for direct multi-horizon forecasting.
    
    Each sample uses 'lookback' months of features to predict 'horizon' months ahead.
    Target is FAO_23014 (YoY food inflation). No random shuffling - chronological only.
    
    Args:
        frame: Feature matrix from load_monthly_features().
        lookback: Number of months of history to use as input (default 24).
        horizon: Forecast horizon in months (default 12).
        
    Returns:
        Tuple of (X, y, origins):
        - X: np.ndarray [n_samples, lookback, n_features]
        - y: np.ndarray [n_samples, horizon] (target values)
        - origins: pd.DatetimeIndex of forecast origin dates
    """
    values = frame.to_numpy(dtype=np.float32)
    target_idx = frame.columns.get_loc(TARGET)
    xs, ys, origins = [], [], []
    for end in range(lookback, len(frame) - horizon + 1):
        xs.append(values[end-lookback:end])
        ys.append(values[end:end+horizon, target_idx])
        origins.append(frame.index[end-1])
    return np.stack(xs), np.stack(ys), pd.DatetimeIndex(origins)