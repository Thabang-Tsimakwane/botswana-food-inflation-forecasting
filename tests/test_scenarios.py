"""Tests for scenario analysis module."""
from pathlib import Path
import pandas as pd
import numpy as np
from src.scenarios import run_all_scenarios


def test_scenario_runs():
    """Test that scenario analysis runs and produces expected outputs."""
    results = run_all_scenarios(Path("output"))
    assert "classical" in results
    assert "deep_learning" in results
    assert "hormuz" in results["classical"]
    assert "sa_el_nino" in results["classical"]
    assert len(results["classical"]["hormuz"]["forecast"]) == 12
    assert results["classical"]["hormuz"]["hcp"]["additional_stunted_children_u5"] >= 0
    assert "baseline" in results["classical"]
    assert len(results["classical"]["baseline"]) == 12


def test_scenario_outputs_exist():
    """Test that all expected CSV files are created."""
    output_files = [
        "output/scenario_hormuz.csv",
        "output/scenario_sa_el_nino.csv",
        "output/scenario_baseline.csv",
        "output/sensitivity_tornado.csv",
        "output/hcp_impact_scenarios.csv",
    ]
    for f in output_files:
        assert Path(f).exists(), f"Missing output file: {f}"


def test_scenario_hormuz_structure():
    """Test Hormuz scenario CSV structure."""
    df = pd.read_csv("output/scenario_hormuz.csv")
    expected_cols = [
        "year_month", "index_sarima_baseline", "sarimax_scenario",
        "sarimax_ci80_lower", "sarimax_ci80_upper", "sarimax_ci95_lower", "sarimax_ci95_upper",
        "lstm_baseline", "lstm_scenario",
    ]
    assert list(df.columns) == expected_cols
    assert len(df) == 12
    # Forecasts should be in reasonable range (0-20% YoY)
    assert df["index_sarima_baseline"].between(0, 20).all()
    assert df["sarimax_scenario"].between(0, 20).all()
    assert df["lstm_baseline"].between(0, 20).all()
    assert df["lstm_scenario"].between(0, 20).all()
    # CIs should be ordered correctly
    assert (df["sarimax_ci80_lower"] <= df["sarimax_ci80_upper"]).all()
    assert (df["sarimax_ci95_lower"] <= df["sarimax_ci95_upper"]).all()


def test_scenario_sa_el_nino_structure():
    """Test SA + El Niño scenario CSV structure."""
    df = pd.read_csv("output/scenario_sa_el_nino.csv")
    expected_cols = [
        "year_month", "index_sarima_baseline", "sarimax_scenario",
        "sarimax_ci80_lower", "sarimax_ci80_upper", "sarimax_ci95_lower", "sarimax_ci95_upper",
        "lstm_baseline", "lstm_scenario",
    ]
    assert list(df.columns) == expected_cols
    assert len(df) == 12
    assert df["index_sarima_baseline"].between(0, 20).all()
    assert df["sarimax_scenario"].between(0, 20).all()
    assert df["lstm_baseline"].between(0, 20).all()
    assert df["lstm_scenario"].between(0, 20).all()


def test_sensitivity_tornado_structure():
    """Test sensitivity tornado CSV structure."""
    df = pd.read_csv("output/sensitivity_tornado.csv")
    assert list(df.columns) == [
        "scenario", "variable", "shock_multiplier", "applied_shock_pct", "peak_food_inflation_yoy"
    ]
    # Should have 2 scenarios × multiple variables × 4 multipliers
    assert len(df) > 0
    assert set(df["scenario"].unique()) == {"hormuz", "sa_el_nino"}
    assert set(df["shock_multiplier"].unique()) == {0.8, 0.9, 1.1, 1.2}


def test_hcp_impact_structure():
    """Test HCP impact CSV structure."""
    df = pd.read_csv("output/hcp_impact_scenarios.csv")
    assert list(df.columns) == [
        "scenario", "peak_food_inflation_delta_pp", "namibia_spillover_delta_pp",
        "additional_stunting_percentage_points", "additional_stunted_children_u5",
        "stunting_elasticity_source"
    ]
    assert len(df) == 2
    assert list(df["scenario"]) == ["hormuz", "sa_el_nino"]
    assert df["additional_stunted_children_u5"].ge(0).all()


def test_baseline_structure():
    """Test baseline CSV structure."""
    df = pd.read_csv("output/scenario_baseline.csv")
    assert list(df.columns) == ["year_month", "index_sarima_baseline", "lstm_baseline"]
    assert len(df) == 12
    assert df["index_sarima_baseline"].between(0, 20).all()
    assert df["lstm_baseline"].between(0, 20).all()