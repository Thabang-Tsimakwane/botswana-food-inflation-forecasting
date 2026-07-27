"""Pitch-safe entry point: run both models and print the key scenario table."""

from __future__ import annotations

import time

import pandas as pd

from run_phase2 import OUT, run


def main() -> None:
    started = time.perf_counter()
    print("Running Index SARIMA, LSTM, uncertainty and scenario bridge...")
    result = run(bootstrap_samples=100, print_results=False)
    scenario = pd.read_csv(OUT / "scenario_hormuz.csv")
    summary = (
        scenario.groupby("model")
        .agg(
            annual_mean=("forecast", "mean"),
            peak=("forecast", "max"),
            lower_min=("lower", "min"),
            upper_max=("upper", "max"),
        )
        .round(3)
    )
    print("\nMandatory Strait of Hormuz stress")
    print(summary.to_string())
    print(
        "\nMethod boundary:",
        result["methodological_boundary"],
    )
    print(f"\nCompleted in {time.perf_counter() - started:.1f} seconds.")


if __name__ == "__main__":
    main()
