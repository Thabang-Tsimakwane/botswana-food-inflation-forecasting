# Botswana Food-Inflation Forecasting

Leakage-safe Phase 1 submission for the IndabaX Botswana 2026 hackathon. It forecasts Botswana's monthly food-price inflation (FAO item 23014) for January-December 2024 using exactly two required approaches: Index SARIMA as the single classical model and a compact LSTM as the single deep-learning model. The retained external predictor is an archived World Bank Pink Sheet snapshot updated 4 December 2023, with food and fertilizer observations through November 2023.

## Method

SARIMA models the observed Botswana food-price index with explicit annual seasonality. The LSTM maps the previous 24 months of integrated features directly to 12 future index-growth values. This direct design means the 2024 run never assumes unknown 2024 BDI, Brent, policy-rate, commodity, or regional values. The feature pipeline integrates all five supplied datasets plus the period-matched World Bank snapshot. December 2023 commodity values are explicitly carried forward from November because that was the latest observation in the archived release.

The common final comparison forecasts the unseen January-December 2023 horizon. No rows are shuffled. Index SARIMA uses order `(1,1,1)` and seasonal order `(0,1,1,12)` on food-price index 23013, then derives target 23014 with the exact year-on-year formula. The improved LSTM uses all integrated datasets through a 24-month input window and predicts 12 log-growth values for index 23013; these are converted to index levels and then to target 23014 with the same exact formula. It uses 24 hidden units, 30% dropout, AdamW weight decay, gradient clipping, and an epoch count selected on an earlier chronological validation period. No third model or blend is part of the declared comparison.

## Reproduce

Requires Python 3.12 (3.10+ should work).

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
$env:MPLBACKEND='Agg'
$env:MPLCONFIGDIR="$PWD\tmp\matplotlib"
.venv\Scripts\python run_pipeline.py
.venv\Scripts\python evaluate_improvements.py
.venv\Scripts\python generate_word_reports.py
.venv\Scripts\python -m pytest
```

`run_pipeline.py` trains and compares only Index SARIMA and LSTM; it writes their audit forecasts but never overwrites the leaderboard file. `evaluate_improvements.py` runs the seven-year SARIMA audit and reproduces the selected submission forecast. No model average is submitted. `generate_word_reports.py` creates the rubric-aligned Word documents under `output/documents/`. The raw inputs live in `data/raw/`; no 2024 macro values are used.

Every retained source, its publication vintage, coverage, transformation, and checksum is recorded in [`DATA_SOURCES.md`](DATA_SOURCES.md).

## Outputs

- `output/predictions.csv`: exact two-column, 12-row submission
- `output/lstm_candidate_predictions.csv`: audit-only LSTM candidate, never submitted
- `output/model_forecasts.csv`: both model forecasts for auditability
- `output/results.json`: model metrics and linkage statistics
- `output/documents/feature_engineering_report_4_pages.docx`
- `output/documents/feature_variable_justification.docx`
- `output/documents/model_comparison_report_final_5_pages.docx`
- `output/documents/hcp_linkage_memo.docx`
- `output/figures/`: validation, 2024 forecast, and regional linkage visuals

## Limitations

The dataset is small and includes structural shocks. Overlapping validation windows are not independent, so metrics quantify recent-origin performance rather than a definitive future guarantee. Cross-country price indicators are proxies for the supplied "human capital" dataset; statistical association and Granger precedence do not prove causality.
