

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
.venv\Scripts\python -m pytest
```

### Classical model - Index SARIMA

Run the standalone classical model, its seven-year backtest, and the official
12-row submission forecast:

```powershell
.venv\Scripts\python evaluate_improvements.py
```

This writes `output/predictions.csv` and `output/sarima_results.json`.

### Deep-learning model - LSTM

Run the standalone LSTM training, chronological 2023 validation, and blind
2024 candidate forecast:

```powershell
.venv\Scripts\python train_lstm.py
```

This writes `output/lstm_predictions.csv` and `output/lstm_results.json`. It
does not overwrite the official SARIMA submission.

### Run the side-by-side comparison

```powershell
.venv\Scripts\python run_pipeline.py
```

`run_pipeline.py` trains and compares only Index SARIMA and LSTM. No model
average or third model is used. The raw inputs live in `data/raw/`; no 2024
macro values are used.

Every retained source, its publication vintage, coverage, transformation, and checksum is recorded in [`DATA_SOURCES.md`](DATA_SOURCES.md).

## Outputs

- `output/predictions.csv`: exact two-column, 12-row submission
- `output/documents/feature_engineering_report_4_pages.docx`
- `output/documents/model_comparison_report_final_5_pages.docx`
- `output/documents/hcp_linkage_memo.docx`
- `output/pdf/hcp_visualisations.pdf`: historical co-movement and forward projection

## Limitations

The dataset is small and includes structural shocks. Overlapping validation windows are not independent, so metrics quantify recent-origin performance rather than a definitive future guarantee. Cross-country price indicators are proxies for the supplied "human capital" dataset; statistical association and Granger precedence do not prove causality.
