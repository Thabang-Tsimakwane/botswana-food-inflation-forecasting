

## Method

SARIMAX models the observed Botswana food-price index with explicit annual
seasonality and Botswana import-cost drivers. The candidate pool covers Baltic
Dry Index shipping conditions, Brent, the policy rate, and World Bank maize,
wheat, rice, palm-oil, and soybean price changes. For a genuine multi-month
forecast, every exogenous driver is held at its final value observed at the
forecast origin; realised values from the forecast horizon are never read.
The LSTM maps the previous 24 months of integrated features directly to 12
future index-growth values.

The common final comparison forecasts the unseen January-December 2023
horizon. No rows are shuffled. Earlier stationarity diagnostics pre-specified
seasonal order `(0,1,1,12)`. A pre-2023 rolling grid over non-seasonal order,
seasonal-order sensitivity, and exogenous subsets selects SARIMAX
`(1,1,0)(0,1,1,12)` with `BDI_mean`. It then derives target 23014 with the exact
year-on-year formula. The full grid is saved to
`output/sarimax_grid_search.csv`; the 2023 holdout is not used for selection.

## Reproduce

Requires Python 3.12 (3.10+ should work).

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
$env:MPLBACKEND='Agg'
$env:MPLCONFIGDIR="$PWD\tmp\matplotlib"
.venv\Scripts\python -m pytest
```

The first clean installation downloads PyTorch and may take several minutes.
Run installation before the live pitch rather than during the three-minute
code-demo segment.

### Classical model — import-cost SARIMAX

Run the standalone classical model, its seven-year backtest, and the official
12-row submission forecast:

```powershell
.venv\Scripts\python train_sarima.py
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

`run_pipeline.py` trains and compares import-cost SARIMAX and LSTM. Unknown
future exogenous values are repeated from the final observed row. No model
average or third model is used.

### Publication-lagged SARIMAX robustness experiment

Because the 2023 score has already been observed, further tuning must not call
2023 an untouched holdout. Run the separate second-stage experiment with:

```powershell
.venv\Scripts\python tune_sarimax.py
```

It shifts every candidate driver by one month, tests log and year-on-year
transformations, a BDI–Brent interaction, compact policy subsets, and four
non-seasonal orders. Selection uses four expanding 12-month forecasts covering
2019–2022. The frozen winner—lagged log BDI, lagged log Brent, and their
interaction—scores `0.33463` on the retrospective 2023 benchmark. This does not
beat the primary model's `0.31867`, so it is retained as a robustness check and
does not replace the declared SARIMAX. Full results are written to
`output/sarimax_tuning_grid.csv` and `output/sarimax_tuning_results.json`.

### Run the Phase 2 stress tests

Run the production refit, 95% uncertainty intervals, both required scenario
paths, the empirical transmission bridge, and one-way sensitivity grids:

```powershell
.venv\Scripts\python run_phase2.py
```

For the timed pitch, use the compact entry point:

```powershell
.venv\Scripts\python run_live_demo.py
```

The live script still trains and executes both declared models. It uses 100
moving-block bootstrap replications instead of the report workflow's 400 so it
finishes predictably during the live demonstration.

## Phase 2 methodology

The Phase 1 models do not assume unknown 2024 driver values. Consequently,
neither model can natively ingest a future Strait of Hormuz path: Index SARIMA
is univariate, while the direct LSTM maps the final 24 observed months to all
12 future values.

Phase 2 therefore uses a transparent common stress-transmission overlay:

1. SARIMA and LSTM each produce their genuine 2024 baseline.
2. A sign-constrained ridge response bridge is fitted on historical
   year-on-year movements in the Botswana food index, Brent, BDI, and a global
   food commodity basket.
3. The quantified scenario shocks are converted to twelve horizon-specific
   index-growth adjustments.
4. The same adjustment is applied to both baselines, preserving the models'
   different starting forecasts.
5. Moving-block bootstrap estimates scenario-transmission uncertainty.

This is an associative stress test, not a structural causal model. It does not
claim that SARIMA directly uses Brent or that the estimated coefficients prove
causality.

Two scenarios are included:

- Mandatory Strait of Hormuz disruption: Brent +55%, BDI -30%, global food
  basket +18%.
- Regional drought and staple shock: Brent +10%, BDI +5%, global food basket
  +25%.

One-way sensitivity tables vary the Brent, BDI, and food shock magnitudes so
the team can answer live counterfactual questions.

Every retained source, its publication vintage, coverage, transformation, and checksum is recorded in [`DATA_SOURCES.md`](DATA_SOURCES.md).

## Outputs

- `output/predictions.csv`: exact two-column, 12-row submission
- `output/documents/feature_engineering_report_4_pages.docx`
- `output/documents/model_comparison_report_final_5_pages.docx`
- `output/documents/hcp_linkage_memo.docx`
- `output/pdf/hcp_visualisations.pdf`: historical co-movement and forward projection
- `output/phase2_baseline_forecasts.csv`: model baselines with 95% intervals
- `output/scenario_hormuz.csv`: mandatory scenario for both models
- `output/scenario_regional_drought.csv`: self-designed scenario for both models
- `output/scenario_sensitivity.csv`: live one-way sensitivity grid
- `output/phase2_results.json`: diagnostics, assumptions and result summaries
- `output/pdf/phase2_scenario_analysis.pdf`: five-page scenario report
- `output/pdf/phase2_policy_brief.pdf`: six-page ministerial policy brief
- `output/presentations/phase2_pitch_deck.pptx`: twelve-slide editable deck
- `output/pdf/phase2_pitch_deck.pdf`: twelve-slide submission PDF

## Limitations

The dataset is small and includes structural shocks. Overlapping validation windows are not independent, so metrics quantify recent-origin performance rather than a definitive future guarantee. Cross-country price indicators are proxies for the supplied "human capital" dataset; statistical association and Granger precedence do not prove causality.

Scenario estimates inherit those limitations. The response bridge measures
historical association and deliberately constrains external pass-through signs
for stress-testing stability. Wide intervals should be treated as decision
ranges, not promises. Policy costings in the Phase 2 brief are transparent
planning envelopes and require procurement and beneficiary-list validation
before implementation.
