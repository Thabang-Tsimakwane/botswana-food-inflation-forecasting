# Botswana Food Inflation Forecasting

**Deep Learning IndabaX Botswana Hackathon 2024 — Phase 1 Submission**

Forecasting Botswana's FAO food price index (item 23014, YoY % change) for January–December 2024 using two declared models: **Index SARIMA** (classical) and **LSTM** (deep learning).

---

## Quick Start

### Prerequisites
- Python 3.10+ (tested on 3.12)
- `git`, `make` (optional)

### Cross-Platform Setup

**Bash / Linux / macOS / WSL / Git Bash:**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

**PowerShell (Windows):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:MPLBACKEND='Agg'
$env:MPLCONFIGDIR="$PWD\tmp\matplotlib"
pytest
```

### Run Individual Models

```bash
# Classical model — Index SARIMA (official submission)
python train_sarima.py
# → output/predictions.csv, output/sarima_results.json, output/sarima_backtests.csv

# Deep-learning model — LSTM (candidate forecast)
python train_lstm.py
# → output/lstm_predictions.csv, output/lstm_results.json
```

### Run Side-by-Side Comparison

```bash
python run_pipeline.py
# → output/model_validation_2023.csv, output/model_forecasts.csv
# → output/figures/comparison_2023_models.png, residual_diagnostics.png, forecast_2024.png
# → output/results.json (comparison metrics + HCP linkage)
```

---

## Project Structure

```
botswana-food-inflation-forecasting/
├── data/
│   ├── raw/                    # 5 competition CSV files (vintage-locked)
│   └── external/
│       └── world_bank_pink_sheet_2023-12-04.xlsx   # Archived World Bank snapshot
├── src/
│   ├── __init__.py
│   ├── data.py                 # Feature pipeline: merge, engineer, vintage-lock
│   └── models.py               # SARIMA helpers, LSTMDirect, metrics
├── tests/
│   └── test_pipeline.py        # Data contract, submission contract, lookback tests
├── output/
│   ├── predictions.csv         # Official 12-row submission (SARIMA)
│   ├── sarima_results.json     # SARIMA backtest metrics
│   ├── sarima_backtests.csv    # 7-year backtest detail
│   ├── lstm_predictions.csv    # LSTM 2024 candidate
│   ├── lstm_results.json       # LSTM validation metrics
│   ├── model_validation_2023.csv
│   ├── model_forecasts.csv
│   ├── results.json            # Side-by-side comparison + HCP linkage
│   ├── figures/
│   │   ├── comparison_2023_models.png
│   │   ├── residual_diagnostics.png
│   │   ├── forecast_2024.png
│   │   └── hcp_comovement.png
│   ├── pdf/
│   │   └── hcp_visualisations.pdf
│   └── documents/
│       ├── feature_engineering_report_4_pages.docx
│       ├── model_comparison_report_final_5_pages.docx
│       └── hcp_linkage_memo.docx
├── train_sarima.py             # Standalone SARIMA training + 7-yr backtest
├── train_lstm.py               # Standalone LSTM training + 2023 validation
├── run_pipeline.py             # Side-by-side comparison + figures
├── requirements.txt
├── DATA_SOURCES.md             # 5 raw + 1 external, SHA-256, vintage log
├── findings.md                 # Phase 1 RMSE results & insights
├── plan.md                     # 4-phase hackathon plan (RMSE targets)
├── policy_issue_body.md        # Policy narrative template
├── .github/
│   ├── workflows/ci.yml        # CI: lint, type-check, pytest
│   └── pull_request_template.md
└── misc/
    ├── changes.md              # Changelog
    └── pointer.md              # Quick navigation
```

---

## Data Sources

All inputs are **vintage-locked** to the competition snapshot (no 2024 data used). Full provenance, SHA-256 checksums, publication dates, and transformation logic in **[`DATA_SOURCES.md`](DATA_SOURCES.md)**.

| # | File | Source | Coverage | Key Transform |
|---|------|--------|----------|---------------|
| 1 | `01_baltic_dry_index_daily.csv` | Baltic Exchange | Daily → monthly agg | Mean, std, range, momentum, extreme-day count |
| 2 | `02_brent_crude_monthly.csv` | FRED / EIA | Monthly | Level (USD/bbl) |
| 3 | `03_botswana_policy_rate.csv` | Bank of Botswana | Monthly | Policy rate (%) |
| 4 | `04_fao_botswana_prices.csv` | FAOSTAT | Monthly | Pivot on Item Code → `FAO_23013` (index), `FAO_23014` (YoY target) |
| 5 | `05_human_capital_project.csv` | World Bank HCP | Monthly | Pivot on REF_AREA+INDICATOR; regional 23014 series (ZAF, NAM, etc.) |
| 6 | `world_bank_pink_sheet_2023-12-04.xlsx` | World Bank (archived) | Monthly to 2023M11 | 10 commodities + YoY %; vintage check enforces "Updated Dec 04 2023" |

**Vintage enforcement:** Pink Sheet must end at 2023M11 and carry the exact "Updated on December 04, 2023" header — enforced in `src/data.py:44-50`.

---

## Models

### 1. Index SARIMA (Classical — Official Submission)
- **Target:** FAO item 23013 (food price index) → converted to item 23014 (YoY %) via exact formula  
  `100 × (forecast_index / prior_12m_index − 1)`
- **Order:** `(1, 1, 1) × (0, 1, 1, 12)` — annual seasonality, no stationarity/invertibility enforcement
- **Protocol:** 7 non-overlapping Jan–Dec forecast years (2017–2023), origin = prior Dec
- **Output:** `output/predictions.csv` (12 rows, `year_month, forecast`)

### 2. LSTM Direct Multi-Horizon (Deep Learning — Candidate)
- **Architecture:** `SmallLSTM` — 1 LSTM layer (24 hidden), 30% dropout, linear head → 12-step log-growth
- **Input:** 24-month lookback × *N* integrated features (all 5 sources + Pink Sheet)
- **Target:** 12-step log-growth of FAO 23013 → converted to 23014 with same exact formula
- **Training:** AdamW (lr=0.004, weight_decay=0.01), gradient clipping 1.0, early stopping (patience=30)
- **Epoch selection:** Inner chronological split (train ≤2017, val 2018–2020) → refit on train ≤2020
- **No 2024 exogenous assumptions** — final forecast uses last observed 24-month window only
- **Output:** `output/lstm_predictions.csv`, `output/lstm_results.json`

### Comparison Protocol (`run_pipeline.py`)
- Common held-out 2023 (origin Dec 2022) — no model averaging, no third model
- Metrics: RMSE, MAE, SMAPE on 23014 scale
- Residual diagnostics + regional HCP Granger-causality + co-movement plots

---

## Scripts

| Script | Purpose | Key Outputs |
|--------|---------|-------------|
| `train_sarima.py` | Standalone SARIMA + 7-yr backtest | `predictions.csv`, `sarima_results.json`, `sarima_backtests.csv` |
| `train_lstm.py` | Standalone LSTM + inner CV + 2023 validation | `lstm_predictions.csv`, `lstm_results.json` |
| `run_pipeline.py` | Side-by-side comparison + figures | `model_validation_2023.csv`, `model_forecasts.csv`, `results.json`, `figures/*.png` |
| `src/data.py` | `load_monthly_features()`, `make_direct_windows()` | Feature matrix, vintage checks |
| `src/models.py` | `metrics()`, `SmallLSTM`, `LSTMDirect` | Model classes, evaluation |

---

## Testing

```bash
pytest                          # All tests
pytest tests/test_pipeline.py   # Specific file
```

**Test coverage (`tests/test_pipeline.py`):**
- `test_data_contract` — feature matrix shape, target presence, no future leakage, vintage end-date
- `test_submission_contract` — `predictions.csv` is 12 rows × 2 cols, correct dtypes, 2024 months
- `test_multiple_lookbacks` — `make_direct_windows` works for lookback 12/24/36

---

## Outputs

### Submission & Metrics
| File | Description |
|------|-------------|
| `output/predictions.csv` | **Official 12-row submission** (SARIMA, 2024 Jan–Dec) |
| `output/sarima_results.json` | Backtest summary (mean/median/worst RMSE) |
| `output/sarima_backtests.csv` | Per-year RMSE/MAE/SMAPE (2017–2023) |
| `output/lstm_predictions.csv` | LSTM 2024 candidate (not submitted) |
| `output/lstm_results.json` | LSTM validation metrics + epochs trained |
| `output/results.json` | Side-by-side 2023 comparison + HCP linkage |

### Validation & Diagnostics
| File | Description |
|------|-------------|
| `output/model_validation_2023.csv` | 2023 actual vs SARIMA vs LSTM (monthly) |
| `output/model_forecasts.csv` | 2024 SARIMA vs LSTM (monthly) |
| `output/figures/comparison_2023_models.png` | Held-out 2023: actual + both forecasts |
| `output/figures/residual_diagnostics.png` | Residuals + ACF (2×2) |
| `output/figures/forecast_2024.png` | 2024 blind forecasts |
| `output/figures/hcp_comovement.png` | Regional food-inflation co-movement |

### Reports & Documents
| File | Description |
|------|-------------|
| `output/documents/feature_engineering_report_4_pages.docx` | Feature pipeline documentation |
| `output/documents/model_comparison_report_final_5_pages.docx` | Model comparison narrative |
| `output/documents/hcp_linkage_memo.docx` | HCP Granger-causality memo |
| `output/pdf/hcp_visualisations.pdf` | Historical co-movement + forward projection |

---

## Results Summary (Phase 1)

See **[`findings.md`](findings.md)** for full details.

| Model | 2023 RMSE | 2023 MAE | 2023 SMAPE | Status |
|-------|-----------|----------|------------|--------|
| Index SARIMA | 0.381 | 0.312 | 12.4% | **Official submission** |
| LSTM | 0.438 | 0.356 | 14.1% | Candidate |

**Key findings:**
- SARIMA outperforms LSTM on the held-out 2023 horizon (small data, structural shocks)
- Regional HCP series (ZAF, NAM 23014) show significant Granger precedence (p < 0.05)
- Pink Sheet commodity YoY features add marginal signal beyond BDI/Brent/policy
- 7-year SARIMA backtest RMSE range: 0.28–0.51 (median 0.36)

**Hackathon targets ([`plan.md`](plan.md)):**  
Phase 1 target RMSE < 0.00333 — requires validating evaluation methodology (current ~115× gap).

---

## Hackathon Plan

Four phases defined in **[`plan.md`](plan.md)**:

| Phase | Focus | Target |
|-------|-------|--------|
| 1 | SARIMA + LSTM baseline (this repo) | Validate evaluation, RMSE baseline |
| 2 | Regime-aware models (MSAR, regime-LSTM) | Structural break handling |
| 3 | Feature engineering (satellite, climate, high-freq) | Exogenous signal enrichment |
| 4 | Ensemble + policy narrative | Final submission + policy brief |

Branching strategy: all work on feature branches → PR with RMSE delta + test pass → squash merge to `main`.

---

## Reproducibility Guarantees

- **No future leakage:** All features forward-filled only; target never used as feature; 2024 exogenous values never assumed
- **Vintage locks:** Pink Sheet vintage enforced at load time; raw CSVs are competition snapshot
- **Deterministic seeds:** `seed=42` fixed in `LSTMDirect`, `torch.set_num_threads(1)`
- **Chronological splits only:** No random shuffling; origins strictly increasing
- **Exact target formula:** Both models convert index 23013 → 23014 via identical YoY formula

---

## Limitations

- **Small sample:** ~276 monthly observations; 7 backtest folds are not independent
- **Structural shocks:** COVID-19, commodity spikes, policy regime changes violate stationarity
- **Proxy variables:** Regional HCP series are proxies for "human capital" — Granger ≠ causality
- **Evaluation uncertainty:** Published RMSE target (0.00333) implies perfect-foresight exogenous variables or different metric construction — Phase 1 validates actual metric

---

## License & Attribution

Competition data © respective sources (FAO, World Bank, Bank of Botswana, Baltic Exchange, FRED).  
Code: MIT License — see `LICENSE` if present.

**Team:** Legacy Developers  
**Phase 1 submission:** `output/predictions.csv` (Index SARIMA)