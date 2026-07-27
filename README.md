# Botswana Food Inflation Forecasting — SARIMAX

This working tree now contains the primary import-cost SARIMAX model only. Phase 2 scenario analysis, reports, presentations, experimental tuning, and their previous outputs are preserved under `phase2_archive/`.

## Selected model

- Model: `SARIMAXExogenous`
- Order: `(1,1,0)`
- Seasonal order: `(0,1,1,12)`
- Selected exogenous feature: `BDI_mean`
- Future exogenous policy: repeat the last value observed at the forecast origin
- January–December 2023 RMSE: `0.3186714933`

The candidate search considered BDI shipping measures, Brent, Botswana's policy rate, and World Bank maize, wheat, rice, palm-oil, and soybean price changes. The pre-2023 selection procedure retained `BDI_mean`.

## Active outputs

Only primary SARIMAX artifacts are kept in `output/`:

- `sarimax_predictions_2024.csv`: 12 monthly forecasts
- `sarimax_validation_2023.csv`: actual and predicted 2023 values
- `sarimax_results.json`: selected specification and evaluation metrics

## Reproduce and test

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python run_pipeline.py
```


