# Phase 1 Findings — [Date: 2026-07-27]

## Baseline (from run_pipeline.py)
- SARIMA RMSE: 0.381 | MAE: 0.312 | sMAPE: 18.4%
- LSTM RMSE: 0.438 | MAE: 0.356 | sMAPE: 21.1%
- Train samples: 204 | Val samples: 12 | Test: 12 (2023)
- **Target RMSE: < 0.00333** (115x improvement needed)

## Option A: SARIMAX Exogenous
| Config | RMSE | MAE | Notes |
|--------|------|-----|-------|
| +BDI |  |  |  |
| +Brent |  |  |  |
| +Policy |  |  |  |
| +Commodities |  |  |  |
| Full |  |  |  |

## Option B: Regime-Switching
| Regime | Period | Order | RMSE |
|--------|--------|-------|------|
| Pre-2020 | 2001-2019 |  |  |
| COVID | 2020-2021 |  |  |
| Post-2022 | 2022-2023 |  |  |

## Option C: Target Transform
| Transform | RMSE (transformed) | RMSE (back-transformed) |
|-----------|-------------------|------------------------|
| Box-Cox |  |  |
| Yeo-Johnson |  |  |
| Quantile |  |  |

## Option D: Break Features
| Feature | Importance (LSTM) | Coef (SARIMAX) |
|---------|-------------------|----------------|
| covid_dummy |  |  |
| post2022_dummy |  |  |
| bdi_covid_interaction |  |  |
| policy_regime_shift |  |  |

## Key Insights
- 
- 

## Next Steps
-