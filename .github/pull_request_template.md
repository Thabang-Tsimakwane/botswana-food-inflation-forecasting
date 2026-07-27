## RMSE Impact
- Baseline SARIMA RMSE: 0.381
- This PR RMSE: 
- Delta (improvement): 

## Tests
- [ ] `pytest tests/` passes
- [ ] `python run_pipeline.py` runs without error
- [ ] `output/results.json` valid with new metrics

## Policy Alignment
- [ ] Model interpretable for BoB MPC (impulse responses available)
- [ ] No look-ahead bias (all exogenous assumptions documented)
- [ ] Exogenous assumptions documented in PR description

## Checklist
- [ ] Type hints added for new public methods
- [ ] Docstrings for new classes/functions
- [ ] No hardcoded dates (use config)
- [ ] Branch name follows convention: `feature/...` or `policy/...`

## Exogenous Assumptions (if applicable)
| Variable | 2024 Assumption | Source |
|----------|----------------|--------|
| BDI | | |
| Brent | | |
| Policy Rate | | |
| Commodities | | |