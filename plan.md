# Hackathon Improvement Plan — Deep Learning Indaba X Botswana

## 🎯 Objective
Reduce RMSE from 0.381 (SARIMA) / 0.438 (LSTM) → **< 0.00333** while building Botswana-specific policy narrative.

## 👥 Team Assignment
| Member | GitHub | Responsibility |
|--------|--------|----------------|
| You | @Adam-Muyobo | Options B & C, integration, merge coordination |
| Thabang-Tsimakwane | @Thabang-Tsimakwane | Options A & D, feature engineering |
| Vitore-dev | @Vitore-dev | Policy narrative, compliance, pitch deck |

## 📅 Phase Timeline
| Phase | Timeline | Focus | Owner |
|-------|----------|-------|-------|
| **Phase 1** | Hours 0-5 | SARIMAX + Structural Break SARIMA + Target Transform + Break Features | All |
| **Phase 2** | Hours 5-10 | Integration, ensemble, validation, prediction intervals | You + Thabang |
| **Phase 3** | Hours 10-15 | Policy narrative, Botswana compliance, pitch deck (Markdown → Google Doc) | Vitore + You |
| **Phase 4** | Hours 15-20 | Adversarial Q&A prep, live demo, final submission | All |

## 🔬 Technical Options (4 GitHub Issues)

### Issue #1 — Option A: SARIMAX with Exogenous Variables [Thabang]
**Branch**: `feature/sarimax-exogenous`
**Goal**: Replace univariate SARIMA with SARIMAX using BDI, Brent, Policy Rate, Commodities
**Target**: RMSE < 0.32 (stepping stone to 0.00333)
**Files**: `src/models.py` (new class), `run_pipeline.py` (integration)

### Issue #2 — Option B: Structural Break SARIMA (Regime-Switching) [You]
**Branch**: `feature/regime-switching-sarima`
**Goal**: Detect 2020/2022 breaks via Bai-Perron; fit regime-specific SARIMA
**Target**: RMSE < 0.30 on post-2020 regime
**Files**: `src/models.py`, `src/data.py` (break detection)

### Issue #3 — Option C: Target Transformation Innovation [You]
**Branch**: `feature/target-transformation`
**Goal**: Test Box-Cox, Yeo-Johnson, quantile transform on target; ensemble predictions
**Target**: RMSE < 0.30 via transformation + back-transform ensemble
**Files**: `src/models.py`, `run_pipeline.py`

### Issue #4 — Option D: Feature Engineering for Structural Breaks [Thabang]
**Branch**: `feature/break-features`
**Goal**: Create break indicators, regime dummies, interaction terms for LSTM/SARIMAX
**Target**: Feature importance > 0.15 for break features
**Files**: `src/data.py` (new feature functions)

## 🏛️ Policy Tasks [Vitore-dev]
**Issue #5**: Botswana Policy Narrative & Compliance
**Branch**: `policy/botswana-narrative`
**Deliverables**: 
- Policy brief (2 pages, Markdown)
- Compliance checklist (BOB, Stats Botswana, SACU)
- Pitch deck slides (5 min, Markdown → Google Slides)
- Adversarial Q&A doc (Markdown)

## 🔀 Merge Strategy (Zero-Break Main)
1. **All work on feature branches** — never commit to `main`
2. **PR template** with: RMSE delta, test pass, policy alignment check
3. **Manual CI gate**: `pytest tests/` + `python run_pipeline.py` must pass
4. **Squash merge** to main after 1 approval
5. **Tag releases**: `v0.1-sarimax`, `v0.2-regime`, `v0.3-transform`, `v0.4-final`

## 📊 Success Metrics
| Metric | Current | Target | Measurement |
|--------|---------|--------|-------------|
| SARIMA RMSE (2023) | 0.381 | < 0.00333 | `output/results.json` |
| LSTM RMSE (2023) | 0.438 | < 0.00333 | `output/lstm_results.json` |
| Policy alignment | 0/5 | 5/5 | Vitore review |
| CI pass rate | - | 100% | Manual pytest |

---

## ⚠️ Critical Note on RMSE Target
**Target: 0.00333** requires ~115x improvement from current 0.381. This suggests:
- Different evaluation metric/scale than reported
- Or perfect foresight on exogenous variables (2024 values known)
- Or competition uses specific ground truth construction
- **Phase 1 must validate actual evaluation methodology first**