# GlobalTrade Intelligence AI
# V1 Strategy Decision Record

**Status:** Selected research baseline — pending live forward validation  
**Instrument:** XAU/USD  
**Decision date:** 2026-12-18

---

## 1. Purpose

This document is the single source of truth for the initial
GlobalTrade V1 trading-strategy decisions.

It records:
- Selected model for SHORT predictions.
- Current LONG strategy decision.
- Historical model comparisons.
- Vantage MT5 market-data research.
- Conditions required before live deployment.

The purpose is to stop unnecessary model experimentation and
move toward engineering a reliable market-intelligence system.

## 2. Final Strategy Decisions

### SHORT: Standalone TCN

**Decision: SELECTED AS THE INITIAL SHORT MODEL CANDIDATE.**

Reported historical evaluation:

| Metric | Result |
|---|---:|
| Executed trades | 123 |
| Win rate | 55.28% |
| Simulated net P&L | +$370.17 |
| Profit factor | 1.5781 |
| Maximum drawdown | -$158.46 |
| ROC-AUC | 0.6054 |

These results are historical research evidence.
They do not guarantee future profitability.

The TCN must be made reproducible through a saved model,
consistent feature preprocessing, and a tested inference pipeline.

### LONG: No production model selected yet

**Decision: KEEP LONG DISABLED IN THE INITIAL LIVE SYSTEM.**

The Vantage MT5 research showed positive average LONG
price movement over selected holding periods:

| Holding period | Average P&L per oz |
|---|---:|
| 5 minutes | +$0.55226 |
| 10 minutes | +$1.50922 |
| 15 minutes | +$2.12871 |

The calculations used bid prices for exits and ask prices
for entries, so the quoted spread was included.

However:
- Observations overlap in time.
- They are not independent trading signals.
- They do not establish predictive entry quality.
- Additional commission and slippage were not included.
- The sample covers only approximately 30 minutes.

Therefore, these findings are market-behaviour research,
not proof of a profitable LONG trading strategy.

The original Vantage data must be preserved.

## 3. Model Comparison

The documented comparison included individual model
experiments and a TCN + TFT-inspired ensemble.

| Model | Trades | Win rate | Net P&L |
|---|---:|---:|---:|
| TCN | 123 | 55.28% | +$370.17 |
| TCN + TFT-inspired | 115 | 50.43% | +$297.71 |
| LSTM | 146 | 47.26% | +$204.65 |
| TFT-inspired | 81 | 46.91% | +$148.21 |

Decision:
- Retain standalone TCN as the selected SHORT candidate.
- Retain the ensemble as research evidence.
- Do not assume that adding models improves performance.
- Do not deploy the ensemble instead of TCN based on this comparison.

These figures belong to the reported historical experiment.
They must be reproduced before being treated as verified
production performance.

## 4. Vantage MT5 Research Data

Main dataset:

`data/raw/vantage/xauusd_mt5_ticks_20261217_203120.csv`

Additional datasets:

`data/raw/vantage/xauusd_quotes_20261217_172428.csv`

`data/raw/vantage/xauusd_quotes_20261217_173331.csv`

The main dataset contains 10,870 observations, excluding
the CSV header.

The data includes:
- UTC timestamps
- XAUUSD bid prices
- XAUUSD ask prices
- Spread
- Tick timestamps

The data is retained for:
- Spread analysis
- Execution-cost research
- Market microstructure research
- Future LONG strategy validation

Do not overwrite or modify the original raw data.

## 5. Production Architecture Decision

Initial V1 architecture:

1. Live XAUUSD market-data ingestion.
2. Market-data validation and feature processing.
3. SHORT TCN prediction service.
4. LONG prediction disabled until independently validated.
5. Unified decision and risk-management engine.
6. Execution-cost calculations.
7. Paper-trading simulator.
8. Performance monitoring and logging.
9. FastAPI service.
10. Docker deployment.

No automatic real-money trading is enabled at this stage.

## 6. LONG Acceptance Criteria

A future LONG model must demonstrate:

1. Reproducible training and inference.
2. Chronological out-of-sample evaluation.
3. No future-data leakage.
4. Positive results after spread, commission and slippage.
5. Non-overlapping realistic trade execution.
6. Acceptable drawdown and risk-adjusted performance.
7. Forward paper-trading confirmation.

Positive average price movement alone is not sufficient.

## 7. SHORT Acceptance Criteria

Before the TCN is used in live paper trading:

1. Reproduce the reported evaluation.
2. Save the trained model and feature configuration.
3. Verify identical preprocessing during training and inference.
4. Test predictions on unseen live market data.
5. Account for spread, commission and slippage.
6. Monitor prediction quality and execution outcomes.
7. Define model failure and disable conditions.

## 8. Engineering Principles

- Preserve historical research and raw datasets.
- Avoid unnecessary model experimentation.
- Do not promote models without independent evaluation.
- Separate research, validation and production components.
- Never use future information in live predictions.
- Include execution costs in strategy evaluation.
- Prefer reliability, reproducibility and risk controls
  over model complexity.
- Do not promise guaranteed returns.

## 9. Final V1 Decision

| Direction | Decision |
|---|---|
| SHORT | Standalone TCN selected candidate |
| LONG | Disabled pending validation |
| TCN + TFT | Research comparison |
| Vantage MT5 | Retain as market and execution research |
| Live execution | Paper trading only |

**Next engineering phase: build the reproducible live-market
prediction and paper-trading system.**
