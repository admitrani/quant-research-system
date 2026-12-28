# v1 validation revision

The original v1 research compared 3 classifiers and screened 24 hyperparameter configurations across 10 expanding test windows on a frozen BTC/USDT data snapshot. Its historical results remain in the original Git revision linked from the README. Two methodological issues were identified during a later audit.

1. **Label availability at training boundaries.** Gold uses the close price three source observations ahead to construct each binary label. Merely separating row timestamps did not ensure that a training label was known when testing began. The current split purges training rows whose third subsequent available Gold observation reaches or crosses the test start. This rule is conservative if Gold has omitted invalid source rows, and handles market-data gaps without assuming observations occur exactly one hour apart. The scaler and model fit only the remaining training rows.
2. **Model selection and evaluation reuse.** Previously, the candidate configuration had been chosen using the same walk-forward dates later used in the execution backtest. The current pipeline reserves the final two complete windows before model selection. The first eight windows drive model ranking and the 24-configuration sensitivity study; the final selection rows are also purged when their labels would reach the reserved period. The fixed selected configuration is retrained with only mature labels for each reserved window, and the ML, EMA and buy-and-hold backtests use identical evaluation dates.

The later dates were already examined during the original research. Consequently, this is a corrected **retrospective temporal evaluation**, not an untouched prospective holdout or evidence of a profitable strategy. The historical and new metrics are not directly comparable because their evaluation periods and protocol differ. New market data would be required for an independent performance estimate.

## Reproduction

The original local Gold Parquet was used unchanged (62,764 feature/label rows, 2019-01-01 12:00 UTC through 2026-03-03 03:00 UTC). No market-data requests were needed. The Gold dataset is not redistributed; see [Data Freeze](data_freeze_v1.md) and the README for the ingestion workflow.

- Selection window starts: January 2021 through July 2024; final selection label endpoints are strictly before January 1, 2025 at 12:00 UTC.
- Evaluation: January 1, 2025 at 12:00 UTC inclusive to January 1, 2026 at 12:00 UTC exclusive, comprising two complete six-month windows.
- Selection CSVs and the candidate JSON record the protocol version, split boundaries, Gold-data fingerprint and configuration fingerprint. Candidate selection rejects stale research CSVs; the signal engine rejects stale candidates.
- Identical models and random seeds are retained; the robustness grid reuses each fitted probability series across thresholds instead of fitting the same model four times.

Run `python -m models.research.research_pipeline` before `python -m backtests.v1.backtest_pipeline`. These produce current CSV, JSON and chart artifacts.

## Revised results on the frozen dataset

The corrected selection stage again selected XGBoost, depth 4 and entry threshold 0.60. Gross research Sharpe for that configuration was 1.619 over the earlier selection windows. This is a selection-period metric, not a test of trading performance.

For the subsequent 8,760 hourly observations, the execution simulation produced:

| Strategy | Final equity (initial 100,000) | CAGR | Daily-return Sharpe |
| --- | ---: | ---: | ---: |
| XGBoost | 25,048 | -74.98% | -7.73 |
| EMA | 39,250 | -60.78% | -2.65 |
| Buy & Hold | 93,626 | -6.38% | 0.05 |

The selected strategy underperformed both benchmarks over the retrospective evaluation period. The earlier v1 results used a substantially longer interval and reuse of selection dates; the differences cannot be attributed to the purge alone. The revised outcomes are saved in [candidate selection](../models/results/candidate_v1.json), [strategy comparison](../backtests/v1/results/comparison_v1.csv) and the [equity chart](../backtests/v1/results/equity_comparison_v1.png).

Reproduction environment: Python 3.10.7, with package versions pinned in requirements.txt (including scikit-learn 1.7.2, XGBoost 3.2.0, DuckDB 1.4.4 and Backtrader 1.9.78.123). Local frozen Gold Parquet SHA-256: `7cc5f3071e106adf210a4c176a1e6770d89fe957ce1281ae3c4f12a02a923966`.
