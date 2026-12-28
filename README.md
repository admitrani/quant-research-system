# Quant Research System

An end-to-end Python and SQL research platform for evaluating machine learning strategies on financial time-series data. It integrates incremental market-data ingestion, a versioned analytical dataset, walk-forward model validation, and event-driven backtesting with transaction costs.

**Python · DuckDB · Parquet · scikit-learn · XGBoost · Backtrader · pytest**

## Project at a glance

| v1 research dataset and evaluation | Result |
| --- | ---: |
| BTC/USDT hourly observations, Jan 2019–Mar 2026 | 62,780 |
| Duplicate observations | 0 |
| Missing observations | <0.1% |
| Out-of-sample walk-forward windows | 10 |
| Models compared | 3 |
| Robustness configurations evaluated | 24 |

The historical dataset audit is documented in [Data Freeze](docs/data_freeze_v1.md). The research and backtesting results are included in the repository for inspection without rebuilding the dataset.

## Architecture

```mermaid
flowchart TD
    B[Binance hourly market data] --> I[Python ingestion: incremental + gap backfill]
    I --> R[Bronze: partitioned Parquet]
    R --> S[Silver: DuckDB validation and normalization]
    S --> G[Gold: SQL features and forward-return labels]
    G --> W[Expanding-window validation: 3 models]
    W --> C[Robustness grid and candidate selection]
    C --> BT[Backtrader: ML strategy and baselines]
    G --> BT
    BT --> O[Metrics and equity comparison]
```

- **Data engineering:** Incremental ingestion using watermarks; isolated range reprocessing preserves records outside the requested range. Automated checks cover duplicates, missing intervals, schema, and price/volume consistency.
- **Machine learning:** Six rolling market features with a three-hour prediction horizon. Logistic regression, Random Forest and XGBoost are compared in expanding training windows with six-month test windows. Feature construction excludes forward returns; robustness analysis tests thresholds and model depth.
- **Backtesting:** The selected model is evaluated against an EMA strategy and buy-and-hold using Backtrader, transaction costs, slippage, configurable sizing and consistent performance metrics.
- **Maintainability:** Modular Python pipelines, SQL transformations, versioned YAML configuration, and 73 automated tests with GitHub Actions CI.

The [system architecture](docs/ARCHITECTURE.md) explains the storage, ingestion and validation decisions in more detail.

## Research output

The 24-configuration robustness experiment selected XGBoost (depth 4 and probability threshold 0.6). The default backtest uses 0.18% commission and 0.05% slippage per side. The comparison quantifies how execution costs and position sizing affect strategy performance, illustrating why predictive performance must be evaluated alongside realistic market execution.

| Result | Artifact |
| --- | --- |
| Model comparison | [CSV](models/results/model_comparison_v1.csv) |
| Walk-forward metrics | [XGBoost window results](models/results/walkforward_xgb.csv) |
| Robustness study | [CSV](models/results/robustness_v1.csv) |
| Selected candidate | [JSON](models/results/candidate_v1.json) |
| Cost-aware strategy comparison | [Metrics](backtests/v1/results/comparison_v1.csv) · [Equity chart](backtests/v1/results/equity_comparison_v1.png) |

## Run locally

Python 3.10 is the version used by CI. From the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

The tests run on local fixtures; no exchange credentials or live trading are required. To inspect the original frozen run without fetching market data, start with the linked CSVs and chart above.

For a new experiment, use a separate checkout: these pipelines regenerate the saved research and backtest outputs. Ingestion fetches through the latest available interval, so a new run may differ from the documented historical snapshot. From a clean checkout, run the pipelines in order:

```bash
mkdir -p storage/silver
python -m orchestration.pipeline
python -m models.research.research_pipeline
python -m backtests.v1.backtest_pipeline
```

The Gold dataset is immutable by design: a second full data build in the same checkout stops if the Gold parquet already exists. Use a separate clean checkout for a new dataset build.

Each entry point supports `--help` and execution from a specified `--stage`. Dataset files are generated under `storage/`; configuration is in [`config/v1.yaml`](config/v1.yaml).

## Repository map

```text
config/          # Versioned system configuration
ingestion/       # API, incremental loads, audit, gap and range recovery
transformations/ # DuckDB SQL for raw, Silver and Gold layers
orchestration/   # Data and model pipeline stages
models/          # Walk-forward evaluation, selection and robustness
strategies/      # ML trading strategy
backtests/v1/    # Event-driven evaluation and saved results
tests/           # Data, model and backtest test suites
docs/            # Architectural and methodological decisions
```
