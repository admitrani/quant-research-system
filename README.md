# Quant Research System

An end-to-end Python and SQL research platform for evaluating machine learning strategies on financial time-series data. It integrates incremental market-data ingestion, a versioned analytical dataset, walk-forward model validation, and event-driven backtesting with transaction costs.

**Python · DuckDB · Parquet · scikit-learn · XGBoost · Backtrader · pytest**

## Project at a glance

| v1 research dataset and evaluation | Result |
| --- | ---: |
| BTC/USDT hourly observations, Jan 2019–Mar 2026 | 62,780 |
| Duplicate observations | 0 |
| Missing observations | <0.1% |
| Complete expanding walk-forward windows | 10 (8 selection + 2 evaluation) |
| Models compared | 3 |
| Robustness configurations evaluated | 24 |

The historical dataset audit is documented in [Data Freeze](docs/data_freeze_v1.md); the derived Gold dataset contains 62,764 usable feature/label rows. The current evaluation and research artifacts are included for inspection without rebuilding the dataset.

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
- **Machine learning:** Six rolling market features with a three-bar prediction horizon on hourly data. Logistic regression, Random Forest and XGBoost are compared in expanding training windows with six-month test windows. Feature construction excludes forward returns; training excludes labels that reach the test window. Earlier windows drive model and hyperparameter selection; the final 2 windows are reserved for retrospective evaluation.
- **Backtesting:** The selected model is evaluated against an EMA strategy and buy-and-hold over the same reserved evaluation dates, using Backtrader, transaction costs, slippage, configurable sizing and consistent performance metrics.
- **Maintainability:** Modular Python pipelines, SQL transformations, versioned YAML configuration, and 78 automated tests with GitHub Actions CI.

The [system architecture](docs/ARCHITECTURE.md) explains the storage, ingestion and validation decisions in more detail.

## Research output

The model and 24-configuration robustness study use the first 8 complete test windows; the selected configuration is fixed for the final 2 windows (Jan 2025–Jan 2026 on the frozen dataset). All strategies are compared over that same later period with 0.18% commission and 0.05% slippage per side. The revised protocol selected XGBoost (depth 4, entry threshold 0.60). The cost-aware retrospective backtest underperformed its benchmarks. The later windows were already examined during the original v1 research, so this is a retrospective split—not an independent, previously unseen holdout. See the [validation revision](docs/validation_revision.md) for the exact protocol and historical comparison.

| Result | Artifact |
| --- | --- |
| Model comparison | [CSV](models/results/model_comparison_v1.csv) |
| Selection-window metrics | [XGBoost window results](models/results/walkforward_xgb.csv) |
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

The tests run on local fixtures. The linked CSVs and equity chart document the revised experiment on the original frozen dataset. The [original historical artifacts](https://github.com/admitrani/quant-research-system/tree/02dce8e64c8619dc126ef08e8d09f990d6b6ddd5) remain in the prior repository revision.

To run a new experiment on current market data, use a fresh checkout and execute the pipeline stages in order:

```bash
mkdir -p storage/silver
python -m orchestration.pipeline
python -m models.research.research_pipeline
python -m backtests.v1.backtest_pipeline
```

The Gold dataset is immutable to preserve reproducible experiments. Start each new full build in a clean checkout.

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
