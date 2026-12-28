import pandas as pd
import numpy as np
import logging
from pathlib import Path
from joblib import Parallel, delayed

from models.walkforward.walkforward_runner import load_gold_dataset, prepare_features_and_target, get_research_windows, research_provenance, prepare_walkforward_windows, run_walkforward_for_model, predict_walkforward
from config.config_loader import load_config
from models.utils import get_annualization_factor
from models.metrics import compute_daily_sharpe


logger = logging.getLogger(__name__)


def run_single_config(
    model_name,
    depth,
    threshold,
    prepared_windows,
    df,
    annualization_factor,
    probabilities=None,
):

    wf_results, equity_curve, returns, oos_dates = run_walkforward_for_model(
        prepared_windows,
        model_name=model_name,
        threshold=threshold,
        max_depth=depth,
        annualization_factor=annualization_factor,
        save_results=False,
        probabilities=probabilities,
    )

    sharpe_global = compute_daily_sharpe(returns, oos_dates)

    no_trades = np.all(returns == 0)

    return {
        "model": model_name,
        "max_depth": depth,
        "threshold": threshold,
        "sharpe_global": 0.0 if no_trades else sharpe_global,
        "final_equity_multiple": equity_curve[-1],
        "mean_sharpe_window": 0.0 if no_trades else wf_results["sharpe"].mean(),
        "std_sharpe_window": 0.0 if no_trades else wf_results["sharpe"].std(),
        "negative_windows": int((wf_results["sharpe"] < 0).sum()),
    }


def run_depth_configs(model_name, depth, thresholds, prepared_windows, df, annualization_factor):
    probabilities = predict_walkforward(prepared_windows, model_name, depth)
    return [
        run_single_config(
            model_name, depth, threshold, prepared_windows, df,
            annualization_factor, probabilities=probabilities
        )
        for threshold in thresholds
    ]


def run_robustness_experiment():

    config = load_config()
    annualization_factor = get_annualization_factor()

    initial_train_years = config["system"]["validation"]["initial_train_years"]
    test_months = config["system"]["validation"]["test_months"]

    threshold_grid = [0.5, 0.55, 0.6, 0.65]
    rf_depths = [4, 6, 8]
    xgb_depths = [3, 4, 5]

    logger.info("Robustness grid configuration:")
    logger.info(f"RF depths: {rf_depths}")
    logger.info(f"XGB depths: {xgb_depths}")
    logger.info(f"Threshold grid: {threshold_grid}")

    df = load_gold_dataset()
    X, y = prepare_features_and_target(df)
    windows, evaluation = get_research_windows(df, config)
    prepared_windows = prepare_walkforward_windows(X, y, windows, df, selection_end=evaluation[0]["test_start"])

    # All thresholds for one depth share the same fitted models.
    # Parallelize across six model/depth jobs, not 24 repeated fits.
    jobs = [
        delayed(run_depth_configs)(
            model, depth, threshold_grid, prepared_windows, df, annualization_factor
        )
        for model, depths in [("rf", rf_depths), ("xgb", xgb_depths)]
        for depth in depths
    ]
    logger.info("Evaluating 24 configurations across 6 model/depth jobs")
    batches = Parallel(n_jobs=2, backend="loky")(jobs)
    results = [row for batch in batches for row in batch]

    results_df = pd.DataFrame(results)
    for key, value in research_provenance(df, config).items():
        results_df[key] = value

    top_configs = results_df.sort_values("sharpe_global", ascending=False, na_position="last").head(3)
    logger.info("Top 3 robustness configurations:\n%s", top_configs.to_string())

    project_root = Path(__file__).resolve().parents[2]
    results_path = project_root / "models" / "results"
    results_path.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(results_path / "robustness_v1.csv", index=False)
    logger.info(f"Artifact produced: {results_path / 'robustness_v1.csv'}")
    logger.info("Robustness experiment completed.")


def main():
    run_robustness_experiment()

if __name__ == "__main__":
    main()