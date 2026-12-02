"""
Run the inflation forecasting experiment.

Expanding-window backtest of the hybrid ARIMA+XGBoost model and its
benchmarks, then RMSE tables, horizon analysis, Diebold-Mariano tests, ARIMA
diagnostics, SHAP feature importance and plots. Everything is written to a
new folder in output_dir.
"""

import argparse
import logging
import shutil
import time
from datetime import datetime
from pathlib import Path

from src import plots
from src.analysis import describe, shap_importance, shap_values
from src.backtest import run_backtest
from src.config import load_config
from src.data import load_panel
from src.evaluation import dm_table, horizon_rmse, summarize, window_rmse
from src.features import add_features
from src.models.arima import ARIMAModel
from src.models.hybrid import HybridModel
from src.models.naive import RandomWalkModel, SeasonalNaiveModel
from src.models.xgboost import XGBoostModel

logger = logging.getLogger("main")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_dir = Path(cfg.output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True)
    shutil.copy(args.config, run_dir / "config.yaml")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "run.log")],
    )
    start = time.perf_counter()

    raw = load_panel(cfg)
    panel, features = add_features(raw)
    first_test_year = cfg.backtest.first_test_year
    eval_entities = cfg.backtest.eval_entities

    hybrid = HybridModel(features, cfg.xgboost.n_trials, cfg.seed)
    models = [
        hybrid,  # first: the pure XGBoost reuses its tuned hyperparameters
        ARIMAModel(cfg.seed),
        XGBoostModel(features, cfg.seed, params_from=hybrid),
        RandomWalkModel(),
        SeasonalNaiveModel(),
    ]

    forecasts = run_backtest(panel, models, first_test_year, eval_entities)
    window_scores = window_rmse(forecasts)
    summary = summarize(window_scores)
    horizon_scores = horizon_rmse(forecasts)

    forecasts.to_csv(run_dir / "forecasts.csv", index=False)
    window_scores.to_csv(run_dir / "window_rmse.csv")
    summary.to_csv(run_dir / "summary.csv")
    horizon_scores.to_csv(run_dir / "horizon_rmse.csv")
    dm_table(window_scores, reference=hybrid.name).to_csv(
        run_dir / "dm_test.csv", index=False
    )
    describe(raw).to_csv(run_dir / "descriptive_stats.csv")

    # The models are now fitted on the last window: analyse that window
    last_year = forecasts["test_year"].max()
    years = panel["date"].dt.year
    last_train = panel[years < last_year]
    last_test = panel[(years == last_year) & panel["entity"].isin(eval_entities)]

    hybrid.arima.diagnostics(last_train).to_csv(
        run_dir / "arima_diagnostics.csv", index=False
    )
    explanation = shap_values(hybrid.xgb, last_test[features])
    importance = shap_importance(explanation)
    importance.to_csv(run_dir / "shap_importance.csv", index=False)

    plots.plot_target(raw, first_test_year, run_dir / "target.png")
    plots.plot_forecasts(forecasts, run_dir)
    plots.plot_window_rmse(window_scores, run_dir)
    plots.plot_horizon_rmse(horizon_scores, run_dir)
    plots.plot_shap(importance, run_dir / "shap_importance.png")
    plots.plot_shap_beeswarm(explanation, run_dir / "shap_beeswarm.png")

    logger.info("RMSE by test window:\n%s", window_scores.to_string())
    logger.info("Summary:\n%s", summary.to_string())
    logger.info("Done in %.1fs, results in %s", time.perf_counter() - start, run_dir)


if __name__ == "__main__":
    main()
