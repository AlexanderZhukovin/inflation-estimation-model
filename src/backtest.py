"""
Expanding-window backtest.

Each window trains on every month before a test year and forecasts the whole
test year (12 months ahead) for the evaluation entities. The training data
grows by one year per window: train 2007-2016 -> test 2017, train 2007-2017
-> test 2018, and so on up to the last year in the data.
"""

import logging
import time

import pandas as pd

from src.models.base import Forecaster

logger = logging.getLogger(__name__)


def run_backtest(
    panel: pd.DataFrame,
    models: list[Forecaster],
    first_test_year: int,
    eval_entities: list[str],
) -> pd.DataFrame:
    """Return one row per forecast: test_year, entity, date, horizon, model, y_hat, y."""
    years = panel["date"].dt.year
    test_years = range(first_test_year, years.max() + 1)

    forecasts = []
    for test_year in test_years:
        logger.info("Window: train until %d, test %d", test_year - 1, test_year)
        train = panel[years < test_year]
        test = panel[(years == test_year) & panel["entity"].isin(eval_entities)]
        test_rows = test.drop(columns="y")

        for model in models:
            start = time.perf_counter()
            model.fit(train)
            logger.info("%s fitted in %.1fs", model.name, time.perf_counter() - start)

        for model in models:
            forecasts.append(
                pd.DataFrame(
                    {
                        "test_year": test_year,
                        "entity": test["entity"].to_numpy(),
                        "date": test["date"].to_numpy(),
                        "horizon": test.groupby("entity").cumcount().to_numpy() + 1,
                        "model": model.name,
                        "y_hat": model.predict(train, test_rows),
                        "y": test["y"].to_numpy(),
                    }
                )
            )

    return pd.concat(forecasts, ignore_index=True)
