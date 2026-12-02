"""
Forecast accuracy: RMSE per window and horizon, and the Diebold-Mariano test.
"""

import numpy as np
import pandas as pd
from scipy import stats

HORIZONS = (1, 3, 6, 12)


def rmse(actual, pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(pred)) ** 2)))


def window_rmse(forecasts: pd.DataFrame) -> pd.DataFrame:
    """RMSE of every model in every test window: rows (entity, test_year), columns models."""
    scores = forecasts.groupby(["entity", "test_year", "model"]).apply(
        lambda g: rmse(g["y"], g["y_hat"])
    )
    return scores.unstack("model").round(4)


def summarize(window_scores: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of the window RMSEs, per entity and model."""
    by_entity = window_scores.groupby("entity")
    summary = pd.concat(
        {
            "mean_RMSE": by_entity.mean().stack(),
            "std_RMSE": by_entity.std(ddof=0).stack(),
        },
        axis=1,
    )
    return summary.sort_values(["entity", "mean_RMSE"]).round(4)


def horizon_rmse(forecasts: pd.DataFrame) -> pd.DataFrame:
    """RMSE over the first h months of the last test window, for each h in HORIZONS."""
    last = forecasts[forecasts["test_year"] == forecasts["test_year"].max()]
    rows = [
        {
            "entity": entity,
            "horizon": h,
            "model": model,
            "RMSE": rmse(
                g.loc[g["horizon"] <= h, "y"], g.loc[g["horizon"] <= h, "y_hat"]
            ),
        }
        for (entity, model), g in last.groupby(["entity", "model"])
        for h in HORIZONS
    ]
    table = pd.DataFrame(rows).pivot(index=["entity", "horizon"], columns="model")
    return table["RMSE"].round(4)


def dm_test(d, h: int = 1) -> tuple[float, float]:
    """
    Diebold-Mariano test on a loss differential series `d` (loss of model 1
    minus loss of model 2), with the Harvey-Leybourne-Newbold small-sample
    correction. Returns (statistic, two-sided p-value); a negative statistic
    means model 1 has the lower loss.
    """
    d = np.asarray(d, dtype=float)
    T = len(d)
    if T < 4:
        return float("nan"), float("nan")

    d_bar = d.mean()
    long_run_var = np.var(d)
    for k in range(1, h):
        long_run_var += 2 * np.mean((d[k:] - d_bar) * (d[:-k] - d_bar))
    if long_run_var <= 0:
        return float("nan"), float("nan")

    dm = d_bar / np.sqrt(long_run_var / T)
    dm *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p_value = 2 * stats.t.sf(abs(dm), df=T - 1)
    return float(dm), float(p_value)


def dm_table(window_scores: pd.DataFrame, reference: str) -> pd.DataFrame:
    """
    DM test of `reference` against every other model, per entity. The loss of
    a model in a window is its squared window RMSE (the window MSE).
    """
    rows = []
    for entity, scores in window_scores.groupby("entity"):
        for model in scores.columns.drop(reference):
            stat, p_value = dm_test(scores[reference] ** 2 - scores[model] ** 2)
            rows.append(
                {
                    "entity": entity,
                    "reference": reference,
                    "model": model,
                    "dm_stat": stat,
                    "p_value": p_value,
                }
            )
    return pd.DataFrame(rows).round(4)
