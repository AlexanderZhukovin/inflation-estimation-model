"""
Naive benchmarks: random walk and seasonal naive.

Both are stateless: the forecast is read straight from the training data.
"""

import pandas as pd

from src.models.base import Forecaster

SEASON_LENGTH = 12


class RandomWalkModel(Forecaster):
    """Every test month equals the last training value."""

    name = "Random Walk"

    def predict(self, train, test_rows):
        last = train.groupby("entity")["y"].last()
        return test_rows["entity"].map(last).to_numpy()


class SeasonalNaiveModel(Forecaster):
    """Every test month equals the same month one season earlier."""

    name = "Seasonal Naive"

    def predict(self, train, test_rows):
        history = train.set_index(["entity", train["date"].dt.to_period("M")])["y"]
        season_ago = pd.MultiIndex.from_arrays(
            [test_rows["entity"], test_rows["date"].dt.to_period("M") - SEASON_LENGTH]
        )
        return history.reindex(season_ago).to_numpy()
