"""
Common interface for all forecasting models.

Models work on the long panel format (`date`, `entity`, `y`, features). Each
experiment window fits them on the training rows and asks for a forecast of
the whole test period, so they never see the test values.
"""

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Forecaster(ABC):
    name: str

    def fit(self, train: pd.DataFrame) -> None:
        """Estimate the model on `train`. Stateless models don't override this."""

    @abstractmethod
    def predict(self, train: pd.DataFrame, test_rows: pd.DataFrame) -> np.ndarray:
        """
        Forecast `y` for each row of `test_rows`.

        `test_rows` holds the months after the end of `train` (one row per
        entity and month, sorted by entity and date) with `date`, `entity` and
        the already lagged features, but no `y`.
        """
