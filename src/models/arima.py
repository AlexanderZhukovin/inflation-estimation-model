"""
ARIMA model: one auto-selected ARIMA per entity.
"""

import logging

import numpy as np
import pandas as pd
import pmdarima as pm
from statsmodels.stats.diagnostic import acorr_ljungbox

from src.models.base import Forecaster

logger = logging.getLogger(__name__)

ORDER_SEARCH = {
    "d": 1,
    "max_p": 5,
    "max_q": 5,
    "seasonal": False,
    "information_criterion": "aic",
    "stepwise": True,
}
LJUNG_BOX_LAGS = 10


class ARIMAModel(Forecaster):
    name = "ARIMA"

    def __init__(self, seed: int):
        self.seed = seed
        self.models: dict[str, pm.ARIMA] = {}

    def fit(self, train):
        for entity, rows in train.groupby("entity"):
            model = pm.auto_arima(
                rows["y"].to_numpy(),
                **ORDER_SEARCH,
                random_state=self.seed,
                suppress_warnings=True,
                error_action="ignore",
            )
            self.models[entity] = model
            logger.info("ARIMA %s: order=%s AIC=%.1f", entity, model.order, model.aic())

    def predict(self, train, test_rows):
        forecast = pd.Series(np.nan, index=test_rows.index)
        for entity, rows in test_rows.groupby("entity"):
            path = self.models[entity].predict(n_periods=len(rows))
            forecast.loc[rows.index] = np.asarray(path)
        return forecast.to_numpy()

    def residuals(self, train) -> pd.Series:
        """
        In-sample one-step-ahead residuals, aligned with the rows of `train`.

        Call right after `fit` with the same data. The first `d` residuals are
        NaN: with differencing pmdarima predicts 0 for them, which would make
        the residual equal to the raw value.
        """
        parts = []
        for entity, rows in train.groupby("entity"):
            model = self.models[entity]
            fitted = np.asarray(model.predict_in_sample(), dtype=float)
            resid = rows["y"].to_numpy() - fitted
            resid[: model.order[1]] = np.nan
            parts.append(pd.Series(resid, index=rows.index))
        return pd.concat(parts)

    def diagnostics(self, train) -> pd.DataFrame:
        """Order, information criteria, Ljung-Box p-value and train RMSE per entity."""
        resid = self.residuals(train)
        rows = []
        for entity, model in self.models.items():
            entity_resid = resid[train["entity"] == entity].dropna()
            ljung_box = acorr_ljungbox(entity_resid, lags=[LJUNG_BOX_LAGS])
            rows.append(
                {
                    "entity": entity,
                    "order": model.order,
                    "AIC": model.aic(),
                    "BIC": model.bic(),
                    "ljung_box_p": ljung_box["lb_pvalue"].iloc[0],
                    "train_RMSE": np.sqrt(np.mean(entity_resid**2)),
                }
            )
        return pd.DataFrame(rows).round(4)
