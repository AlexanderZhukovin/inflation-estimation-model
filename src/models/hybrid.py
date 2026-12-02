"""
Hybrid ARIMA + XGBoost model.

ARIMA captures the linear dynamics of each entity's series. A pooled XGBoost
model then learns ARIMA's residuals from the macro features.
Forecast = ARIMA forecast + predicted residual.
"""

from src.models.arima import ARIMAModel
from src.models.base import Forecaster
from src.models.xgboost import fit_regressor, training_data, tune_params


class HybridModel(Forecaster):
    name = "Hybrid"

    def __init__(self, features: list[str], n_trials: int, seed: int):
        self.features = features
        self.n_trials = n_trials
        self.seed = seed
        self.arima = ARIMAModel(seed)
        self.params: dict | None = None
        self.xgb = None

    def fit(self, train):
        self.arima.fit(train)
        train = train.assign(residual=self.arima.residuals(train))
        X, y = training_data(train, self.features, "residual")
        self.params = tune_params(X, y, self.n_trials, self.seed)
        self.xgb = fit_regressor(X, y, self.params, self.seed)

    def predict(self, train, test_rows):
        correction = self.xgb.predict(test_rows[self.features])
        return self.arima.predict(train, test_rows) + correction
