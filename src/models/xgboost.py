"""
XGBoost model and the tuning/fitting routines it shares with the hybrid model.

One pooled model is trained on all entities. Hyperparameters are tuned with
Optuna on expanding-window time-series CV. The final tree count is picked by
early stopping on the most recent rows, then the model is refit on all rows.
"""

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

from src.evaluation import rmse
from src.models.base import Forecaster

MAX_TREES = 2000
CV_MAX_TREES = 500
CV_SPLITS = 5
EARLY_STOPPING_ROUNDS = 100
CV_HOLDOUT_SHARE = 0.2  # most recent share of each CV fold used for early stopping
FINAL_HOLDOUT_SHARE = (
    0.12  # most recent share of the training data used to pick the tree count
)


def training_data(
    train: pd.DataFrame, features: list[str], target: str
) -> tuple[pd.DataFrame, pd.Series]:
    """Rows with a known target, in time order, split into features and target."""
    train = train.dropna(subset=[target]).sort_values(["date", "entity"])
    return train[features], train[target]


def tune_params(X: pd.DataFrame, y: pd.Series, n_trials: int, seed: int) -> dict:
    """Return the hyperparameters with the lowest mean RMSE over time-series CV folds."""
    folds = list(TimeSeriesSplit(n_splits=CV_SPLITS).split(X))

    def objective(trial):
        params = _search_space(trial)
        scores = []
        for train_idx, val_idx in folds:
            model = _fit_early_stopped(
                X.iloc[train_idx],
                y.iloc[train_idx],
                params,
                seed,
                CV_MAX_TREES,
                CV_HOLDOUT_SHARE,
            )
            scores.append(rmse(y.iloc[val_idx], model.predict(X.iloc[val_idx])))
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(objective, n_trials=n_trials)
    return study.best_params


def fit_regressor(
    X: pd.DataFrame, y: pd.Series, params: dict, seed: int
) -> XGBRegressor:
    """Pick the tree count by early stopping, then refit on all rows with that count."""
    stopped = _fit_early_stopped(X, y, params, seed, MAX_TREES, FINAL_HOLDOUT_SHARE)
    model = _regressor(params, stopped.best_iteration + 1, seed)
    model.fit(X, y)
    return model


def _search_space(trial: optuna.Trial) -> dict:
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0.0, 0.5),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 5.0),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
    }


def _fit_early_stopped(X, y, params, seed, max_trees, holdout_share) -> XGBRegressor:
    """Fit on the older rows, stopping when error on the most recent rows stops improving."""
    split = int(len(X) * (1 - holdout_share))
    model = _regressor(params, max_trees, seed, EARLY_STOPPING_ROUNDS)
    model.fit(
        X.iloc[:split],
        y.iloc[:split],
        eval_set=[(X.iloc[split:], y.iloc[split:])],
        verbose=False,
    )
    return model


def _regressor(params, n_trees, seed, early_stopping_rounds=None) -> XGBRegressor:
    return XGBRegressor(
        **params,
        n_estimators=n_trees,
        early_stopping_rounds=early_stopping_rounds,
        random_state=seed,
        tree_method="hist",
        verbosity=0,
    )


class XGBoostModel(Forecaster):
    """
    Pooled XGBoost forecasting `y` directly from the features.

    It reuses the hyperparameters tuned for the hybrid's XGBoost
    (`params_from.params`), so the only difference is the target. Fit the
    hybrid model first.
    """

    name = "XGBoost"

    def __init__(self, features: list[str], seed: int, params_from):
        self.features = features
        self.seed = seed
        self.params_from = params_from
        self.model: XGBRegressor | None = None

    def fit(self, train):
        X, y = training_data(train, self.features, "y")
        self.model = fit_regressor(X, y, self.params_from.params, self.seed)

    def predict(self, train, test_rows):
        return self.model.predict(test_rows[self.features])
