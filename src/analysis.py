"""
Descriptive statistics of the data and SHAP feature importance.
"""

import numpy as np
import pandas as pd
import shap
from xgboost import XGBRegressor


def describe(panel: pd.DataFrame) -> pd.DataFrame:
    """Summary statistics of every numeric column, per entity."""
    stats = {
        entity: rows.drop(columns=["date", "entity"]).describe().T
        for entity, rows in panel.groupby("entity")
    }
    return pd.concat(stats, names=["entity", "feature"]).round(4)


def shap_values(model: XGBRegressor, X: pd.DataFrame) -> shap.Explanation:
    """Exact SHAP values of a tree model for the rows of X (TreeSHAP)."""
    return shap.TreeExplainer(model)(X)


def shap_importance(explanation: shap.Explanation) -> pd.DataFrame:
    """Mean absolute SHAP value per feature, most important first."""
    importance = pd.DataFrame(
        {
            "feature": explanation.feature_names,
            "mean_abs_shap": np.abs(explanation.values).mean(axis=0),
        }
    )
    return importance.sort_values("mean_abs_shap", ascending=False, ignore_index=True)
