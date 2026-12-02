"""
Feature engineering.

Every macro indicator is lagged by one month within its entity, so the row
dated t only carries information available at the end of month t-1. That makes
it safe to build features once on the full panel and slice by date afterwards.
"""

import pandas as pd


def add_features(panel: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return a copy of the panel with lagged macro indicators, and their column names."""
    features = [c for c in panel.columns if c not in ("date", "entity", "y")]

    df = panel.copy()
    df[features] = panel.groupby("entity")[features].shift(1)
    return df, features
