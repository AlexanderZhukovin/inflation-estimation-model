"""
Dataset loading.

Read the panel CSV and bring it to the internal long format used by the rest
of the code: one row per (entity, month) with columns `date`, `entity`,
`y` (the target) and the raw macro indicators.
"""

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def load_panel(cfg) -> pd.DataFrame:
    """Load, validate, patch and filter the dataset described by `cfg.data`."""
    columns = cfg.data.columns
    df = pd.read_csv(cfg.data.path)

    required = [columns.date, columns.entity, columns.target]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df.rename(
        columns={columns.date: "date", columns.entity: "entity", columns.target: "y"}
    )
    for col in ("date", "entity"):
        if df[col].isna().any():
            raise ValueError(f"Column '{col}' contains missing values")
    df["date"] = pd.to_datetime(df["date"])

    for patch in cfg.data.patches:
        _copy_column(df, patch.column, patch.target_entity, patch.source_entity)

    df = df[
        df["entity"].isin(cfg.data.entities)
        & (df["date"] >= pd.Timestamp(cfg.data.train_start))
    ]

    missing_target = df["y"].isna()
    if missing_target.any():
        logger.warning("Dropping %d rows with missing target", missing_target.sum())
        df = df[~missing_target]

    return df.sort_values(["entity", "date"]).reset_index(drop=True)


def _copy_column(df, column, target_entity, source_entity):
    """Overwrite `column` of `target_entity` with `source_entity`'s values on the same dates."""
    source_values = df.loc[df["entity"] == source_entity].set_index("date")[column]
    is_target = df["entity"] == target_entity
    df.loc[is_target, column] = df.loc[is_target, "date"].map(source_values)
