"""
Plots of the data, forecasts, accuracy and feature importance.
"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import shap

matplotlib.use("Agg")

STYLE = "seaborn-v0_8-whitegrid"
DPI = 300


def plot_target(panel: pd.DataFrame, first_test_year: int, path: Path):
    with plt.style.context(STYLE):
        fig, ax = plt.subplots(figsize=(14, 5))
        panel.pivot(index="date", columns="entity", values="y").plot(
            ax=ax, linewidth=1.6
        )
        ax.axvline(
            pd.Timestamp(year=first_test_year, month=1, day=1),
            color="crimson",
            linestyle="--",
            label="First test year",
        )
        ax.axhline(0, color="black", linewidth=0.5, linestyle=":")
        ax.set(xlabel="Date", ylabel="Inflation, YoY %", title="Target by entity")
        ax.legend()
        _save(fig, path)


def plot_forecasts(forecasts: pd.DataFrame, out_dir: Path):
    """One figure per entity: actual values and every model's 12-month forecast paths."""
    with plt.style.context(STYLE):
        for entity, rows in forecasts.groupby("entity"):
            fig, ax = plt.subplots(figsize=(14, 5))
            actual = rows.groupby("date")["y"].first()
            ax.plot(
                actual.index,
                actual.to_numpy(),
                color="black",
                linewidth=2.2,
                label="Actual",
            )
            rows.pivot(index="date", columns="model", values="y_hat").plot(
                ax=ax, linewidth=1.2, linestyle="--"
            )
            ax.set(
                xlabel="Date",
                ylabel="Inflation, YoY %",
                title=f"Forecasts per test year: {entity}",
            )
            ax.legend()
            _save(fig, out_dir / f"forecasts_{entity}.png")


def plot_window_rmse(window_scores: pd.DataFrame, out_dir: Path):
    """One figure per entity: RMSE of every model in every test year."""
    with plt.style.context(STYLE):
        for entity, scores in window_scores.groupby("entity"):
            fig, ax = plt.subplots(figsize=(11, 5))
            scores.droplevel("entity").plot(ax=ax, marker="o")
            ax.set(
                xlabel="Test year", ylabel="RMSE", title=f"RMSE by test year: {entity}"
            )
            _save(fig, out_dir / f"window_rmse_{entity}.png")


def plot_horizon_rmse(horizon_scores: pd.DataFrame, out_dir: Path):
    """One figure per entity: RMSE over the first h months of the last test year."""
    with plt.style.context(STYLE):
        for entity, scores in horizon_scores.groupby("entity"):
            fig, ax = plt.subplots(figsize=(11, 5))
            scores.droplevel("entity").plot.bar(ax=ax, rot=0)
            ax.set(
                xlabel="Horizon (months)",
                ylabel="RMSE",
                title=f"RMSE by forecast horizon: {entity}",
            )
            _save(fig, out_dir / f"horizon_rmse_{entity}.png")


def plot_shap(importance: pd.DataFrame, path: Path):
    with plt.style.context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 6))
        ordered = importance.iloc[::-1]
        ax.barh(ordered["feature"], ordered["mean_abs_shap"])
        ax.set(xlabel="Mean |SHAP| value", title="SHAP feature importance")
        _save(fig, path)


def plot_shap_beeswarm(explanation: shap.Explanation, path: Path):
    with plt.style.context(STYLE):
        shap.plots.beeswarm(
            explanation, max_display=len(explanation.feature_names), show=False
        )
        fig = plt.gcf()
        fig.suptitle("SHAP values by feature")
        _save(fig, path)


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
