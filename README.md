# Inflation Estimation Model

Forecasting monthly inflation in Ukraine with a hybrid **ARIMA + XGBoost** model,
interpreted with **SHAP**. Built as the experiment for my bachelor's thesis.

Ukraine has a short and patchy history of macroeconomic statistics, so data from Lithuania and Latvia was also used.

## How it works

- **ARIMA**, one per country, captures the inertia of the inflation series itself.
- **XGBoost**, one model pooled over all countries, learns ARIMA's
  residuals from 14 domestic and global indicators.
- **Forecast** = ARIMA forecast + XGBoost correction. SHAP shows which indicators
  drive the correction.

The model is tested on 9 yearly windows (2017–2025) against ARIMA, XGBoost,
random walk and seasonal naive benchmarks. See **[RESULTS.md](RESULTS.md)** for
the method, results and conclusions.

## Tech stack

Python 3.12 · pandas · pmdarima · statsmodels · XGBoost · Optuna · scikit-learn ·
SHAP · matplotlib · Poetry · ruff

## Project structure

```
.
├── main.py               # Experiment entry point
├── config.yaml           # Experiment settings
├── pyproject.toml        # Dependencies
├── RESULTS.md            # Short summary of the results
├── src/
│   ├── config.py         # Loads config.yaml
│   ├── data.py           # Loads and cleans the dataset
│   ├── features.py       # Lags the predictors by one month
│   ├── backtest.py       # Expanding-window experiment loop
│   ├── evaluation.py     # RMSE tables and Diebold-Mariano test
│   ├── analysis.py       # Descriptive statistics and SHAP
│   ├── plots.py          # Figures
│   └── models/
│       ├── base.py       # Common model interface
│       ├── arima.py      # ARIMA per country
│       ├── xgboost.py    # XGBoost tuning and training, XGBoost benchmark
│       ├── hybrid.py     # ARIMA + XGBoost on residuals
│       └── naive.py      # Random walk and seasonal naive benchmarks
└── docs/images/          # Figures used in RESULTS.md
```

## Data

The dataset is a monthly panel for Ukraine, Lithuania and Latvia (2004–2025): CPI
inflation (% year-on-year) plus 14 macroeconomic indicators. The data was collected from national banks' datasets, FROD, the European Central Bank and other open sources. The dataset can be found in
[Google Sheets](https://docs.google.com/spreadsheets/d/16a271hZg2W89L9PSKg2VTPfsj9-z33OvdYHuWeG9HbE/edit?usp=sharing).

## Setup and run

```bash
poetry install
poetry run python main.py                  # uses config.yaml
poetry run python main.py --config my.yaml # or another config file
```

Each run creates a folder `outputs/<timestamp>/` with:

- `forecasts.csv`: every forecast of every model
- `window_rmse.csv`, `summary.csv`: RMSE per test year and the mean over years
- `horizon_rmse.csv`: RMSE over the first 1, 3, 6 and 12 months of the last test year
- `dm_test.csv`: Diebold-Mariano test of the hybrid against each benchmark
- `arima_diagnostics.csv`, `shap_importance.csv`, `descriptive_stats.csv`
- figures (`*.png`), the log (`run.log`) and a copy of the config

A full run tunes XGBoost with 150 Optuna trials in each of the 9 windows and takes
roughly 20–30 minutes. Set `xgboost.n_trials` to a small number for a quick run.

## Configuration

| Key | Meaning |
|---|---|
| `seed` | Random seed |
| `output_dir` | Where run folders are created |
| `data.path` | Dataset CSV |
| `data.columns` | Names of the date, country and target columns |
| `data.entities` | Countries used for training |
| `data.train_start` | First month used |
| `data.patches` | Columns copied from one country to another (UA's geopolitical risk index is taken from LT) |
| `backtest.first_test_year` | First test year; windows run up to the last year in the data |
| `backtest.eval_entities` | Countries that are forecast and scored |
| `xgboost.n_trials` | Optuna trials per window |
