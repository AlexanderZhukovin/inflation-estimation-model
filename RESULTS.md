# Results

These are the results that were used in the bachelor's thesis itself. As the degree was purchased at a Ukrainian university, the labels on the figures are in Ukrainian, though each one has a legend below with the translation.

## Goal

Forecast monthly inflation in Ukraine from domestic and global macroeconomic
indicators, compare the forecast with classical methods, and explain which
indicators drive it.

## Data

- **Panel:** monthly data for Ukraine (2007–2025) and, as similar small open
  economies, Lithuania and Latvia (2004–2025).
- **Target:** CPI inflation, % year-on-year.
- **14 predictors:** exchange rate to USD and to EUR, key policy rate, money supply
  M3, unemployment, real effective exchange rate, industrial production, GDP, Brent
  oil price, gold price, metals price index, FAO food price index, geopolitical risk
  index (GPR) and VIX.

Preparation:

- All series are brought to monthly frequency; quarterly series are carried forward
  within the quarter.
- Level series (GDP, M3, industrial production) are turned into % year-on-year growth.
- Every predictor is lagged by one month, so a forecast for month *t* only uses data
  up to *t−1*. Missing values are left for XGBoost, which handles them natively.

## Model

```
forecast = ARIMA forecast (linear part) + XGBoost forecast of ARIMA's residuals (non-linear part)
```

- **ARIMA**: one model per country, order chosen by `auto_arima` (AIC, d = 1).
- **XGBoost**: one model pooled over the three countries, trained on the ARIMA
  residuals. Hyperparameters are tuned with Optuna (TPE, 150 trials) on 5-fold
  time-series cross-validation, with early stopping.
- **SHAP** (TreeExplainer) measures how much each indicator contributes to the
  XGBoost correction.

## Experiment

1. **Expanding windows.** Train on 2007–2016 and test on 2017; then add one year to
   training and test on the next year, up to 2025. That gives 9 windows.
2. In each window, train on all three countries and forecast the 12 months of the
   test year for **Ukraine only**.
3. Compare the hybrid with four benchmarks:
   - ARIMA alone
   - XGBoost predicting CPI directly, with the same hyperparameters
   - random walk (the last known value)
   - seasonal naive (the same month a year earlier)
4. Score each window by RMSE and average over the windows. Test the differences with
   the Diebold-Mariano test across windows.
5. On the last window (2025), measure accuracy by forecast horizon (1, 3, 6 and 12
   months) and compute SHAP values.

## Results

**Mean RMSE over the 9 windows** (lower is better):

| Model | Mean RMSE |
|---|---|
| **Hybrid** | **4.5948** |
| ARIMA | 4.6395 |
| Random walk | 5.0237 |
| XGBoost | 7.1058 |
| Seasonal naive | 9.0745 |

**RMSE by test year** (best in bold):

| Test year | ARIMA | Hybrid | XGBoost | Random walk | Seasonal naive |
|---|---|---|---|---|---|
| 2017 | 3.1180 | 3.8214 | 5.8132 | **2.6803** | 14.1998 |
| 2018 | 1.9888 | **1.8563** | 1.8715 | 3.0719 | 4.4739 |
| 2019 | 2.2937 | 2.9074 | 2.2606 | **2.0704** | 3.4902 |
| 2020 | 0.6640 | **0.4846** | 14.7826 | 2.5400 | 5.9758 |
| 2021 | 4.1798 | 4.2370 | **3.7548** | 5.4396 | 6.6556 |
| 2022 | 11.1980 | 9.9089 | **8.7925** | 10.3695 | 10.7261 |
| 2023 | 13.5600 | 13.5586 | **11.5052** | 13.6996 | 14.2710 |
| 2024 | 2.8419 | 2.7115 | 8.2238 | **2.7052** | 13.4995 |
| 2025 | 1.9111 | **1.8673** | 6.9478 | 2.6369 | 8.3783 |

The hybrid beats ARIMA in 6 of 9 years, but errors vary a lot between years: calm
years such as 2020 are easy, while the war years 2022–2023 are hard for every model.

**Accuracy by forecast horizon (2025):**

![RMSE by model and horizon](docs/images/rmse_by_model_horizon.png)

*Legend: Гібрид = Hybrid, Випадкове блукання = Random walk, Сезонна наївна =
Seasonal naive.* The hybrid is best at 1 and 12 months ahead, and ARIMA is best at
3 and 6 months.

**Diebold-Mariano test** (a negative statistic means the hybrid has lower error):

| Hybrid vs | DM statistic | p-value |
|---|---|---|
| ARIMA | −0.71 | 0.499 |
| XGBoost | −1.12 | 0.295 |
| Random walk | −1.56 | 0.157 |
| Seasonal naive | −2.59 | 0.032 |

Only the difference from seasonal naive is significant at 5%. With 9 windows, the
test has little power.

**SHAP feature importance (2025):**

![SHAP global importance](docs/images/shap_global_importance.png)

![SHAP value distribution](docs/images/shap_beeswarm.png)

The hryvnia's exchange rates to the EUR (36%) and USD (15%) and money supply M3
(13%) together account for 63% of the XGBoost correction, followed by the
geopolitical risk index (10%). Higher exchange rates push the forecast up. This
matches the exchange-rate pass-through channel that dominates in a small open
economy like Ukraine's.

## Conclusions

- The hybrid has the lowest average error, but it is only about 1% better than plain
  ARIMA. Most of the forecast comes from ARIMA's inertia component.
- XGBoost helps most in crisis years (2022: −11.5% RMSE vs ARIMA; 2020: −27%). In
  calm years ARIMA's residuals are close to white noise and the correction adds
  noise (2017: +22.5%).
- The differences are not statistically significant, except against seasonal naive.
  This is expected with only 9 test windows.
- Possible improvements: more data and indicators, and weighting the XGBoost
  correction by the current regime (e.g. by CPI volatility or the GPR index).
