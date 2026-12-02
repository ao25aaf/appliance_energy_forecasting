# Appliance Energy Forecasting

Hourly forecasts of household appliance energy, comparing five benchmarks, SARIMAX, tuned XGBoost, and zero-shot Chronos-2 on the UCI Appliances Energy Prediction dataset.

## Problem

Forecast the next 24 hours of appliance energy use (Wh), and test whether more complex models beat simple seasonal benchmarks. Evaluation uses the last 14 days: 14 separate 24-hour forecasts, each built only from history known at that day's origin.

## Data

Appliances Energy Prediction (Candanedo et al., 2017), UCI Machine Learning Repository: <https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv>

Notebook 01 reports 19,735 rows and 26 columns at 10-minute resolution, from 2016-01-11 17:00:00 to 2016-05-27 18:00:00, with no missing values. `rv1` and `rv2` are dropped, then the series is averaged to hours: 3,290 rows in `data/processed/appliance_hourly.csv`. The target is `Appliances` (Wh).

- Train: 2016-01-11 17:00:00 to 2016-05-13 18:00:00 (2,954 hours)
- Test: 2016-05-13 19:00:00 to 2016-05-27 18:00:00 (336 hours)

## Approach

- **Benchmarks** (`notebooks/03_benchmark_models.ipynb`): mean, last value, drift, and seasonal naive at periods 24 and 168.
- **SARIMAX(1, 0, 3) x (1, 1, 1, 24)** (`notebooks/04_sarimax_model.ipynb`), with covariates `T_out`, `RH_out`, `Windspeed`, `Visibility`, and `Tdewpoint`. The default order is the AIC pick from a search with p and q from 0 to 3 and d fixed at 0.
- **XGBoost** (`notebooks/05_feature_based_model.ipynb`): calendar features, shifted target lags, shifted rolling stats, indoor sensors, and outdoor weather. Defaults: `n_estimators=200`, `max_depth=4`, `learning_rate=0.01`, `subsample=0.8`, `colsample_bytree=1.0`.
- **Chronos-2** (`notebooks/06_foundation_model.ipynb`): `amazon/chronos-2`, zero-shot, target series only.

Metrics (MAE, RMSE, MASE, bias) are shared. MASE divides forecast MAE by the in-sample seasonal naive error at seasonality 24. Below 1.0 beats that scale. Negative bias means the forecast is too low.

## Key results

Printed by `notebooks/07_model_comparison.ipynb` and saved in `outputs/metrics/model_comparison.csv` (336 test hours). Lower MAE, RMSE, and MASE are better.

| Model | MAE (Wh) | RMSE (Wh) | MASE | Bias (Wh) |
| --- | ---: | ---: | ---: | ---: |
| XGBoost (feature model) | 29.263 | 52.873 | 0.548 | -2.948 |
| Chronos-2 (foundation model) | 32.820 | 67.092 | 0.614 | -18.649 |
| SARIMAX(1, 0, 3) x (1, 1, 1, 24) | 36.827 | 65.197 | 0.689 | -5.724 |
| Seasonal naive, weekly | 43.457 | 81.409 | 0.813 | -13.160 |
| Seasonal naive, daily | 48.309 | 85.565 | 0.904 | 1.751 |
| Mean | 50.258 | 74.938 | 0.941 | -3.287 |
| Naive | 85.551 | 110.390 | 1.601 | 50.977 |
| Drift | 85.802 | 110.679 | 1.606 | 51.368 |

XGBoost leads this table. Chronos-2 is second, and it is the target-only forecast. The weekly seasonal naive is the strongest benchmark. The top XGBoost feature is `lag_1` (importance 0.16346933) in `outputs/metrics/feature_importance.csv`.

XGBoost and SARIMAX use indoor sensor and outdoor weather readings from the forecast day itself, so those scores are conditional. Chronos-2 bias is -18.649 Wh. Notebook 07, Part 9, discusses that difference and which model to deploy.

![All model forecasts against actual appliance energy over the 14-day test period](outputs/figures/07_all_model_forecasts_vs_actual_test_period_14days.png)

## Repository structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── 01_data_download_and_cleaning.ipynb
│   ├── 02_exploratory_time_series_analysis.ipynb
│   ├── 03_benchmark_models.ipynb
│   ├── 04_sarimax_model.ipynb
│   ├── 05_feature_based_model.ipynb
│   ├── 06_foundation_model.ipynb
│   └── 07_model_comparison.ipynb
├── src/appliance_energy/
│   ├── __init__.py
│   ├── data.py
│   ├── features.py
│   ├── evaluation.py
│   └── models/
│       ├── __init__.py
│       ├── benchmarks.py
│       ├── sarimax.py
│       ├── feature_models.py
│       └── foundation.py
├── scripts/
│   └── run_pipeline.py
├── tests/
│   ├── test_data.py
│   ├── test_features.py
│   ├── test_benchmarks.py
│   └── test_evaluation.py
├── data/
│   ├── raw/energydata_complete.csv
│   └── processed/appliance_hourly.csv
├── outputs/
│   ├── figures/          # 14 PNGs from the executed notebooks
│   ├── forecasts/
│   │   ├── all_forecasts.csv
│   │   ├── sarimax_forecast.csv
│   │   ├── feature_model_forecast.csv
│   │   └── foundation_model_forecast.csv
│   └── metrics/
│       ├── model_comparison.csv
│       ├── benchmark_comparison.csv
│       └── feature_importance.csv
└── reports/
    └── Forecasting Household Appliance Energy Consumption_.pdf
```

The notebooks are the executed analysis. Each one rebuilds `data/processed/appliance_hourly.csv` when that file is absent. `src/appliance_energy/` is the same logic as a package, with 17 tests. `scripts/run_pipeline.py` runs that package through to saved metrics.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Notebook 06 and `src/appliance_energy/models/foundation.py` need `torch` and `chronos-forecasting`. CPU PyTorch is enough:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install chronos-forecasting
```

Run any notebook in `notebooks/` from top to bottom. Notebooks 04, 05, and 06 write `outputs/forecasts/`. Run them before `notebooks/07_model_comparison.ipynb`, which reads those files (it also has an upload cell for a separate Colab session).

From the repository root, the full pipeline is:

```bash
python scripts/run_pipeline.py
python scripts/run_pipeline.py --full-search   # repeat SARIMAX and XGBoost search
pytest tests/ -v
```

The default pipeline reuses the SARIMAX order and XGBoost hyperparameters already chosen in notebooks 04 and 05. If Chronos-2 cannot load, the script prints the error, continues, and leaves `foundation_model` out of the saved results.

The default SARIMAX grid is p and q from 0 to 3 with d fixed at 0 (`notebooks/04_sarimax_model.ipynb`, `src/appliance_energy/models/sarimax.py`). Further limits are in notebook 07, "Limitations and future improvements".
