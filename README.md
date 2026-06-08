# Retail Revenue Forecasting — 8-Model Comparison

Forecasting daily revenue for a UK-based online retailer by turning a raw
transaction log into a daily time series, then training and comparing **8
models spanning classic ML and deep learning** on the exact same
chronological train/test split.

## Dataset

[`OnlineRetail.csv`](OnlineRetail.csv) ("Online Retail Data Set", UCI / Kaggle,
CC0 public domain) contains ~542k line items from invoices issued between
**2010-12-01 and 2011-12-09** by a UK-based online gift retailer:

| Column | Description |
|---|---|
| InvoiceNo | Invoice identifier (prefixed `C` for cancellations) |
| StockCode | Product code |
| Description | Product name |
| Quantity | Units sold per line item |
| InvoiceDate | Timestamp of the transaction |
| UnitPrice | Unit price (£) |
| CustomerID | Customer identifier (~25% missing) |
| Country | Customer's country (38 countries, ~91% UK) |

> The CSV (45 MB) is excluded from version control via `.gitignore` — place
> a copy named `OnlineRetail.csv` in the project root before running anything
> (search Kaggle/UCI for "Online Retail Data Set" / "Online Retail").

## Problem framing

The raw data has no ready-made prediction target, so the pipeline
(`src/data_preprocessing.py`) builds one:

1. **Clean** — drop cancelled invoices (`InvoiceNo` starting with `C`) and
   rows with non-positive quantity/price, then derive `Revenue = Quantity × UnitPrice`.
2. **Aggregate to a daily series** — sum revenue per calendar day and
   reindex to a continuous date range (gaps such as the retailer's weekly
   closing days are filled with zero revenue rather than dropped — about
   18% of days have no recorded sales, mostly Saturdays).
3. **Engineer features**:
   - *Tabular* (for the classic ML models and the MLP): calendar features
     (day-of-week, month, weekend/month-start/month-end flags, ...) plus
     lag features (`Revenue` 1/2/3/7/14 days ago) and rolling
     mean/std (7/14-day windows).
   - *Sequence* (for LSTM/GRU): sliding 14-day windows of
     `[Revenue, DayOfWeek, Month, IsWeekend]` used to predict the next day's revenue.
4. **Chronological split** — the last 20% of days (2011-09-29 → 2011-12-09,
   72 days) is held out as the test set; the remaining 288 days are used for
   training (with a further chronological slice used for early stopping in
   the deep-learning models). No shuffling — this is a forecasting problem.

## The 8 models

| # | Model | Type | Library | Input |
|---|---|---|---|---|
| 1 | Linear Regression | Classic ML | scikit-learn | tabular features |
| 2 | Random Forest | Classic ML | scikit-learn | tabular features |
| 3 | XGBoost | Classic ML | xgboost | tabular features |
| 4 | LightGBM | Classic ML | lightgbm | tabular features |
| 5 | SVR (RBF kernel) | Classic ML | scikit-learn | tabular features (scaled) |
| 6 | MLP (feed-forward NN) | Deep Learning | PyTorch | tabular features (scaled) |
| 7 | LSTM | Deep Learning | PyTorch | 14-day sequence windows |
| 8 | GRU | Deep Learning | PyTorch | 14-day sequence windows |

All eight are wrapped behind a uniform `fit(X, y)` / `predict(X)` interface
(`src/models/ml_models.py`, `src/models/dl_models.py`) so `src/train.py` can
train, time and evaluate them through one shared loop.

## Evaluation

Each model is scored on the held-out test period with:

- **MAE** — mean absolute error (£)
- **RMSE** — root mean squared error (£)
- **SMAPE** — symmetric mean absolute percentage error (%); used instead of
  plain MAPE because ~18% of days have zero actual revenue, which makes
  ordinary MAPE diverge
- **R²** — coefficient of determination

## Running it

```bash
pip install -r requirements.txt
python src/train.py
```

This prints a leaderboard to the console and writes to `results/`:

- `model_comparison.csv` — metrics + training time for all 8 models
- `predictions_vs_actual.png` — actual vs. predicted daily revenue per model over the test period
- `metric_comparison.png` — bar charts ranking the models on each metric

## Results

(From the run committed in `results/model_comparison.csv`; numbers will vary
slightly run to run for the neural models due to random initialization.)

| Model | Type | MAE (£) | RMSE (£) | SMAPE (%) | R² | Train time (s) |
|---|---|---:|---:|---:|---:|---:|
| Random Forest | ML | 13,238 | 23,524 | 52.2 | **0.43** | 0.9 |
| LightGBM | ML | 14,880 | 24,815 | 55.2 | 0.36 | 0.2 |
| Linear Regression | ML | 15,659 | 24,927 | 55.7 | 0.36 | 0.0 |
| MLP | DL | 16,652 | 25,830 | 56.5 | 0.31 | 3.5 |
| XGBoost | ML | 16,147 | 26,347 | 57.9 | 0.28 | 0.5 |
| LSTM | DL | 19,903 | 29,839 | 65.3 | 0.08 | 2.2 |
| GRU | DL | 20,013 | 30,159 | 66.3 | 0.06 | 5.6 |
| SVR | ML | 30,986 | 38,843 | 91.2 | -0.56 | 0.0 |

**Takeaways**

- A tree ensemble (**Random Forest**) wins on every metric — with ~290
  daily samples, engineered lag/rolling/calendar features give tree models
  more than enough signal, and they aren't prone to overfitting at this scale.
- The **deep-learning models lag the top classic ML models** here: ~290
  training days is a small sample for a network to learn temporal structure
  from scratch, whereas hand-crafted lag/rolling features hand the same
  information to the simpler models directly. The MLP (which consumes the
  *same* engineered features as the ML models) closes much of the gap to the
  boosted trees, while the sequence models (LSTM/GRU), which must learn
  temporal patterns purely from raw windows, fare worst.
- **SVR underperforms** (negative R²) — an RBF kernel without careful
  hyperparameter search struggles with this noisy, non-stationary series.
- Spikes near the test period's end (the pre-Christmas peak in
  Nov/Dec 2011) are under-predicted by every model — see
  `results/predictions_vs_actual.png` — a reminder that purely
  history-based models struggle to extrapolate beyond the seasonal range
  seen during training.

## Project structure

```
.
├── OnlineRetail.csv          # raw dataset (gitignored — see Dataset section)
├── requirements.txt
├── results/
│   ├── model_comparison.csv
│   ├── predictions_vs_actual.png
│   └── metric_comparison.png
└── src/
    ├── data_preprocessing.py # cleaning, daily aggregation, feature engineering
    ├── train.py              # trains & evaluates all 8 models, builds comparison artifacts
    └── models/
        ├── ml_models.py      # Linear Regression, Random Forest, XGBoost, LightGBM, SVR
        └── dl_models.py      # MLP, LSTM, GRU (PyTorch) behind a shared fit/predict wrapper
```
