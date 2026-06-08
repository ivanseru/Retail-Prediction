"""Data loading, cleaning and feature engineering for the daily-revenue
forecasting task built on top of the UK "Online Retail" transaction log.

The raw file is a line-item transaction log (one row per product line on an
invoice). We turn it into a daily time series of total revenue and derive two
parallel feature representations from it:

  * a tabular representation (lag/rolling/calendar features) consumed by the
    classic ML models and the MLP, and
  * a sliding-window sequence representation consumed by the LSTM/GRU models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RAW_COLUMNS = [
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country",
]

DEFAULT_LAGS = (1, 2, 3, 7, 14)
DEFAULT_ROLLING_WINDOWS = (7, 14)


def load_raw_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding="ISO-8859-1")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], format="%m/%d/%Y %H:%M")
    return df


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Drop cancellations/returns and invalid price/quantity rows, add Revenue."""
    out = df.copy()
    out = out[~out["InvoiceNo"].astype(str).str.startswith("C")]
    out = out[(out["Quantity"] > 0) & (out["UnitPrice"] > 0)]
    out["Revenue"] = out["Quantity"] * out["UnitPrice"]
    return out


def build_daily_series(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cleaned line items into one row per calendar day.

    Days with zero recorded transactions (e.g. UK bank holidays) are filled
    with zeros so the series has no gaps - required for lag/rolling features
    and for the sequence models.
    """
    daily = (
        df.set_index("InvoiceDate")
        .resample("D")
        .agg(
            Revenue=("Revenue", "sum"),
            Quantity=("Quantity", "sum"),
            NumInvoices=("InvoiceNo", "nunique"),
            NumCustomers=("CustomerID", "nunique"),
            NumProducts=("StockCode", "nunique"),
        )
    )
    full_range = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_range, fill_value=0.0)
    daily.index.name = "Date"
    return daily


def add_calendar_features(daily: pd.DataFrame) -> pd.DataFrame:
    out = daily.copy()
    idx = out.index
    out["DayOfWeek"] = idx.dayofweek
    out["Month"] = idx.month
    out["DayOfMonth"] = idx.day
    out["WeekOfYear"] = idx.isocalendar().week.astype(int)
    out["IsWeekend"] = (idx.dayofweek >= 5).astype(int)
    out["IsMonthStart"] = idx.is_month_start.astype(int)
    out["IsMonthEnd"] = idx.is_month_end.astype(int)
    out["DaysSinceStart"] = (idx - idx.min()).days
    return out


def add_lag_and_rolling_features(
    daily: pd.DataFrame,
    target_col: str = "Revenue",
    lags=DEFAULT_LAGS,
    windows=DEFAULT_ROLLING_WINDOWS,
) -> pd.DataFrame:
    out = daily.copy()
    for lag in lags:
        out[f"{target_col}_lag_{lag}"] = out[target_col].shift(lag)
    for window in windows:
        shifted = out[target_col].shift(1)
        out[f"{target_col}_roll_mean_{window}"] = shifted.rolling(window).mean()
        out[f"{target_col}_roll_std_{window}"] = shifted.rolling(window).std()
    return out


CALENDAR_FEATURES = [
    "DayOfWeek", "Month", "DayOfMonth", "WeekOfYear",
    "IsWeekend", "IsMonthStart", "IsMonthEnd", "DaysSinceStart",
]


def make_feature_frame(
    daily: pd.DataFrame,
    target_col: str = "Revenue",
    lags=DEFAULT_LAGS,
    windows=DEFAULT_ROLLING_WINDOWS,
):
    """Build the full engineered frame and the tabular feature column list."""
    feat = add_calendar_features(daily)
    feat = add_lag_and_rolling_features(feat, target_col=target_col, lags=lags, windows=windows)
    feature_cols = (
        CALENDAR_FEATURES
        + [f"{target_col}_lag_{lag}" for lag in lags]
        + [f"{target_col}_roll_mean_{w}" for w in windows]
        + [f"{target_col}_roll_std_{w}" for w in windows]
    )
    feat = feat.dropna(subset=feature_cols).copy()
    return feat, feature_cols


def build_tabular_dataset(feat: pd.DataFrame, feature_cols, target_col="Revenue"):
    X = feat[feature_cols].to_numpy(dtype=np.float64)
    y = feat[target_col].to_numpy(dtype=np.float64)
    dates = feat.index
    return X, y, dates


def build_sequence_dataset(daily: pd.DataFrame, feature_cols, target_col="Revenue", window=14):
    """Sliding-window sequences: X[i] = features for days [i, i+window),
    y[i] = target on day i+window. Used by the recurrent (LSTM/GRU) models.
    """
    feat = add_calendar_features(daily)
    cols = [target_col] + [c for c in feature_cols if c != target_col]
    values = feat[cols].to_numpy(dtype=np.float64)
    target = feat[target_col].to_numpy(dtype=np.float64)

    X, y, dates = [], [], []
    for i in range(len(feat) - window):
        X.append(values[i: i + window])
        y.append(target[i + window])
        dates.append(feat.index[i + window])
    return np.asarray(X), np.asarray(y), pd.DatetimeIndex(dates)


def chronological_split(n_samples: int, test_fraction: float = 0.2):
    n_test = max(1, int(round(n_samples * test_fraction)))
    n_train = n_samples - n_test
    return np.arange(n_train), np.arange(n_train, n_samples)


SEQUENCE_FEATURES = ["DayOfWeek", "Month", "IsWeekend"]


if __name__ == "__main__":
    raw = load_raw_data("OnlineRetail.csv")
    cleaned = clean_transactions(raw)
    daily = build_daily_series(cleaned)
    print("Daily series shape:", daily.shape)
    print(daily.head())

    feat, feature_cols = make_feature_frame(daily)
    X, y, dates = build_tabular_dataset(feat, feature_cols)
    print("Tabular dataset:", X.shape, y.shape, "from", dates.min(), "to", dates.max())

    Xs, ys, sdates = build_sequence_dataset(daily, SEQUENCE_FEATURES, window=14)
    print("Sequence dataset:", Xs.shape, ys.shape)
