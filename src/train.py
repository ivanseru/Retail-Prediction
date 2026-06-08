"""Train and compare 8 forecasting models (5 classic ML + 3 deep learning)
on the daily-revenue series derived from the UK Online Retail transaction log.

Usage:
    python src/train.py

Outputs (written to results/):
    model_comparison.csv     - MAE / RMSE / SMAPE / R2 / training time per model
    predictions_vs_actual.png- test-period actual vs. predicted revenue
    metric_comparison.png    - bar charts ranking the models per metric
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_preprocessing import (  # noqa: E402
    SEQUENCE_FEATURES,
    build_daily_series,
    build_sequence_dataset,
    build_tabular_dataset,
    chronological_split,
    clean_transactions,
    load_raw_data,
    make_feature_frame,
)
from models.dl_models import DL_MODEL_FACTORIES  # noqa: E402
from models.ml_models import ML_MODEL_FACTORIES  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "OnlineRetail.csv"
RESULTS_DIR = ROOT / "results"
WINDOW = 14
TEST_FRACTION = 0.2


def symmetric_mape(y_true, y_pred) -> float:
    """SMAPE, in percent. Unlike MAPE it stays bounded ([0, 200]) when the
    actual is zero - which happens often here (~18% of days have no recorded
    sales, e.g. weekly closing days), and would otherwise blow up MAPE.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    denom = (np.abs(y_true) + np.abs(y_pred))
    ratio = np.where(denom == 0, 0.0, np.abs(y_true - y_pred) / np.where(denom == 0, 1.0, denom))
    return float(np.mean(ratio) * 200)


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "SMAPE": symmetric_mape(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def load_datasets():
    raw = load_raw_data(str(DATA_PATH))
    cleaned = clean_transactions(raw)
    daily = build_daily_series(cleaned)

    feat, feature_cols = make_feature_frame(daily)
    X_tab, y_tab, dates_tab = build_tabular_dataset(feat, feature_cols)
    X_seq, y_seq, dates_seq = build_sequence_dataset(daily, SEQUENCE_FEATURES, window=WINDOW)

    assert len(X_tab) == len(X_seq), "tabular/sequence dataset lengths must match"
    assert (dates_tab == dates_seq).all(), "tabular/sequence datasets must align in time"

    return daily, feature_cols, (X_tab, y_tab), (X_seq, y_seq), dates_tab


def run_model(name, kind, fit_predict_fn, X_train, y_train, X_test, y_test, results, predictions):
    t0 = time.time()
    preds = fit_predict_fn(X_train, y_train, X_test)
    elapsed = time.time() - t0

    metrics = regression_metrics(y_test, preds)
    metrics.update(Model=name, Type=kind, TrainSeconds=round(elapsed, 2))
    results.append(metrics)
    predictions[name] = preds

    print(
        f"  {name:<16} ({kind})  "
        f"MAE={metrics['MAE']:.1f}  RMSE={metrics['RMSE']:.1f}  "
        f"SMAPE={metrics['SMAPE']:.1f}%  R2={metrics['R2']:.3f}  "
        f"[{elapsed:.1f}s]"
    )


def plot_predictions(test_dates, y_test, predictions: dict, path: Path):
    n_models = len(predictions)
    n_cols = 2
    n_rows = int(np.ceil(n_models / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.2 * n_rows), sharex=True)
    axes = np.asarray(axes).ravel()

    for ax, (name, preds) in zip(axes, predictions.items()):
        ax.plot(test_dates, y_test, label="Actual", color="black", linewidth=1.5)
        ax.plot(test_dates, preds, label="Predicted", color="tab:orange", linewidth=1.3)
        ax.set_title(name)
        ax.legend(fontsize=8)
        ax.tick_params(axis="x", rotation=30)

    for ax in axes[n_models:]:
        ax.axis("off")

    fig.suptitle("Daily revenue: actual vs. predicted (test period)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_metric_bars(results_df: pd.DataFrame, path: Path):
    metrics = ["MAE", "RMSE", "SMAPE", "R2"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(18, 4.5))

    for ax, metric in zip(axes, metrics):
        ascending = metric != "R2"  # lower is better, except R2 (higher is better)
        ordered = results_df.sort_values(metric, ascending=ascending)
        colors = ["tab:green" if t == "DL" else "tab:blue" for t in ordered["Type"]]
        ax.barh(ordered["Model"], ordered[metric], color=colors)
        ax.set_title(metric)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color="tab:blue", label="Classic ML"),
        plt.Rectangle((0, 0), 1, 1, color="tab:green", label="Deep Learning"),
    ]
    fig.suptitle("Model comparison across metrics (test period, lower is better except R2)",
                 fontsize=13, y=1.08)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading and preparing data...")
    daily, feature_cols, (X_tab, y_tab), (X_seq, y_seq), dates = load_datasets()
    print(f"  Daily series: {len(daily)} days  |  Modeling samples: {len(X_tab)}")
    print(f"  Tabular features ({len(feature_cols)}): {feature_cols}")
    print(f"  Sequence shape: {X_seq.shape} (window={WINDOW}, features={SEQUENCE_FEATURES})")

    train_idx, test_idx = chronological_split(len(X_tab), test_fraction=TEST_FRACTION)
    test_dates = dates[test_idx]
    print(
        f"  Train: {len(train_idx)} days ({dates[train_idx[0]].date()} - {dates[train_idx[-1]].date()})  |  "
        f"Test: {len(test_idx)} days ({test_dates[0].date()} - {test_dates[-1].date()})"
    )

    X_tab_train, X_tab_test = X_tab[train_idx], X_tab[test_idx]
    y_tab_train, y_tab_test = y_tab[train_idx], y_tab[test_idx]
    X_seq_train, X_seq_test = X_seq[train_idx], X_seq[test_idx]
    y_seq_train, y_seq_test = y_seq[train_idx], y_seq[test_idx]

    results = []
    predictions = {}

    print("\nTraining classic ML models (tabular features)...")
    for name, factory in ML_MODEL_FACTORIES.items():
        def fit_predict(Xtr, ytr, Xte, factory=factory):
            model = factory()
            model.fit(Xtr, ytr)
            return model.predict(Xte)

        run_model(name, "ML", fit_predict, X_tab_train, y_tab_train, X_tab_test, y_tab_test,
                  results, predictions)

    print("\nTraining deep learning models...")

    def fit_predict_mlp(Xtr, ytr, Xte):
        model = DL_MODEL_FACTORIES["MLP"](n_features=Xtr.shape[1])
        model.fit(Xtr, ytr)
        return model.predict(Xte)

    run_model("MLP", "DL", fit_predict_mlp, X_tab_train, y_tab_train, X_tab_test, y_tab_test,
              results, predictions)

    for name in ("LSTM", "GRU"):
        def fit_predict_seq(Xtr, ytr, Xte, name=name):
            model = DL_MODEL_FACTORIES[name](n_features=Xtr.shape[-1])
            model.fit(Xtr, ytr)
            return model.predict(Xte)

        run_model(name, "DL", fit_predict_seq, X_seq_train, y_seq_train, X_seq_test, y_seq_test,
                  results, predictions)

    results_df = pd.DataFrame(results)[["Model", "Type", "MAE", "RMSE", "SMAPE", "R2", "TrainSeconds"]]
    results_df = results_df.sort_values("RMSE").reset_index(drop=True)
    results_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    print("\n=== Final comparison (sorted by RMSE, lower is better) ===")
    print(results_df.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    plot_predictions(test_dates, y_tab_test, predictions, RESULTS_DIR / "predictions_vs_actual.png")
    plot_metric_bars(results_df, RESULTS_DIR / "metric_comparison.png")
    print(f"\nSaved comparison table and plots to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
