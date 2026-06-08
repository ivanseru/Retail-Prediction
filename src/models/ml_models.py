"""Classic machine-learning regressors used in the model comparison.

Each factory returns an unfitted scikit-learn-compatible estimator (or a
small Pipeline wrapping one) so the training loop can treat all of them
uniformly via .fit(X, y) / .predict(X).
"""
from __future__ import annotations

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

RANDOM_STATE = 42


def build_linear_regression():
    return LinearRegression()


def build_random_forest():
    return RandomForestRegressor(
        n_estimators=400,
        max_depth=8,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def build_xgboost():
    return XGBRegressor(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )


def build_lightgbm():
    return LGBMRegressor(
        n_estimators=400,
        max_depth=4,
        num_leaves=15,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )


def build_svr():
    # SVR is scale-sensitive, so it is wrapped in a standardising pipeline.
    return make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale"))


ML_MODEL_FACTORIES = {
    "LinearRegression": build_linear_regression,
    "RandomForest": build_random_forest,
    "XGBoost": build_xgboost,
    "LightGBM": build_lightgbm,
    "SVR": build_svr,
}
