"""XGBoost lag-feature forecasting.

Ported from ``represent/src/xgboost_torch_cn_pred.py`` (``XGBoostForecastModel``)
and rewritten as small functions over polars frames, per gulfstream
convention (small functions, type hints, no matplotlib inside library code —
plotting is left to the caller / ``gulfstream.metrics.regime_plots``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import polars as pl
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

from gulfstream.common import frames

logger = logging.getLogger(__name__)

DATE_COL = frames.DATE_COL


def build_lag_features(df: pl.DataFrame, target: str, n_lags: int = 30) -> pl.DataFrame:
    """Add ``n_lags`` lagged columns of ``target`` and drop the lag warm-up rows.

    Args:
        df: Feature frame with a ``date`` column and a ``target`` column.
        target: Name of the column to forecast.
        n_lags: Number of lag columns to create (``{target}_lag_1`` ..
            ``{target}_lag_{n_lags}``).

    Returns:
        ``df`` with lag columns appended; rows with nulls from the lag
        warm-up period are dropped.

    Raises:
        KeyError: If ``target`` is not a column of ``df``.
    """
    if target not in df.columns:
        raise KeyError(f"'{target}' not in df columns: {df.columns}")
    lag_exprs = [
        pl.col(target).shift(lag).alias(f"{target}_lag_{lag}")
        for lag in range(1, n_lags + 1)
    ]
    return df.with_columns(lag_exprs).drop_nulls()


@dataclass
class ForecastMetrics:
    """MAE / RMSE on the held-out test split."""

    mae: float
    rmse: float


@dataclass
class XGBoostForecastResult:
    """Fitted model, held-out predictions, and error metrics."""

    model: XGBRegressor
    feature_columns: list[str]
    test_dates: list = field(default_factory=list)
    actuals: np.ndarray = field(default_factory=lambda: np.empty(0))
    predictions: np.ndarray = field(default_factory=lambda: np.empty(0))
    metrics: ForecastMetrics | None = None


def fit_xgboost_forecast(
    df: pl.DataFrame,
    target: str,
    n_lags: int = 30,
    train_split: float = 0.8,
    **xgb_params: object,
) -> XGBoostForecastResult:
    """Fit an XGBoost one-step-ahead forecaster on lagged features of ``target``.

    Args:
        df: Feature frame with a ``date`` column and a ``target`` column.
        target: Name of the column to forecast.
        n_lags: Number of lag features to build.
        train_split: Fraction of rows (after lagging) used for training.
        **xgb_params: Extra kwargs forwarded to ``XGBRegressor`` (default
            ``objective="reg:squarederror"``).

    Returns:
        Fitted model, the feature columns it was trained on, and held-out
        (test-split) predictions / metrics.
    """
    lagged = build_lag_features(df, target, n_lags)
    feature_columns = [c for c in lagged.columns if c not in (target, DATE_COL)]

    n = lagged.height
    train_size = int(n * train_split)
    train_df = lagged.slice(0, train_size)
    test_df = lagged.slice(train_size, n - train_size)

    X_train = train_df.select(feature_columns).to_numpy()
    y_train = train_df[target].to_numpy()
    X_test = test_df.select(feature_columns).to_numpy()
    y_test = test_df[target].to_numpy()

    params: dict[str, object] = {"objective": "reg:squarederror", **xgb_params}
    model = XGBRegressor(**params)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = float(mean_absolute_error(y_test, predictions))
    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    logger.info("XGBoost forecast for %r: MAE=%.4f RMSE=%.4f", target, mae, rmse)

    return XGBoostForecastResult(
        model=model,
        feature_columns=feature_columns,
        test_dates=(
            frames.dates_series(test_df).to_list()
            if DATE_COL in test_df.columns
            else []
        ),
        actuals=y_test,
        predictions=predictions,
        metrics=ForecastMetrics(mae=mae, rmse=rmse),
    )


def latest_lag_row(df: pl.DataFrame, target: str, n_lags: int) -> dict[str, float]:
    """Extract the most recent lag-feature row for rolling forecasts.

    Args:
        df: Feature frame with a ``date`` column and a ``target`` column
            (the same frame used to fit the model).
        target: Name of the forecasted column.
        n_lags: Number of lag features the model was trained on.

    Returns:
        Mapping of lag-column name to most recent value, suitable as
        ``last_row`` for :func:`predict_future`.
    """
    lagged = build_lag_features(df, target, n_lags)
    row = lagged.tail(1)
    return {c: float(row[c][0]) for c in row.columns if c not in (DATE_COL, target)}


def predict_future(
    result: XGBoostForecastResult,
    last_row: dict[str, float],
    target: str,
    n_lags: int,
    future_steps: int = 10,
) -> np.ndarray:
    """Iteratively roll ``result.model`` forward ``future_steps`` steps.

    Args:
        result: Output of :func:`fit_xgboost_forecast`.
        last_row: Mapping of lag-column name to value for the most recent
            observed row, e.g. from :func:`latest_lag_row`.
        target: Name of the forecasted column (used to name lag columns).
        n_lags: Number of lag features the model was trained on.
        future_steps: Number of future one-step predictions to produce.

    Returns:
        Array of ``future_steps`` predicted values.

    Notes:
        The source ``represent`` implementation's rolling-window update had
        a bug: on the first shift it assigned the *column name string*
        ``self.target_column`` into the lag slot instead of a numeric value
        (``new_row[f'lag_{lag}'] = ... if lag > 1 else self.target_column``).
        This port instead shifts every lag down by one and inserts the new
        prediction at ``lag_1``, which is the intended rolling-forecast
        update.
    """
    state = dict(last_row)
    predictions = np.empty(future_steps, dtype=float)
    for step in range(future_steps):
        x = np.array([[state[c] for c in result.feature_columns]], dtype=float)
        pred = float(result.model.predict(x)[0])
        predictions[step] = pred
        for lag in range(n_lags, 1, -1):
            state[f"{target}_lag_{lag}"] = state[f"{target}_lag_{lag - 1}"]
        state[f"{target}_lag_1"] = pred
    return predictions
