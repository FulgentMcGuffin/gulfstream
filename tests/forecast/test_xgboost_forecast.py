"""XGBoost lag-feature forecasting: feature construction, fit, and rollout."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from gulfstream.forecast.xgboost_forecast import (
    build_lag_features,
    fit_xgboost_forecast,
    latest_lag_row,
    predict_future,
)

N_ROWS = 200
N_LAGS = 5
TARGET = "value"


def _synthetic_df() -> pl.DataFrame:
    t = np.arange(N_ROWS)
    values = np.sin(t / 5.0) + 0.01 * t
    start = date(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": pl.date_range(
                start, start + timedelta(days=N_ROWS - 1), eager=True
            ),
            TARGET: values,
        }
    )


def test_build_lag_features_shape_and_columns():
    df = _synthetic_df()
    lagged = build_lag_features(df, TARGET, N_LAGS)
    assert lagged.height == N_ROWS - N_LAGS
    for lag in range(1, N_LAGS + 1):
        assert f"{TARGET}_lag_{lag}" in lagged.columns


def test_build_lag_features_missing_target_raises():
    df = _synthetic_df()
    with pytest.raises(KeyError):
        build_lag_features(df, "missing_column", N_LAGS)


def test_fit_xgboost_forecast_produces_finite_metrics_and_matching_shapes():
    df = _synthetic_df()
    result = fit_xgboost_forecast(
        df, TARGET, n_lags=N_LAGS, train_split=0.8, n_estimators=20
    )

    assert len(result.feature_columns) == N_LAGS
    assert result.predictions.shape == result.actuals.shape
    assert len(result.test_dates) == result.predictions.shape[0]
    assert np.isfinite(result.metrics.mae)
    assert np.isfinite(result.metrics.rmse)
    # A smooth sine + trend series should be forecastable well above noise.
    assert result.metrics.mae < 1.0


def test_latest_lag_row_keys_match_feature_columns():
    df = _synthetic_df()
    result = fit_xgboost_forecast(df, TARGET, n_lags=N_LAGS, n_estimators=20)
    row = latest_lag_row(df, TARGET, N_LAGS)
    assert set(row.keys()) == set(result.feature_columns)


def test_predict_future_returns_requested_number_of_steps():
    df = _synthetic_df()
    result = fit_xgboost_forecast(df, TARGET, n_lags=N_LAGS, n_estimators=20)
    row = latest_lag_row(df, TARGET, N_LAGS)
    future = predict_future(result, row, TARGET, N_LAGS, future_steps=7)
    assert future.shape == (7,)
    assert np.all(np.isfinite(future))
