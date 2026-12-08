"""TCN forecasting: windowing, fit, and rollout shape/finiteness checks."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from gulfstream.forecast.tcn_forecast import (
    build_sequences,
    fit_tcn_forecast,
    predict_future,
)

N_ROWS = 80
SEQ_LENGTH = 8
N_FEATURES = 2


def _synthetic_df() -> pl.DataFrame:
    rng = np.random.default_rng(1)
    t = np.arange(N_ROWS)
    values = np.stack(
        [
            np.sin(t / 4.0) + 0.02 * rng.standard_normal(N_ROWS)
            for _ in range(N_FEATURES)
        ],
        axis=1,
    )
    start = date(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": pl.date_range(
                start, start + timedelta(days=N_ROWS - 1), eager=True
            ),
            **{f"f{i}": values[:, i] for i in range(N_FEATURES)},
        }
    )


def test_build_sequences_shapes():
    df = _synthetic_df()
    X, y = build_sequences(df, SEQ_LENGTH)
    assert X.shape == (N_ROWS - SEQ_LENGTH, SEQ_LENGTH, N_FEATURES)
    assert y.shape == (N_ROWS - SEQ_LENGTH, N_FEATURES)
    # y[i] should be exactly the row right after window i.
    np.testing.assert_allclose(y[0], X[1, -1])


def test_fit_tcn_forecast_produces_finite_metrics_and_matching_shapes():
    df = _synthetic_df()
    result = fit_tcn_forecast(
        df,
        seq_length=SEQ_LENGTH,
        num_channels=[8, 8],
        max_epochs=2,
        train_split=0.8,
    )
    assert result.feature_columns == ["f0", "f1"]
    assert result.predictions.shape == result.actuals.shape
    assert result.predictions.shape[1] == N_FEATURES
    assert np.isfinite(result.metrics["mae"])
    assert np.isfinite(result.metrics["rmse"])


def test_fit_tcn_forecast_rejects_too_few_windows():
    df = _synthetic_df().head(SEQ_LENGTH)  # 0 usable windows
    with pytest.raises(ValueError):
        fit_tcn_forecast(df, seq_length=SEQ_LENGTH, max_epochs=1)


def test_predict_future_returns_requested_number_of_steps():
    df = _synthetic_df()
    result = fit_tcn_forecast(
        df,
        seq_length=SEQ_LENGTH,
        num_channels=[8, 8],
        max_epochs=2,
    )
    X, _ = build_sequences(df, SEQ_LENGTH)
    last_window = X[-1]
    future = predict_future(result, last_window, future_steps=5)
    assert future.shape == (5, N_FEATURES)
    assert np.all(np.isfinite(future))
