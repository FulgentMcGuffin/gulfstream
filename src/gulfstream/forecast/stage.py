"""Opt-in post-regime forecasting stage, wired into ``produce_all_metrics``.

Dispatches to :mod:`gulfstream.forecast.xgboost_forecast` or
:mod:`gulfstream.forecast.tcn_forecast` based on ``forecast.method``. Fits on
the full series (not per-regime) — pair with the ``zscore`` stage separately
for a regime-conditioned view.
"""

from __future__ import annotations

import logging

import polars as pl

from gulfstream.common import frames
from gulfstream.common.results import SegmentResults
from gulfstream.forecast import tcn_forecast, xgboost_forecast

logger = logging.getLogger(__name__)


def evaluate_forecast(
    df: pl.DataFrame,
    params: dict,
    baseline: SegmentResults,
) -> SegmentResults:
    """Attach a post-regime forecast to ``baseline`` (``forecast`` section).

    Opt-in via ``forecast.enabled`` (see
    :class:`gulfstream.common.config.ForecastConfig`); returns ``baseline``
    unchanged otherwise. Any failure (e.g. too little data for the chosen
    ``n_lags`` / ``seq_length``) is logged and swallowed — a forecast never
    breaks Graph 1 / Graph 2.

    Args:
        df: Feature frame the segmentation was computed on.
        params: Coerced params dict (post ``coerce_params``).
        baseline: Segmentation result to annotate in place.

    Returns:
        ``baseline`` with ``forecast`` set to a dict of method, metrics,
        held-out test predictions/actuals, and the rolled-forward future.
    """
    cfg = params.get("forecast") or {}
    if not cfg.get("enabled", False):
        return baseline

    method = str(cfg.get("method", "xgboost")).lower()
    future_steps = int(cfg.get("future_steps", 10))

    try:
        if method == "tcn":
            baseline.forecast = _run_tcn(df, cfg, future_steps)
        else:
            baseline.forecast = _run_xgboost(df, cfg, future_steps)
    except Exception:
        logger.exception(
            "forecast stage (%s) failed; leaving baseline.forecast unset.", method
        )
    return baseline


def _run_xgboost(df: pl.DataFrame, cfg: dict, future_steps: int) -> dict:
    sub = cfg.get("xgboost") or {}
    target = cfg.get("target") or frames.feature_columns(df)[0]
    n_lags = int(sub.get("n_lags", 30))
    train_split = float(sub.get("train_split", 0.8))
    n_estimators = int(sub.get("n_estimators", 100))

    result = xgboost_forecast.fit_xgboost_forecast(
        df, target, n_lags=n_lags, train_split=train_split, n_estimators=n_estimators
    )
    last_row = xgboost_forecast.latest_lag_row(df, target, n_lags)
    future = xgboost_forecast.predict_future(
        result, last_row, target, n_lags, future_steps
    )
    return {
        "method": "xgboost",
        "target": target,
        "metrics": {"mae": result.metrics.mae, "rmse": result.metrics.rmse},
        "test_dates": result.test_dates,
        "test_predictions": result.predictions,
        "test_actuals": result.actuals,
        "future": future,
    }


def _run_tcn(df: pl.DataFrame, cfg: dict, future_steps: int) -> dict:
    sub = cfg.get("tcn") or {}
    seq_length = int(sub.get("seq_length", 30))
    result = tcn_forecast.fit_tcn_forecast(
        df,
        seq_length=seq_length,
        num_channels=sub.get("num_channels"),
        kernel_size=int(sub.get("kernel_size", 2)),
        dropout=float(sub.get("dropout", 0.2)),
        learning_rate=float(sub.get("learning_rate", 1e-3)),
        batch_size=int(sub.get("batch_size", 64)),
        max_epochs=int(sub.get("max_epochs", 20)),
        train_split=float(sub.get("train_split", 0.8)),
    )
    X, _y = tcn_forecast.build_sequences(df, seq_length)
    future = tcn_forecast.predict_future(result, X[-1], future_steps)
    return {
        "method": "tcn",
        "feature_columns": result.feature_columns,
        "metrics": result.metrics,
        "test_predictions": result.predictions,
        "test_actuals": result.actuals,
        "future": future,
    }
