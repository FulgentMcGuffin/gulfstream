"""Wiring for the opt-in zscore/forecast stages inside ``produce_all_metrics``.

These exercise the exact function Graph 1 and Graph 2 call after every
segmentation (:func:`gulfstream.pipelines._shared.produce_all_metrics`), so
a pass here means the config-gated stages are correctly reachable from both
graphs without a full (slow) grid run.
"""

from datetime import date, timedelta

import numpy as np
import polars as pl

from gulfstream.common.config import Config, coerce_params
from gulfstream.common.results import SegmentResults
from gulfstream.pipelines._shared import produce_all_metrics

N_PER_REGIME = 30
N_FEATURES = 3
BKPTS = [N_PER_REGIME]


def _two_regime_df() -> pl.DataFrame:
    rng = np.random.default_rng(7)
    regime0 = rng.normal(0.0, 0.5, size=(N_PER_REGIME, N_FEATURES))
    regime1 = rng.normal(10.0, 0.5, size=(N_PER_REGIME, N_FEATURES))
    values = np.vstack([regime0, regime1])
    n = values.shape[0]
    start = date(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": pl.date_range(start, start + timedelta(days=n - 1), eager=True),
            **{f"f{i}": values[:, i] for i in range(N_FEATURES)},
        }
    )


def test_config_new_sections_default_disabled():
    cfg = Config()
    assert cfg.zscore.enabled is False
    assert cfg.bkpt_selection.enabled is False
    assert cfg.forecast.enabled is False


def test_produce_all_metrics_stages_disabled_by_default():
    df = _two_regime_df()
    params = coerce_params({"metrics": {"plot": False, "mode": "silent"}})
    baseline = SegmentResults(bkpts=list(BKPTS))

    result = produce_all_metrics(df, baseline, params)

    assert result.regime_zscores is None
    assert result.forecast is None


def test_produce_all_metrics_wires_zscore_and_forecast_when_enabled():
    df = _two_regime_df()
    params = coerce_params(
        {
            "metrics": {"plot": False, "mode": "silent"},
            "zscore": {"enabled": True, "method": "pooled"},
            "forecast": {
                "enabled": True,
                "method": "xgboost",
                "target": "f0",
                "future_steps": 3,
                "xgboost": {"n_lags": 5, "n_estimators": 10},
            },
        }
    )
    baseline = SegmentResults(bkpts=list(BKPTS))

    result = produce_all_metrics(df, baseline, params)

    assert result.regime_zscores is not None
    assert result.regime_zscores["method"] == "pooled"
    assert result.regime_zscores["z"].shape == (df.height, N_FEATURES)

    assert result.forecast is not None
    assert result.forecast["method"] == "xgboost"
    assert result.forecast["future"].shape == (3,)
