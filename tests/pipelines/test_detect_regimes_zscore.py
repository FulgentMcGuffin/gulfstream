"""Single-combination Graph 1 returns the grid result with opt-in fields."""

from datetime import date, timedelta

import numpy as np
import polars as pl

from gulfstream.api import detect_regimes

N = 80
BREAK = 40


def _mean_shift_frame() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    values = rng.normal(0.0, 0.3, size=(N, 2))
    values[BREAK:, 0] += 4.0
    values[BREAK:, 1] += 4.0
    start = date(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": pl.date_range(start, start + timedelta(days=N - 1), eager=True),
            "f0": values[:, 0],
            "f1": values[:, 1],
        }
    )


def _single_combo(log_dir: str) -> dict:
    return {
        "log": {"dir": log_dir, "level": "WARNING"},
        "metrics": {"mode": "display", "plot": False},
        "zscore": {"enabled": True, "method": "pooled"},
        "algo": {
            "dimred": ["raw"],
            "recursive_method": ["full"],
            "depth": [1],
            "search_method": ["dynp"],
            "detection_backend": ["kernel_ruptures"],
            "feature_map_approx_method": ["raw"],
            "num_mappings": [1],
            "ruptures_kernel_params": [{"kernel": "linear"}],
            "post_processing_method": ["nopost_processing"],
            "min_regime_length": [10],
        },
        "test": {
            "choice": ["hotelling_t2"],
            "lag": [{"method": "user_specified", "lag": 1}],
            "window": [{"method": "user_specified", "window": 15}],
            "sample_size": [{"method": "user_specified", "num_samples": 20}],
            "significance_level": [0.05],
        },
    }


def test_detect_regimes_single_combo_sets_regime_zscores(tmp_path):
    df = _mean_shift_frame()
    result = detect_regimes(df, _single_combo(str(tmp_path / "logs")))

    assert result is not None
    assert result.regime_zscores is not None
    assert result.regime_zscores["method"] == "pooled"
    assert result.regime_zscores["z"].shape == (df.height, 2)
