"""DMD breakpoints are window indices until ``convert_results`` maps them."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from gulfstream.common.results import AlgoResults, SegmentResults
from gulfstream.detection.time_index import convert_results
from gulfstream.pipelines.single_pass import run_single_segmentation

# Window 40, stride 4: original = window_index * 4 + 20.
# Window index 70 is original row 300. Window index 150 is 620, past n=600.


def _dmd_params() -> dict:
    return {"algo": {"dimred": "dmd", "dmd_stride": 4, "dmd_rolling_window": 40}}


def test_convert_results_maps_dmd_breakpoints_before_clamp() -> None:
    raw = SegmentResults(
        bkpts=[70, 150],
        invalid_bkpts=[10],
        stats={70: (1.5, 0.01), 150: (2.0, 0.2)},
        hierarchy={70: 1, 150: 1, 10: 2},
        labels=[0] * 146,
        params=_dmd_params(),
    )
    converted = convert_results(raw, 600)
    assert isinstance(converted, SegmentResults)
    assert converted.bkpts == [300]
    assert converted.invalid_bkpts == [60]
    assert converted.stats == {300: (1.5, 0.01)}
    assert converted.hierarchy == {300: 1}
    assert len(converted.labels) == 600
    assert converted.labels is not None
    assert converted.labels[299] == 0
    assert converted.labels[300] == 1
    assert converted.state_labels is None


def test_non_dmd_breakpoints_stay_on_their_index() -> None:
    raw = SegmentResults(
        bkpts=[70],
        stats={70: (1.0, 0.05)},
        hierarchy={70: 1},
        labels=None,
        params={"algo": {"dimred": "pca"}},
    )
    converted = convert_results(raw, 120)
    assert converted.bkpts == [70]
    assert converted.stats == {70: (1.0, 0.05)}
    assert converted.hierarchy == {70: 1}


def test_algo_results_dmd_breakpoints_map_and_state_labels_stay_unset() -> None:
    raw = AlgoResults(bkpts=[70], labels=[0] * 146, params=_dmd_params())
    converted = convert_results(raw, 600)
    assert isinstance(converted, AlgoResults)
    assert converted.bkpts == [300]
    assert converted.labels[299] == 0
    assert converted.labels[300] == 1
    assert converted.state_labels is None


def _var1_dynamics_change(
    seed: int = 0, n: int = 600, break_at: int = 300
) -> pl.DataFrame:
    """2-D diagonal VAR(1): ρ = 0.85 before ``break_at``, ρ = −0.85 after.

    Innovations are N(0, 0.3²). The coefficient sign flip is a dynamics
    change with the same innovation scale on both sides.
    """
    rho = 0.85
    scale = 0.3
    rng = np.random.default_rng(seed)
    series = np.zeros((n, 2))
    series[0] = rng.normal(scale=scale, size=2)
    for t in range(1, n):
        sign = 1.0 if t < break_at else -1.0
        shock = rng.normal(scale=scale, size=2)
        series[t] = sign * rho * series[t - 1] + shock
    start = datetime(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(n)],
            "f0": series[:, 0],
            "f1": series[:, 1],
        }
    )


def _dmd_segmentation_params() -> dict:
    return {
        "algo": {
            "dimred": ["dmd"],
            "rank": [2],
            "dmd_rolling_window": [40],
            "dmd_stride": [4],
            "depth": [1],
            "search_method": ["dynp"],
            "detection_backend": ["kernel_ruptures"],
            "feature_map_approx_method": ["raw"],
            "num_mappings": [1],
            "ruptures_kernel_params": [{"kernel": "linear"}],
            "post_processing_method": ["nopost_processing"],
            "min_regime_length": [10],
            "random_state": [0],
        },
        "test": {
            "choice": ["hotelling_t2"],
            "window": [{"method": "user_specified", "window": 20}],
            "significance_level": [0.05],
        },
        "metrics": {"mode": "off", "plot": False},
    }


def test_var1_dynamics_break_lands_near_row_300() -> None:
    """A mapped DMD break is an original-row index, not a window index.

    Window 40 and stride 4 put the unmapped split near
    ``(300 - 20) / 4 ≈ 70``. After ``convert_results`` the kept break is
    within 25 rows of 300.
    """
    result = run_single_segmentation(
        _var1_dynamics_change(), _dmd_segmentation_params()
    )
    assert result.bkpts
    nearest = min(result.bkpts, key=lambda bkpt: abs(bkpt - 300))
    assert abs(nearest - 300) <= 25
