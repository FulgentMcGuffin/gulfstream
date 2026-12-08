"""Several kernel maps are concatenated for the ruptures search."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from gulfstream.common import frames
from gulfstream.detection.algorithm import find_and_test_bkpts
from gulfstream.features.kernel_map import feature_map_generator

_NUM_FEATURES = 4
_NUM_MAPPINGS = 3


def _frame(n: int = 40) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    start = datetime(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(n)],
            "f0": rng.normal(size=n),
            "f1": rng.normal(size=n),
        }
    )


def _params() -> dict:
    return {
        "algo": {
            "feature_map_approx_method": ["rff"],
            "feature_map_kernel_params": [{"kernel": "rbf", "gamma": 0.5}],
            "num_features": [_NUM_FEATURES],
            "num_mappings": [_NUM_MAPPINGS],
            "random_state": [11],
        }
    }


def test_three_mappings_widen_the_search_signal(monkeypatch) -> None:
    """``num_mappings: [3]`` makes the search width ``3 * num_features``.

    The accept/reject test stays on mapping 0, so its width is ``num_features``.
    """
    level = _frame()
    mapped = next(feature_map_generator(level, _params()))
    assert len(mapped.dfs) == _NUM_MAPPINGS
    assert frames.n_features(mapped.dfs[0]) == _NUM_FEATURES

    search_widths: list[int] = []
    test_widths: list[int] = []

    def _search(signal: np.ndarray, kernel_params: dict, **kwargs: object) -> list[int]:
        search_widths.append(int(signal.shape[1]))
        return [20]

    def _test(
        df: pl.DataFrame, bkpt: int, test_params: dict, **kwargs: object
    ) -> tuple:
        test_widths.append(frames.n_features(kwargs["mapped_df"]))
        return 0.0, 1.0, False

    monkeypatch.setattr("gulfstream.detection.algorithm.candidate_breakpoints", _search)
    monkeypatch.setattr(
        "gulfstream.detection.algorithm.bkpt_stat_tests.test_breakpoint", _test
    )
    find_and_test_bkpts(
        level,
        mapped.dfs,
        {
            "test": {
                "choice": "hotelling_t2",
                "window": {"method": "user_specified", "window": 10},
                "significance_level": 0.05,
            },
            "algo": {
                "depth": 1,
                "search_method": "dynp",
                "feature_map_approx_method": "rff",
                "ruptures_kernel_params": {"kernel": "linear"},
            },
        },
        [str(i) for i in range(level.height)],
    )
    assert search_widths == [_NUM_MAPPINGS * _NUM_FEATURES]
    assert test_widths == [_NUM_FEATURES]
