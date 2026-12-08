"""Ruptures cost bandwidth is computed on the mapped search segment."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from gulfstream.common import utils
from gulfstream.detection.algorithm import (
    find_and_test_bkpts,
    kernel_ruptures_generator,
)
from gulfstream.features.kernel_map import map_data


def _level_frame(n: int = 40) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    start = datetime(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(n)],
            "f0": rng.normal(size=n),
            "f1": rng.normal(size=n),
        }
    )


def _rff(df: pl.DataFrame) -> pl.DataFrame:
    mapped = map_data(
        df,
        "rff",
        num_features=8,
        kernel_params={"kernel": "rbf", "gamma": 0.5},
        random_state=0,
    )
    return mapped.df


def test_rff_gamma_passed_to_ruptures_matches_mapped_median(monkeypatch) -> None:
    """An explicit RBF cost uses the median heuristic of the mapped signal.

    The reduced frame's heuristic is different, so a γ taken from that frame
    cannot pass.
    """
    level = _level_frame()
    mapped = _rff(level)
    expected = utils._calculate_bandwidth(mapped, "median")
    reduced = utils._calculate_bandwidth(level, "median")
    assert expected != reduced

    seen: list[dict] = []

    def _spy(signal: np.ndarray, kernel_params: dict, **kwargs: object) -> list[int]:
        seen.append(dict(kernel_params))
        return []

    monkeypatch.setattr("gulfstream.detection.algorithm.candidate_breakpoints", _spy)
    case = {
        "test": {
            "choice": "hotelling_t2",
            "window": {"method": "user_specified", "window": 10},
            "significance_level": 0.05,
        },
        "algo": {
            "depth": 1,
            "search_method": "dynp",
            "feature_map_approx_method": "rff",
            "ruptures_kernel_params": {"kernel": "rbf", "gamma_method": "median"},
        },
    }
    find_and_test_bkpts(level, [mapped], case, [str(i) for i in range(level.height)])
    assert seen
    assert seen[0]["gamma"] == expected

    resolved = next(
        kernel_ruptures_generator(
            [mapped],
            {
                "algo": {
                    "ruptures_kernel_params": [case["algo"]["ruptures_kernel_params"]]
                }
            },
            feature_map_method="rff",
        )
    )[0]
    assert resolved["gamma"] == expected
    assert resolved["kernel"] == "rbf"


def test_omitted_kernel_on_rff_defaults_to_linear(monkeypatch) -> None:
    """No explicit cost spec and a non-raw map selects ℓ2 on φ."""
    level = _level_frame()
    mapped = _rff(level)
    seen: list[dict] = []

    def _spy(signal: np.ndarray, kernel_params: dict, **kwargs: object) -> list[int]:
        seen.append(dict(kernel_params))
        return []

    monkeypatch.setattr("gulfstream.detection.algorithm.candidate_breakpoints", _spy)
    find_and_test_bkpts(
        level,
        [mapped],
        {
            "test": {"choice": "hotelling_t2", "significance_level": 0.05},
            "algo": {"depth": 1, "feature_map_approx_method": "rff"},
        },
        [str(i) for i in range(level.height)],
    )
    assert seen[0]["kernel"] == "linear"
    assert "gamma" not in seen[0]

    yielded = next(
        kernel_ruptures_generator(
            [mapped],
            {"algo": {"feature_map_approx_method": ["rff"]}},
        )
    )[0]
    assert yielded == {"kernel": "linear"}


def test_explicit_rbf_is_kept_and_raw_omission_stays_rbf() -> None:
    level = _level_frame()
    explicit = next(
        kernel_ruptures_generator(
            [level],
            {
                "algo": {
                    "feature_map_approx_method": ["rff"],
                    "ruptures_kernel_params": [
                        {"kernel": "rbf", "gamma_method": "median"}
                    ],
                }
            },
            feature_map_method="rff",
        )
    )[0]
    assert explicit["kernel"] == "rbf"
    assert explicit["gamma"] == utils._calculate_bandwidth(level, "median")

    raw_default = next(
        kernel_ruptures_generator(
            [level],
            {"algo": {"feature_map_approx_method": ["raw"]}},
            feature_map_method="raw",
        )
    )[0]
    assert raw_default == {"kernel": "rbf"}
