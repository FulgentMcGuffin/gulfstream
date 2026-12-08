"""RFF and Nyström maps take their seed from algo.random_state."""

from datetime import datetime, timedelta
from unittest.mock import patch

import numpy as np
import polars as pl

from gulfstream.features.kernel_map import SEEDS, feature_map_generator, map_data
from gulfstream.pipelines.single_pass import run_single_segmentation

_KERNEL = {"kernel": "rbf", "gamma": 0.5}


def _frame(n: int = 30) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    start = datetime(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": [start + timedelta(days=i) for i in range(n)],
            "f0": rng.normal(size=n),
            "f1": rng.normal(size=n),
        }
    )


def _params(
    method: str, *, random_state: list[int] | None, num_mappings: int = 1
) -> dict:
    algo = {
        "feature_map_approx_method": [method],
        "feature_map_kernel_params": [dict(_KERNEL)],
        "num_features": [6],
        "num_mappings": [num_mappings],
    }
    if random_state is not None:
        algo["random_state"] = random_state
    return {"algo": algo}


def test_seeded_maps_ignore_the_global_rng() -> None:
    frame = _frame()
    params = _params("rff", random_state=[7])
    np.random.seed(1)
    first = next(feature_map_generator(frame, params)).dfs[0]
    np.random.seed(99)
    second = next(feature_map_generator(frame, params)).dfs[0]
    assert first.equals(second)
    direct = map_data(
        frame, "rff", num_features=6, kernel_params=_KERNEL, random_state=7
    ).df
    assert first.equals(direct)


def test_nystroem_uses_the_same_base_seed() -> None:
    frame = _frame()
    params = _params("nystroem", random_state=[3])
    np.random.seed(4)
    mapped = next(feature_map_generator(frame, params)).dfs[0]
    np.random.seed(8)
    direct = map_data(
        frame, "nystroem", num_features=6, kernel_params=_KERNEL, random_state=3
    ).df
    assert mapped.equals(direct)


def test_later_mappings_add_the_seeds_list() -> None:
    frame = _frame()
    params = _params("rff", random_state=[7], num_mappings=3)
    mapped = next(feature_map_generator(frame, params)).dfs
    expected = [
        map_data(
            frame,
            "rff",
            num_features=6,
            kernel_params=_KERNEL,
            random_state=7 if i == 0 else SEEDS[i % len(SEEDS)] + 7,
        ).df
        for i in range(3)
    ]
    assert [frame.equals(other) for frame, other in zip(mapped, expected)] == [
        True,
        True,
        True,
    ]


def _segmentation_params() -> dict:
    return {
        "algo": {
            "dimred": ["raw"],
            "depth": [1],
            "search_method": ["dynp"],
            "detection_backend": ["kernel_ruptures"],
            "feature_map_approx_method": ["rff"],
            "feature_map_kernel_params": [dict(_KERNEL)],
            "num_features": [4],
            "num_mappings": [1],
            "random_state": [11],
            "ruptures_kernel_params": [{"kernel": "linear"}],
            "post_processing_method": ["nopost_processing"],
            "min_regime_length": [10],
        },
        "test": {
            "choice": ["hotelling_t2"],
            "window": [{"method": "user_specified", "window": 10}],
            "significance_level": [0.05],
        },
        "metrics": {"mode": "off", "plot": False},
    }


def _segment_and_maps(
    frame: pl.DataFrame, params: dict
) -> tuple[list[int], list[pl.DataFrame]]:
    """Run one pass and keep the mapped frames the segmentation actually used."""
    mapped: list[pl.DataFrame] = []

    def _record(df: pl.DataFrame, run_params: dict):
        for res in feature_map_generator(df, run_params):
            mapped.extend(res.dfs)
            yield res

    with patch(
        "gulfstream.pipelines.hamilton.segmentation.kernel_feature_mapping.feature_map_generator",
        _record,
    ):
        result = run_single_segmentation(frame, params)
    return list(result.bkpts), mapped


def test_run_single_segmentation_ignores_global_rng_reseed() -> None:
    """Two passes on one fixed frame match after the global RNG is reseeded.

    The frame is built here, not drawn by the synthetic source. ``algo.random_state``
    is 11, so the RFF map and the breakpoints must not follow ``np.random.seed``.
    """
    frame = _frame(n=40)
    params = _segmentation_params()
    np.random.seed(1)
    first_bkpts, first_maps = _segment_and_maps(frame, params)
    np.random.seed(99)
    second_bkpts, second_maps = _segment_and_maps(frame, params)
    assert first_maps and second_maps
    assert first_maps[0].width == 5
    assert first_bkpts == second_bkpts
    assert all(left.equals(right) for left, right in zip(first_maps, second_maps))


def test_omitted_random_state_stays_unseeded() -> None:
    frame = _frame()
    params = _params("rff", random_state=None)
    np.random.seed(0)
    via_generator = next(feature_map_generator(frame, params)).dfs[0]
    np.random.seed(0)
    direct = map_data(
        frame, "rff", num_features=6, kernel_params=_KERNEL, random_state=None
    ).df
    assert via_generator.equals(direct)
