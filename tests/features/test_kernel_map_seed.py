"""RFF and Nyström maps take their seed from algo.random_state."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from gulfstream.features.kernel_map import SEEDS, feature_map_generator, map_data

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


def _params(method: str, *, random_state: list[int] | None, num_mappings: int = 1) -> dict:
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
