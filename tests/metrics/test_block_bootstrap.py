"""Block bootstrap schemes for uncertainty bands."""

from datetime import date

import numpy as np
import polars as pl
import pytest

from gulfstream.common.config import UncertaintyConfig
from gulfstream.common.options import BootstrapScheme
from gulfstream.metrics.uncertainty import (
    _block_bootstrap,
    _bootstrap_row_indices,
    _bootstrap_scheme,
)

_CIRCULAR_SEED_0 = [
    25, 26, 27, 28, 29, 0, 1,
    19, 20, 21, 22, 23, 24, 25,
    15, 16, 17, 18, 19, 20, 21,
    8, 9, 10, 11, 12, 13, 14,
    9, 10,
]


def _dated_ids(n: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "date": pl.date_range(
                date(2020, 1, 1),
                date(2020, 1, n),
                eager=True,
            ),
            "row_id": [float(i) for i in range(n)],
        }
    )


def test_default_scheme_is_within_regime() -> None:
    assert UncertaintyConfig().bootstrap_scheme is BootstrapScheme.WITHIN_REGIME
    assert _bootstrap_scheme(None) is BootstrapScheme.WITHIN_REGIME
    assert _bootstrap_scheme("") is BootstrapScheme.WITHIN_REGIME


def test_unknown_scheme_is_rejected() -> None:
    with pytest.raises(ValueError, match="bootstrap_scheme"):
        _bootstrap_scheme("iid")
    with pytest.raises(ValueError):
        UncertaintyConfig(bootstrap_scheme="iid")


def test_circular_indices_match_the_historical_wrap() -> None:
    idx = _bootstrap_row_indices(
        30,
        7,
        np.random.default_rng(0),
        scheme="circular",
        bkpts=[10, 22],
    )
    assert idx == _CIRCULAR_SEED_0


def test_within_regime_keeps_each_baseline_regime_in_place() -> None:
    n = 30
    bounds = [(0, 10), (10, 22), (22, n)]
    idx = _bootstrap_row_indices(
        n,
        6,
        np.random.default_rng(0),
        scheme="within_regime",
        bkpts=[22, 10, 10],
    )
    assert len(idx) == n
    for start, end in bounds:
        assert all(start <= i < end for i in idx[start:end])


def test_within_regime_frame_keeps_source_rows_and_dates() -> None:
    n = 12
    df = _dated_ids(n)
    boot = _block_bootstrap(
        df,
        20,
        np.random.default_rng(1),
        bkpts=[3],
    )
    ids = boot["c0"].to_list()
    assert boot.height == n
    assert boot["date"].to_list() == df["date"].to_list()
    assert all(i < 3 for i in ids[:3])
    assert all(i >= 3 for i in ids[3:])


def test_one_regime_matches_circular() -> None:
    kwargs = {"scheme": "within_regime", "bkpts": []}
    within = _bootstrap_row_indices(30, 7, np.random.default_rng(0), **kwargs)
    circular = _bootstrap_row_indices(
        30,
        7,
        np.random.default_rng(0),
        scheme="circular",
    )
    assert within == circular == _CIRCULAR_SEED_0
