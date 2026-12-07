"""Graph 2 seed tables keep a Graph 1 statistic and p-value."""

from datetime import date, timedelta
from pathlib import Path

import pytest
import polars as pl

from gulfstream.api import refine_regimes
from gulfstream.common.options import StatTest
from gulfstream.common.results import SegmentResults
from gulfstream.detection.stat_tests import DEFAULT_STATS
from gulfstream.pipelines.graph2.seeding import (
    regimes_df_to_bkpts,
    seed_regimes_from_results,
)


def _frame(n: int = 8) -> pl.DataFrame:
    start = date(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": pl.date_range(start, start + timedelta(days=n - 1), eager=True),
            "f0": [0.0] * n,
        }
    )


def test_seed_table_carries_stat_and_p_value() -> None:
    df = _frame()
    res = SegmentResults(
        bkpts=[3, 6],
        stats={3: (1.25, 0.0196)},
        hierarchy={3: 1, 6: 2},
    )
    table = seed_regimes_from_results(df, res)
    assert table.columns == [
        "Start",
        "End",
        "Regime",
        "Hierarchy Level of End",
        "Stat",
        "P Value",
    ]
    assert table["Stat"].to_list() == [1.25, None, None]
    assert table["P Value"].to_list() == [0.0196, None, None]
    assert table["Hierarchy Level of End"].to_list() == [1, 2, 0]

    bkpts, hierarchy, stats = regimes_df_to_bkpts(df, table)
    assert bkpts == [3, 6]
    assert hierarchy == {3: 1, 6: 2}
    assert stats == {3: (1.25, 0.0196)}

    default = DEFAULT_STATS[StatTest.MMD_NO_TS]
    assert default == (0.0, 1.0)
    filled_bkpts, _, filled = regimes_df_to_bkpts(df, table, default_stat=default)
    assert filled_bkpts == [3, 6]
    assert filled[3] == (1.25, 0.0196)
    assert filled[6] == (0.0, 1.0)


def test_absent_stat_columns_fall_back_only_when_a_default_is_given() -> None:
    df = _frame()
    table = seed_regimes_from_results(
        df, SegmentResults(bkpts=[3], hierarchy={3: 1})
    )
    assert "Stat" not in table.columns
    assert "P Value" not in table.columns

    bkpts, hierarchy, stats = regimes_df_to_bkpts(df, table)
    assert (bkpts, hierarchy, stats) == ([3], {3: 1}, {})

    _, _, filled = regimes_df_to_bkpts(df, table, default_stat=(0.0, 1.0))
    assert filled == {3: (0.0, 1.0)}


def test_empty_regimes_df_has_no_stats() -> None:
    df = _frame()
    assert regimes_df_to_bkpts(df, None, default_stat=(0.0, 1.0)) == ([], {}, {})


def test_refine_regimes_returns_the_seed_break_with_its_graph1_p_value(
    tmp_path: Path,
) -> None:
    """Manual §12.2: a Graph 1 break at 400 with p = 0.0196 survives Graph 2."""
    n = 600
    df = _frame(n)
    graph1_result = SegmentResults(
        bkpts=[400],
        stats={400: (1.25, 0.0196)},
        hierarchy={400: 1},
    )
    cfg = {
        "metrics": {
            "mode": "off",
            "plot": False,
            "dir": str(tmp_path / "metrics"),
        },
        "log": {"dir": str(tmp_path / "logs"), "level": "WARNING"},
        "retrain": {
            "interactive": False,
            "features": ["__auto__"],
            "max_iter": 0,
        },
    }
    result = refine_regimes(df, cfg, seed=graph1_result)
    assert result is not None
    assert result.bkpts == [400]
    assert result.stats[400] == (1.25, 0.0196)


def test_non_numeric_stat_raises() -> None:
    df = _frame()
    dates = df["date"].to_list()
    table = pl.DataFrame(
        {
            "Start": [dates[0], dates[3]],
            "End": [dates[3], dates[-1]],
            "Regime": [0, 1],
            "Hierarchy Level of End": [1, 0],
            "Stat": ["nope", None],
            "P Value": ["0.5", None],
        }
    )
    with pytest.raises(ValueError, match="not numeric"):
        regimes_df_to_bkpts(df, table)
