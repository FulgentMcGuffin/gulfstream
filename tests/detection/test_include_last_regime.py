"""``include_last_regime: false`` drops a short final regime."""

import polars as pl

from gulfstream.common.results import AlgoResults, SegmentResults
from gulfstream.detection.postprocess import classical_post_process, post_process


def _frame(n: int = 100) -> pl.DataFrame:
    return pl.DataFrame({"f0": [0.0] * n})


def _kernel_segment() -> SegmentResults:
    """Breaks at 40 and 90 on 100 rows: the final regime is 10 rows."""
    return SegmentResults(
        bkpts=[40, 90],
        invalid_bkpts=[15],
        stats={40: (3.0, 0.01), 90: (2.0, 0.02)},
        hierarchy={40: 1, 90: 2},
        labels=[0] * 40 + [1] * 50 + [2] * 10,
    )


def _vote(res: SegmentResults, *, include_last: bool, min_length: int = 20) -> SegmentResults:
    return post_process(
        res=res,
        processing_params={
            "post_processing_method": "majority_voting",
            "min_regime_length": min_length,
            "include_last_regime": include_last,
        },
        params={},
        length=100,
        df_dimred=_frame(),
    )


def test_false_drops_a_ten_row_final_regime() -> None:
    out = _vote(_kernel_segment(), include_last=False)
    assert out.bkpts == [40]
    assert out.labels == [0] * 40 + [1] * 60
    assert out.hierarchy == {40: 1}
    assert out.stats == {40: (3.0, 0.01)}
    assert out.invalid_bkpts == [15]


def test_true_keeps_the_short_final_regime() -> None:
    out = _vote(_kernel_segment(), include_last=True)
    assert out.bkpts == [40, 90]
    assert out.labels == [0] * 40 + [1] * 50 + [2] * 10
    assert out.hierarchy == {40: 1, 90: 2}
    assert out.stats == {40: (3.0, 0.01), 90: (2.0, 0.02)}


def test_false_keeps_a_final_regime_that_meets_the_minimum() -> None:
    res = SegmentResults(
        bkpts=[40, 80],
        hierarchy={40: 1, 80: 1},
        labels=[0] * 40 + [1] * 40 + [2] * 20,
    )
    out = _vote(res, include_last=False)
    assert out.bkpts == [40, 80]


def test_interior_short_regime_is_still_dropped() -> None:
    res = SegmentResults(
        bkpts=[10, 50],
        hierarchy={10: 1, 50: 1},
        labels=[0] * 10 + [1] * 40 + [2] * 50,
    )
    out = _vote(res, include_last=True)
    assert out.bkpts == [50]
    assert out.labels == [0] * 50 + [1] * 50


def test_classical_false_drops_the_short_tail_and_keeps_state_labels() -> None:
    raw = AlgoResults(bkpts=[40, 90], labels=[0] * 40 + [1] * 50 + [0] * 10)
    out = classical_post_process(
        res=raw,
        processing_params={
            "post_processing_method": "majority_voting",
            "min_regime_length": 20,
            "include_last_regime": False,
        },
        params={},
        length=100,
        df_dimred=_frame(),
    )
    assert out.bkpts == [40]
    assert out.labels == [0] * 40 + [1] * 60
    assert out.state_labels == [0] * 40 + [1] * 50 + [0] * 10
