"""``include_last_regime: false`` drops a short final regime."""

from pathlib import Path

import polars as pl

from gulfstream.common.config import coerce_params, load_config
from gulfstream.common.results import AlgoResults, SegmentResults
from gulfstream.detection.postprocess import (
    classical_post_process,
    post_process,
    post_processing_params_generator,
)

_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CORE = _ROOT / "config" / "graph1" / "default_core.yaml"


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


def _vote(
    res: SegmentResults, *, include_last: bool, min_length: int = 20
) -> SegmentResults:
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


def _vote_resolved(params: dict, *, n: int = 300) -> SegmentResults:
    """Apply the first post-processing combo ``params`` resolves to."""
    processing = next(post_processing_params_generator("mmd_no_ts", params))
    res = SegmentResults(
        bkpts=[100, 285],
        labels=[0] * 100 + [1] * 185 + [2] * 15,
    )
    return post_process(
        res=res,
        processing_params=processing,
        params=params,
        length=n,
        df_dimred=pl.DataFrame({"f0": [0.0] * n}),
    )


def test_default_core_drops_a_fifteen_row_final_regime() -> None:
    """``default_core.yaml`` holds a 15-row tail to ``min_regime_length`` 20.

    Breaks ``[100, 285]`` on ``n = 300`` become ``[100]``. Turning
    ``include_last_regime`` on keeps both. A config that omits the key
    resolves the same way as ``false``.
    """
    loaded = load_config(_DEFAULT_CORE, img_dir="img", log_dir="log").to_params()
    assert loaded["algo"]["post_processing_method"] == ["majority_voting"]
    assert loaded["algo"]["min_regime_length"] == [20]
    assert loaded["algo"]["include_last_regime"] == [False]
    assert _vote_resolved(loaded).bkpts == [100]

    kept = {**loaded, "algo": {**loaded["algo"], "include_last_regime": [True]}}
    assert _vote_resolved(kept).bkpts == [100, 285]

    omitted = {**loaded, "algo": dict(loaded["algo"])}
    del omitted["algo"]["include_last_regime"]
    coerced = coerce_params(omitted)
    assert coerced["algo"]["include_last_regime"] == [False]
    assert _vote_resolved(coerced).bkpts == [100]
