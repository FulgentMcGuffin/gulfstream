"""Hard-label detectors keep recurring state ids beside run-id labels."""

import polars as pl

from gulfstream.common.results import AlgoResults, SegmentResults
from gulfstream.detection.postprocess import (
    algo_results_to_segment,
    classical_post_process,
)
from gulfstream.detection.time_index import convert_results


def test_convert_results_keeps_recurring_states_and_run_ids() -> None:
    raw = AlgoResults(bkpts=[2, 4], labels=[0, 0, 1, 1, 0, 0])
    converted = convert_results(raw, 6)
    assert isinstance(converted, AlgoResults)
    assert converted.labels == [0, 0, 1, 1, 2, 2]
    assert converted.state_labels == [0, 0, 1, 1, 0, 0]

    again = convert_results(converted, 6)
    assert isinstance(again, AlgoResults)
    assert again.labels == [0, 0, 1, 1, 2, 2]
    assert again.state_labels == [0, 0, 1, 1, 0, 0]

    segment = algo_results_to_segment(again)
    assert segment.labels == [0, 0, 1, 1, 2, 2]
    assert segment.state_labels == [0, 0, 1, 1, 0, 0]


def test_kernel_segment_leaves_state_labels_unset() -> None:
    raw = SegmentResults(bkpts=[2], labels=[0, 0, 1, 1], hierarchy={2: 1})
    converted = convert_results(raw, 4)
    assert isinstance(converted, SegmentResults)
    assert converted.labels == [0, 0, 1, 1]
    assert converted.state_labels is None


def test_mismatched_label_length_is_not_attached() -> None:
    raw = AlgoResults(bkpts=[1], labels=[0, 1, 0])
    converted = convert_results(raw, 6)
    assert isinstance(converted, AlgoResults)
    assert converted.labels == [0, 1, 1, 1, 1, 1]
    assert converted.state_labels is None


def test_classical_post_process_keeps_recurring_states() -> None:
    raw = AlgoResults(bkpts=[2, 5], labels=[0, 0, 1, 1, 1, 0, 0, 0])
    df = pl.DataFrame({"f0": [0.0] * 8})
    out = classical_post_process(
        res=raw,
        processing_params={
            "post_processing_method": "majority_voting",
            "min_regime_length": 3,
            "include_last_regime": True,
        },
        params={},
        length=8,
        df_dimred=df,
    )
    assert out.labels == [0, 0, 0, 0, 0, 1, 1, 1]
    assert out.state_labels == [0, 0, 1, 1, 1, 0, 0, 0]
    assert out.bkpts == [5]
