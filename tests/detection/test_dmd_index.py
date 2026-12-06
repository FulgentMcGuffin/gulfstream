"""DMD breakpoints are window indices until ``convert_results`` maps them."""

from gulfstream.common.results import AlgoResults, SegmentResults
from gulfstream.detection.time_index import convert_results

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
