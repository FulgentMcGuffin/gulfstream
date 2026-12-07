"""Distance and tree galleries are heuristics; classical runs add empirical counts."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from gulfstream.common.results import SegmentResults
from gulfstream.detection.postprocess import algo_results_to_segment
from gulfstream.detection.time_index import convert_results
from gulfstream.detectors import hmm as hmm_det
from gulfstream.metrics import transitions as transition_matrices

# Five A, four B, three A, four C. State ids 0, 1, 2.
_LABELS = [0] * 5 + [1] * 4 + [0] * 3 + [2] * 4


def _frame(n: int) -> pl.DataFrame:
    origin = date(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": [origin + timedelta(days=i) for i in range(n)],
            "f0": np.zeros(n),
        }
    )


def test_empirical_rows_sum_to_one_and_a_to_b_is_nonzero() -> None:
    """Consecutive A→B→A→C labels: rows sum to 1 and P(B | A) > 0."""
    mat = transition_matrices.empirical_transition_probabilities(_LABELS)
    arr = mat.to_numpy()
    assert mat.columns == ["0", "1", "2"]
    assert np.allclose(arr.sum(axis=1), 1.0)
    # A (0) → B (1) is the single leave from the first A stretch: 1 / 8.
    assert arr[0, 1] == 1.0 / 8.0
    assert arr[0, 0] == 6.0 / 8.0
    assert arr[0, 2] == 1.0 / 8.0
    assert arr[1, 0] == 0.25
    assert arr[2, 2] == 1.0


def test_terminal_state_with_no_successor_keeps_a_unit_self_transition() -> None:
    """A state that appears only on the last row still has a row that sums to 1."""
    mat = transition_matrices.empirical_transition_probabilities([0, 0, 1])
    arr = mat.to_numpy()
    assert np.allclose(arr.sum(axis=1), 1.0)
    assert arr[1, 1] == 1.0


def test_classical_case_stores_empirical_matrix_and_kernel_does_not(
    monkeypatch,
) -> None:
    """Gallery titles are the heuristic names; empirical is classical-only."""
    titles: list[tuple[str, str]] = []

    def _capture(mat, *, title, gallery_key, img_dir, mode) -> None:
        titles.append((title, gallery_key))

    monkeypatch.setattr(transition_matrices, "_draw_transition", _capture)
    df = _frame(len(_LABELS))
    res = SegmentResults(bkpts=[5, 9, 12], state_labels=list(_LABELS))
    kernel = {
        "metrics": {"mode": "off"},
        "algo": {"detection_backend": ["kernel_ruptures"]},
        "_insights": {"euclidean_dist": np.eye(2)},
    }
    transition_matrices.produce_transition_matrices(df, kernel, res)
    assert "empirical" not in kernel.get("_transitions", {})
    assert titles == [
        (
            transition_matrices.DISTANCE_SIMILARITY_TITLE,
            "transition_distance",
        )
    ]

    titles.clear()
    classical = {
        "metrics": {"mode": "off"},
        "algo": {},
        "_pipeline_params": {"algo": {"detection_backend": ["classical"]}},
    }
    transition_matrices.produce_transition_matrices(df, classical, res)
    stored = classical["_transitions"]["empirical"].to_numpy()
    assert np.allclose(stored.sum(axis=1), 1.0)
    assert stored[0, 1] > 0.0
    assert titles == [
        (
            transition_matrices.EMPIRICAL_TRANSITION_TITLE,
            "transition_empirical",
        )
    ]
    assert transition_matrices.DISTANCE_SIMILARITY_TITLE == "Distance-similarity matrix"
    assert transition_matrices.TREE_LEAF_MASS_TITLE == "Tree leaf-mass matrix"


def _figure_11_1_frame() -> pl.DataFrame:
    """A→B→A→C series from manual Figure 11.1.

    700 rows, ``default_rng(41)``, σ 0.8, true breaks at 200, 350 and 500.
    Means sit on an equilateral triangle of side 1.6.
    """
    rng = np.random.default_rng(41)
    side = 1.6
    means = np.array([[0.0, 0.0], [side, 0.0], [side / 2.0, side * np.sqrt(3) / 2.0]])
    segments = ((0, 200, 0), (200, 350, 1), (350, 500, 0), (500, 700, 2))
    values = np.zeros((700, 2))
    for start, end, state in segments:
        values[start:end] = rng.normal(0.0, 0.8, size=(end - start, 2)) + means[state]
    origin = date(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": [origin + timedelta(days=i) for i in range(700)],
            "f0": values[:, 0],
            "f1": values[:, 1],
        }
    )


@pytest.mark.slow
def test_figure_11_1_hmm_empirical_rows_sum_to_one_and_a_to_b_is_nonzero() -> None:
    """Figure 11.1 HMM state labels: each row sums to 1 and P(B | A) > 0.

    Five restarts, ``random_state`` 0, place the edges at 199, 349 and 499.
    A is the shared state on ``[0, 199)``; B is the state on ``[199, 349)``.
    """
    frame = _figure_11_1_frame()
    raw = hmm_det.gaussian_hmm_predict_regimes(
        frame, regimes=3, hmm_n_init=5, random_state=0
    )
    segment = algo_results_to_segment(convert_results(raw, frame.height))
    states = segment.state_labels
    assert states is not None
    assert raw.bkpts == [199, 349, 499]
    a_state = states[0]
    b_state = states[199]
    assert a_state != b_state
    assert set(states[0:199]) == {a_state}
    mat = transition_matrices.empirical_transition_probabilities(states)
    arr = mat.to_numpy()
    assert np.allclose(arr.sum(axis=1), 1.0)
    cols = [int(col) for col in mat.columns]
    assert arr[cols.index(a_state), cols.index(b_state)] > 0.0
