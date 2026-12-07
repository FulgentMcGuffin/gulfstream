"""Distance and tree galleries are heuristics; classical runs add empirical counts."""

from datetime import date, timedelta

import numpy as np
import polars as pl

from gulfstream.common.results import SegmentResults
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
