"""Covering is Jaccard overlap; containment keeps the old ratio."""

from gulfstream.metrics.evaluation import containment_metric, covering_metric

_TRUE = [100, 200]
_N = 300
_EMPTY_COVERING = 0.33333333333333326


def test_empty_prediction_covering_is_below_one_and_truth_scores_one() -> None:
    """True [100, 200] vs no breaks used to score 1.0 under containment."""
    empty = covering_metric(_TRUE, [], _N)
    assert empty < 1.0
    assert empty == _EMPTY_COVERING
    assert covering_metric(_TRUE, _TRUE, _N) == 1.0
    assert containment_metric(_TRUE, [], _N) == 1.0
    assert containment_metric(_TRUE, _TRUE, _N) == 1.0
