"""Slice breaks are stored one level under the deeper bounding break."""

from gulfstream.detection.trees import attach_retrain_tree


def test_deeper_bound_is_added_to_each_local_level() -> None:
    tree = {100: 1, 300: 2}
    out = attach_retrain_tree(tree, {50: 1, 80: 2}, start=100, end=300)
    assert out[150] == 3
    assert out[180] == 4
    assert out[100] == 1
    assert out[300] == 2


def test_series_ends_count_as_level_zero() -> None:
    tree = {400: 1}
    after = attach_retrain_tree(tree, {50: 1}, start=400, end=600)
    before = attach_retrain_tree(tree, {200: 1, 50: 2}, start=0, end=400)
    assert after[450] == 2
    assert before[200] == 2
    assert before[50] == 3


def test_unbounded_slice_keeps_the_local_level() -> None:
    out = attach_retrain_tree({}, {40: 1, 10: 2}, start=0, end=80)
    assert out == {40: 1, 10: 2}


def test_keys_outside_the_open_slice_are_left_out() -> None:
    out = attach_retrain_tree({400: 1}, {0: 1, 200: 1}, start=400, end=600)
    assert out == {400: 1}
