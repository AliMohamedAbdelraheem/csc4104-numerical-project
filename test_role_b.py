"""Role B tests: interpolation, extrapolation, and the four case types."""

import pytest

from smartmon.role_b_interpolation import interpolate


def test_valid_interpolation_on_a_straight_line():
    x = [0.0, 5.0, 10.0, 15.0]
    y = [1.0, 3.0, 5.0, 7.0]
    r = interpolate(x, y, 7.5)
    assert r["mode"] == "interpolation"
    assert r["estimate"] == pytest.approx(4.0)
    assert r["bracket"] == (5.0, 10.0)
    assert r["slope"] == pytest.approx(0.4)


def test_edge_query_lands_exactly_on_a_node():
    x = [0.0, 5.0, 10.0]
    y = [2.0, 4.0, 9.0]
    r = interpolate(x, y, 5.0)
    assert r["estimate"] == pytest.approx(4.0)
    assert r["mode"] == "interpolation"
    assert r["distance_to_nearest_node"] == 0.0


def test_edge_queries_at_both_ends_are_still_interpolation():
    x = [0.0, 5.0, 10.0]
    y = [2.0, 4.0, 9.0]
    assert interpolate(x, y, 0.0)["mode"] == "interpolation"
    assert interpolate(x, y, 10.0)["mode"] == "interpolation"


def test_edge_just_outside_the_range_is_extrapolation():
    x = [0.0, 5.0, 10.0]
    y = [2.0, 4.0, 9.0]
    r = interpolate(x, y, 10.5)
    assert r["mode"] == "extrapolation"
    assert r["estimate"] == pytest.approx(9.5)       # slope 1.0 per unit, half a step past 10


@pytest.mark.parametrize("x,y,xq", [
    ([0.0, 5.0, 5.0, 10.0], [1.0, 2.0, 3.0, 4.0], 7.0),   # duplicate x
    ([0.0, 10.0, 5.0], [1.0, 2.0, 3.0], 7.0),             # not increasing
    ([0.0, 5.0], [1.0], 2.0),                             # lengths differ
    ([0.0], [1.0], 0.5),                                  # one node only
    ([0.0, float("nan")], [1.0, 2.0], 0.5),               # non-finite node
    ([0.0, 5.0], [1.0, 2.0], [1.0, 2.0]),                 # xq is a list
    ([0.0, 5.0], [1.0, 2.0], float("nan")),               # xq not finite
    ("0,5", "1,2", 1.0),                                  # strings
])
def test_invalid_inputs_are_rejected(x, y, xq):
    with pytest.raises(ValueError):
        interpolate(x, y, xq)


def test_hand_calculation_midpoint_of_two_nodes():
    # (0, 0) and (10, 10): at 2 the straight line gives 2
    r = interpolate([0.0, 10.0], [0.0, 10.0], 2.0)
    assert r["estimate"] == pytest.approx(2.0)
    assert r["slope"] == pytest.approx(1.0)
    # (2, 5) and (6, 13): slope 2, at 4 -> 9
    r2 = interpolate([2.0, 6.0], [5.0, 13.0], 4.0)
    assert r2["estimate"] == pytest.approx(9.0)
