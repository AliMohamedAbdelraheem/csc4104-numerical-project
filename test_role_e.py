"""Role E tests: the finite differences and the h study."""

import math

import pytest

from smartmon.role_e_differences import (backward_diff, central_diff,
                                         central_difference_at, forward_diff,
                                         forward_difference_at, h_study,
                                         second_derivative, second_derivative_at)

X = [0.0, 1.0, 2.0, 3.0, 4.0]
Y = [0.0, 1.0, 4.0, 9.0, 16.0]        # y = x^2


def test_valid_the_three_first_differences_on_x_squared():
    assert forward_diff(X, Y)["values"] == [1.0, 3.0, 5.0, 7.0, None]
    assert backward_diff(X, Y)["values"] == [None, 1.0, 3.0, 5.0, 7.0]
    assert central_diff(X, Y)["values"] == [None, 2.0, 4.0, 6.0, None]


def test_valid_second_difference_of_x_squared_is_the_constant_two():
    values = second_derivative(X, Y)["values"]
    assert values[0] is None and values[-1] is None
    assert values[1:4] == pytest.approx([2.0, 2.0, 2.0])


def test_valid_the_stencils_report_their_order():
    assert forward_diff(X, Y)["order"] == "O(h)"
    assert central_diff(X, Y)["order"] == "O(h^2)"
    assert second_derivative(X, Y)["order"] == "O(h^2)"


def test_edge_two_points_allow_a_forward_difference_but_not_a_central_one():
    r = forward_diff([0.0, 2.0], [0.0, 8.0])
    assert r["values"] == [4.0, None]
    with pytest.raises(ValueError):
        central_diff([0.0, 2.0], [0.0, 8.0])


def test_edge_end_points_have_no_value_and_are_not_faked():
    values = central_diff(X, Y)["values"]
    assert values[0] is None and values[-1] is None


@pytest.mark.parametrize("x,y", [
    ([0.0, 0.0, 5.0], [0.0, 1.0, 2.0]),          # h = 0 (duplicate x)
    ([5.0, 0.0, -5.0], [0.0, 1.0, 2.0]),         # h < 0 (decreasing)
    ([0.0, 5.0, 12.0], [0.0, 1.0, 2.0]),         # non-uniform spacing
    ([0.0, 5.0, 10.0], [0.0, 1.0]),              # lengths differ
    ([0.0, 5.0], [0.0, float("nan")]),           # non-finite value
])
def test_invalid_series_are_rejected(x, y):
    with pytest.raises(ValueError):
        forward_diff(x, y)


@pytest.mark.parametrize("h", [0.0, -0.5, float("nan"), float("inf")])
def test_invalid_h_is_rejected(h):
    with pytest.raises(ValueError):
        forward_difference_at(math.exp, 1.0, h)
    with pytest.raises(ValueError):
        central_difference_at(math.exp, 1.0, h)
    with pytest.raises(ValueError):
        second_derivative_at(math.exp, 1.0, h)


def test_hand_calculation_forward_versus_central_at_a_turning_point():
    # y = x^2 at x = 0, h = 1: the forward difference says 1, the central one says 0,
    # and the exact derivative is 0. The central stencil wins.
    assert forward_difference_at(lambda t: t * t, 0.0, 1.0) == pytest.approx(1.0)
    assert central_difference_at(lambda t: t * t, 0.0, 1.0) == pytest.approx(0.0)


def test_hand_calculation_second_derivative_of_a_cubic_is_six_x():
    f = lambda t: t ** 3
    assert second_derivative_at(f, 2.0, 1e-4) == pytest.approx(12.0, rel=1e-6)


def test_h_study_shows_truncation_then_rounding():
    rows = h_study(math.exp, math.exp, 1.0, [0.1, 1e-4, 1e-8])
    assert len(rows) == 3
    # truncation falls with h ...
    assert rows[1]["err_central"] < rows[0]["err_central"]
    # ... until rounding takes over
    assert rows[2]["err_central"] > rows[1]["err_central"]
    assert rows[2]["regime"] == "rounding now dominates"
    assert rows[0]["exact"] == pytest.approx(math.e)
    # the central stencil beats the forward one at the coarse step
    assert rows[0]["err_central"] < rows[0]["err_forward"]
