"""Role D tests: bisection and Newton, four case types, and the comparison."""

import math

import pytest

from smartmon.role_d_roots import bisection, find_brackets, newton


# --- valid cases -----------------------------------------------------------

def test_valid_both_methods_find_the_square_root_of_two():
    f = lambda t: t * t - 2.0
    df = lambda t: 2.0 * t
    bis = bisection(f, 0.0, 2.0, tol=1e-10)
    new = newton(f, df, 1.0, tol=1e-10)
    assert bis["converged"] and new["converged"]
    assert bis["root"] == pytest.approx(math.sqrt(2), abs=1e-9)
    assert new["root"] == pytest.approx(math.sqrt(2), abs=1e-9)
    assert bis["residual"] < 1e-6


def test_valid_newton_needs_fewer_iterations_than_bisection():
    # the comparison the brief asks for
    f = lambda t: t * t - 2.0
    df = lambda t: 2.0 * t
    bis = bisection(f, 0.0, 2.0, tol=1e-8)
    new = newton(f, df, 1.0, tol=1e-8)
    assert new["iterations"] < bis["iterations"]
    assert new["iterations"] <= 8


# --- edge cases ------------------------------------------------------------

def test_edge_root_sits_exactly_on_the_left_end():
    r = bisection(lambda t: t - 3.0, 3.0, 5.0)
    assert r["root"] == 3.0
    assert r["iterations"] == 0
    assert r["converged"] is True


def test_edge_root_sits_exactly_on_the_right_end():
    r = bisection(lambda t: t - 5.0, 3.0, 5.0)
    assert r["root"] == 5.0
    assert r["iterations"] == 0


def test_edge_a_loose_tolerance_stops_early():
    # the root at t = 2 is not the midpoint of [0, 6], so halving has to work
    tight = bisection(lambda t: t - 2.0, 0.0, 6.0, tol=1e-10)
    loose = bisection(lambda t: t - 2.0, 0.0, 6.0, tol=1e-2)
    assert loose["iterations"] < tight["iterations"]
    assert loose["root"] == pytest.approx(2.0, abs=1e-2)


def test_edge_iteration_limit_is_reported_not_hidden():
    r = bisection(lambda t: t - 2.0, 0.0, 6.0, tol=1e-15, max_iter=3)
    assert r["converged"] is False
    assert "limit" in r["note"]


# --- rejected invalid inputs ----------------------------------------------

def test_invalid_bracket_without_a_sign_change_is_rejected():
    with pytest.raises(ValueError) as err:
        bisection(lambda t: t * t + 1.0, -1.0, 1.0)
    assert "sign change" in str(err.value)


def test_invalid_reversed_or_empty_interval_is_rejected():
    with pytest.raises(ValueError):
        bisection(lambda t: t - 1.0, 2.0, 1.0)
    with pytest.raises(ValueError):
        bisection(lambda t: t - 1.0, 1.0, 1.0)


def test_invalid_newton_start_with_a_zero_derivative_is_rejected():
    with pytest.raises(ValueError) as err:
        newton(lambda t: t * t, lambda t: 2.0 * t, 0.0)
    assert "derivative" in str(err.value)


@pytest.mark.parametrize("tol,max_iter", [(0.0, 100), (-1e-6, 100), (1e-6, 0), (1e-6, -5)])
def test_invalid_tolerance_or_iteration_cap_is_rejected(tol, max_iter):
    with pytest.raises(ValueError):
        bisection(lambda t: t - 1.0, 0.0, 2.0, tol=tol, max_iter=max_iter)


def test_invalid_non_callable_is_rejected():
    with pytest.raises(ValueError):
        bisection(3.0, 0.0, 2.0)


# --- comparison with a hand calculation -----------------------------------

def test_hand_calculation_linear_root_and_its_iteration_count():
    # f(t) = 2t - 4 has its root at t = 2 exactly.
    # On [0, 6] with tol = 1e-6 bisection needs about log2(6 / 1e-6) = 22.5 -> 23 halvings.
    bis = bisection(lambda t: 2.0 * t - 4.0, 0.0, 6.0, tol=1e-6)
    assert bis["root"] == pytest.approx(2.0, abs=1e-6)
    assert 20 <= bis["iterations"] <= 25
    new = newton(lambda t: 2.0 * t - 4.0, lambda t: 2.0, 0.0, tol=1e-6)
    assert new["root"] == pytest.approx(2.0, abs=1e-12)
    # a straight line: one Newton step lands on the root, the next pass confirms it
    assert new["iterations"] <= 2


def test_hand_calculation_bisection_bracket_halves():
    r = bisection(lambda t: t - 2.0, 0.0, 6.0, tol=1e-3, max_iter=1)
    assert r["iterations"] == 1
    assert r["bracket_width"] == pytest.approx(3.0)   # 6 -> 3 after one halving


# --- the scan helper ------------------------------------------------------

def test_find_brackets_returns_both_roots_of_a_parabola():
    brackets = find_brackets(lambda t: (t - 1.0) * (t - 3.0), 0.0, 4.0, n=201)
    assert len(brackets) == 2
    assert brackets[0][0] < 1.0 < brackets[0][1]
    assert brackets[1][0] < 3.0 < brackets[1][1]
