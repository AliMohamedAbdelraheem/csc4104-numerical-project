"""The five team test cases the brief requires (section 7).

These are the cases the whole team must show working, so they are written
against the real series in data/data.csv, not against toy numbers.
"""

import pathlib

import pytest

from smartmon import models as M
from smartmon.role_a_data import (clean_series, complete_series, error_report,
                                  load_series, validate_dataset)
from smartmon.role_b_interpolation import interpolate
from smartmon.role_d_roots import bisection, find_brackets, newton
from smartmon.role_f_integration import simpson
from smartmon.role_g_ode import path_error, solve_euler, solve_rk4

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def series():
    raw = load_series(ROOT / "data" / "raw_data.csv")
    cleaned = clean_series(raw)
    validate_dataset(cleaned)
    return cleaned


@pytest.fixture(scope="module")
def filled(series):
    t_valid = [t for t, v in zip(series["t"], series["y"]) if v is not None]
    y_valid = [v for v in series["y"] if v is not None]
    gap = series["missing_at"][0]
    est = interpolate(t_valid, y_valid, gap)["estimate"]
    t, y, _ = complete_series(series, {gap: est})
    return t, y


def test_case_1_four_percent_error_against_five_percent_tolerance(series):
    i = next(k for k, note in enumerate(series["notes"]) if "calibration fault" in note)
    measured, reference = series["y"][i], series["reference"][i]
    report = error_report(measured, reference, tolerance_percent=5.0)
    assert report["percent_error"] == pytest.approx(4.0, abs=0.05)
    assert report["accepted"] is True
    # the same reading against a tighter tolerance is refused: the verdict is not a rubber stamp
    assert error_report(measured, reference, tolerance_percent=3.0)["accepted"] is False


def test_case_2_inside_the_range_versus_outside_it(series):
    t_valid = [t for t, v in zip(series["t"], series["y"]) if v is not None]
    y_valid = [v for v in series["y"] if v is not None]
    gap = series["missing_at"][0]

    inside = interpolate(t_valid, y_valid, gap)
    outside = interpolate(t_valid, y_valid, 270.0)

    assert inside["mode"] == "interpolation"
    assert outside["mode"] == "extrapolation"
    # inside, the answer is bounded on both sides by real readings ...
    assert inside["bracket"][0] < gap < inside["bracket"][1]
    # ... outside, nothing bounds it and the error is far larger
    err_in = abs(inside["estimate"] - M.nominal_temperature(gap))
    err_out = abs(outside["estimate"] - M.nominal_temperature(270.0))
    assert err_in < 1.0
    assert err_out > 5.0 * err_in
    assert "no error bound" in outside["method_limit"].lower()


def test_case_3_invalid_bracket_rejected_and_valid_one_solved_two_ways(filled):
    t, y = filled
    sel = [(ti, yi) for ti, yi in zip(t, y) if 90.0 <= ti <= 150.0]
    ts = [ti for ti, _ in sel]
    ys = [yi for _, yi in sel]

    def f(ti):                      # a hand-written linear model, enough for the test
        return (ys[-1] - ys[0]) / (ts[-1] - ts[0]) * (ti - ts[0]) + ys[0] - M.THERMAL_LIMIT

    # invalid: this bracket never changes sign
    with pytest.raises(ValueError):
        bisection(f, ts[0], ts[0] + 10.0)

    # valid: the same root by both methods
    lo, hi = find_brackets(f, ts[0], ts[-1], n=200)[0]
    bis = bisection(f, lo, hi, tol=1e-8)
    new = newton(f, lambda ti: (ys[-1] - ys[0]) / (ts[-1] - ts[0]), 0.5 * (lo + hi), tol=1e-8)
    assert bis["converged"] and new["converged"]
    assert bis["root"] == pytest.approx(new["root"], abs=1e-5)
    assert new["iterations"] < bis["iterations"]


def test_case_4_simpson_refuses_an_odd_number_of_intervals():
    x = [0.0, 5.0, 10.0, 15.0]          # three intervals: odd
    y = [25.0, 30.0, 34.0, 37.0]
    with pytest.raises(ValueError):
        simpson(x, y)


def test_case_5_euler_and_rk4_at_two_steps(filled):
    t, y = filled
    t0 = M.PHASE2_END
    T0 = y[t.index(t0)]
    k = M.COOLING_K
    rhs = lambda ti, T: M.cooling_rhs(ti, T, k)
    exact = lambda ti: M.cooling_exact(ti, t0, T0, k)

    errors = {}
    for h in (0.5, 0.1):
        errors[h] = {
            "euler": path_error(solve_euler(rhs, t0, T0, t0 + 60.0, h), exact)["max_error"],
            "rk4": path_error(solve_rk4(rhs, t0, T0, t0 + 60.0, h), exact)["max_error"],
        }

    # RK4 beats Euler at both steps, by orders of magnitude
    for h in (0.5, 0.1):
        assert errors[h]["rk4"] < errors[h]["euler"] / 1e4

    # and both improve when the step shrinks
    assert errors[0.1]["euler"] < errors[0.5]["euler"]
    assert errors[0.1]["rk4"] < errors[0.5]["rk4"]

    # first order means the error falls about five times when h falls five times
    assert errors[0.5]["euler"] / errors[0.1]["euler"] == pytest.approx(5.0, rel=0.2)
