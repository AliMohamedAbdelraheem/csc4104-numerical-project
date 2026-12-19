"""Role G tests: Euler, RK4, and the comparison with the exact solution."""

import math

import pytest

from smartmon.models import cooling_exact, cooling_rhs
from smartmon.role_g_ode import (estimate_cooling_k, path_error, solve_euler,
                                 solve_rk4)

DECAY = lambda t, y: -y          # y' = -y, exact y = e^{-t}


def test_valid_euler_on_y_prime_equals_minus_y():
    path = solve_euler(DECAY, 0.0, 1.0, 1.0, 0.1)
    assert path["n_steps"] == 10
    assert len(path["t"]) == 11
    assert path["final"] == pytest.approx(0.9 ** 10)      # exact Euler value
    assert path["order"] == "O(h)"


def test_valid_rk4_is_much_closer_to_the_exact_solution():
    exact = lambda t: math.exp(-t)
    euler = path_error(solve_euler(DECAY, 0.0, 1.0, 1.0, 0.1), exact)
    rk4 = path_error(solve_rk4(DECAY, 0.0, 1.0, 1.0, 0.1), exact)
    assert rk4["max_error"] < euler["max_error"] / 1000.0
    assert rk4["max_error"] < 1e-6


def test_valid_both_paths_return_every_step():
    path = solve_rk4(DECAY, 0.0, 1.0, 2.0, 0.5)
    assert path["n_steps"] == 4
    assert path["t"] == [0.0, 0.5, 1.0, 1.5, 2.0]
    assert len(path["T"]) == 5


def test_edge_one_single_step_over_the_whole_interval():
    path = solve_euler(DECAY, 0.0, 1.0, 1.0, 1.0)
    assert path["n_steps"] == 1
    assert path["final"] == pytest.approx(0.0)


@pytest.mark.parametrize("h", [0.0, -0.5, float("nan")])
def test_invalid_h_is_rejected(h):
    with pytest.raises(ValueError):
        solve_euler(DECAY, 0.0, 1.0, 1.0, h)
    with pytest.raises(ValueError):
        solve_rk4(DECAY, 0.0, 1.0, 1.0, h)


def test_invalid_interval_and_step_are_rejected():
    with pytest.raises(ValueError):
        solve_euler(DECAY, 1.0, 1.0, 1.0, 0.1)        # t_end == t0
    with pytest.raises(ValueError):
        solve_euler(DECAY, 0.0, 1.0, 1.0, 2.0)        # h larger than the interval
    with pytest.raises(ValueError):
        solve_euler(DECAY, 0.0, 1.0, 1.0, 0.3)        # 0.3 does not divide 1.0
    with pytest.raises(ValueError):
        solve_euler("not a function", 0.0, 1.0, 1.0, 0.1)


def test_hand_calculation_one_euler_and_one_rk4_step():
    # y' = y with h = 0.1 from y = 1
    assert solve_euler(lambda t, y: y, 0.0, 1.0, 0.1, 0.1)["final"] == pytest.approx(1.1)
    # RK4: 1 + 0.1 + 0.005 + 0.001/6 + 0.0001/24 = 1.105170833...
    rk = solve_rk4(lambda t, y: y, 0.0, 1.0, 0.1, 0.1)["final"]
    assert rk == pytest.approx(1.0 + 0.1 + 0.005 + 0.001 / 6 + 0.0001 / 24, abs=1e-15)


def test_hand_calculation_cooling_law_against_its_exact_solution():
    # dT/dt = -k(T - 20), T(0) = 80, k = 0.05 -> T(t) = 20 + 60 e^{-0.05 t}
    rhs = lambda t, T: cooling_rhs(t, T, 0.05, 20.0)
    exact = lambda t: cooling_exact(t, 0.0, 80.0, 0.05, 20.0)
    assert exact(10.0) == pytest.approx(20.0 + 60.0 * math.exp(-0.5))
    path = solve_rk4(rhs, 0.0, 80.0, 60.0, 0.5)
    assert path_error(path, exact)["max_error"] < 1e-6


def test_estimate_cooling_k_recovers_a_known_decay():
    k_true = 0.05
    ts = [float(i) for i in range(0, 60)]
    ys = [20.0 + 60.0 * math.exp(-k_true * t) for t in ts]
    est = estimate_cooling_k(ts, ys, t_env=20.0, margin=5.0)
    assert est["k"] == pytest.approx(k_true, rel=1e-6)
    assert est["r2"] == pytest.approx(1.0, abs=1e-9)


def test_estimate_cooling_k_needs_enough_points():
    with pytest.raises(ValueError):
        estimate_cooling_k([0.0, 1.0], [21.0, 21.5], t_env=20.0, margin=1.0)
