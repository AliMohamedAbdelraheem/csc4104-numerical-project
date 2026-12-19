"""Role F tests: trapezoid and Simpson, four case types."""

import pytest

from smartmon.role_f_integration import simpson, to_degree_hours, trapz


def test_valid_both_rules_integrate_x_squared():
    x = [i / 10 for i in range(11)]           # 0 .. 1, ten intervals
    y = [v * v for v in x]
    assert trapz(x, y)["value"] == pytest.approx(0.335)
    assert simpson(x, y)["value"] == pytest.approx(1.0 / 3.0, abs=1e-12)


def test_valid_the_rules_report_units_and_order():
    x = [0.0, 1.0, 2.0]
    y = [1.0, 2.0, 3.0]
    assert trapz(x, y)["unit"] == "degC*min"
    assert trapz(x, y)["order"] == "O(h^2)"
    assert simpson(x, y)["order"] == "O(h^4)"


def test_edge_two_points_for_trapz_and_three_for_simpson():
    assert trapz([0.0, 4.0], [5.0, 5.0])["value"] == pytest.approx(20.0)
    assert simpson([0.0, 0.5, 1.0], [0.0, 0.25, 1.0])["value"] == pytest.approx(1.0 / 3.0)
    with pytest.raises(ValueError):
        simpson([0.0, 1.0], [1.0, 2.0])


def test_edge_trapz_accepts_unequal_spacing():
    r = trapz([0.0, 1.0, 5.0], [2.0, 2.0, 2.0])
    assert r["value"] == pytest.approx(10.0)     # constant 2 over a span of 5
    assert r["uniform"] is False


def test_invalid_odd_number_of_intervals_is_rejected():
    # four points -> three intervals -> odd -> Simpson must refuse
    with pytest.raises(ValueError) as err:
        simpson([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 4.0, 9.0])
    assert "even number of intervals" in str(err.value)


def test_invalid_unequal_spacing_is_rejected_by_simpson():
    with pytest.raises(ValueError) as err:
        simpson([0.0, 1.0, 3.0], [0.0, 1.0, 4.0])
    assert "equal spacing" in str(err.value)


@pytest.mark.parametrize("x,y", [
    ([0.0, 2.0, 1.0], [0.0, 1.0, 2.0]),          # not increasing
    ([0.0, 1.0, 1.0], [0.0, 1.0, 2.0]),          # duplicate x
    ([0.0, 1.0], [0.0]),                         # lengths differ
    ([0.0, 1.0], [0.0, float("nan")]),           # non-finite value
])
def test_invalid_series_are_rejected(x, y):
    with pytest.raises(ValueError):
        trapz(x, y)


def test_hand_calculation_constant_and_cubic():
    # constant 5 over [0, 4] -> 20 by both rules
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    y = [5.0] * 5
    assert trapz(x, y)["value"] == pytest.approx(20.0)
    assert simpson(x, y)["value"] == pytest.approx(20.0)
    # Simpson is exact for cubics: the integral of x^3 over [0, 2] is 4
    x3 = [0.0, 1.0, 2.0]
    y3 = [0.0, 1.0, 8.0]
    assert simpson(x3, y3)["value"] == pytest.approx(4.0)
    assert trapz(x3, y3)["value"] == pytest.approx(5.0)   # the trapezoid is not


def test_hand_calculation_unit_conversion():
    assert to_degree_hours(120.0) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        to_degree_hours(120.0, unit_x="s")
