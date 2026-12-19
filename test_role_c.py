"""Role C tests: least squares line, four case types."""

import pytest

from smartmon.role_c_fit import fit_line


def test_valid_fit_recovers_a_known_line():
    x = [1, 2, 3, 4, 5, 6]
    y = [3 * xi + 7 for xi in x]
    fit = fit_line(x, y)
    assert fit["a"] == pytest.approx(3.0, abs=1e-12)
    assert fit["b"] == pytest.approx(7.0, abs=1e-12)
    assert fit["sse"] == pytest.approx(0.0, abs=1e-12)
    assert fit["r2"] == pytest.approx(1.0)


def test_valid_fit_with_noise_keeps_the_shape():
    x = [0, 1, 2, 3, 4, 5]
    y = [1.1, 2.9, 5.2, 6.8, 9.1, 11.0]
    fit = fit_line(x, y)
    assert 1.9 < fit["a"] < 2.1
    assert 0.8 < fit["b"] < 1.3
    assert 0.0 < fit["sse"] < 1.0
    assert fit["r2"] > 0.99
    assert fit["n"] == 6


def test_edge_exactly_three_points_is_the_minimum():
    fit = fit_line([0, 1, 2], [0, 1, 2])
    assert fit["a"] == pytest.approx(1.0)
    assert fit["b"] == pytest.approx(0.0)


def test_edge_flat_series_has_zero_slope():
    fit = fit_line([0, 1, 2, 3], [5.0, 5.0, 5.0, 5.0])
    assert fit["a"] == pytest.approx(0.0, abs=1e-12)
    assert fit["b"] == pytest.approx(5.0)
    assert fit["sse"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("x,y", [
    ([0, 1, 2], [0, 1]),                        # lengths differ
    ([0, 1], [0, 1]),                           # only two points
    ([0, 1, 1, 2], [0, 1, 2, 3]),               # duplicate x
    ([2, 2, 2, 2], [0, 1, 2, 3]),               # no spread in x
    ([0, 1, 2], [0, float("nan"), 3]),          # non-finite y
    ("abc", "def"),                             # strings
])
def test_invalid_inputs_are_rejected(x, y):
    with pytest.raises(ValueError):
        fit_line(x, y)


def test_hand_calculation_three_points():
    # (1,3), (2,5), (3,7): slope 2, intercept 1, residuals all zero
    fit = fit_line([1, 2, 3], [3, 5, 7])
    assert fit["a"] == pytest.approx(2.0)
    assert fit["b"] == pytest.approx(1.0)
    assert fit["residuals"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
    assert fit["y_pred"] == pytest.approx([3.0, 5.0, 7.0])


def test_hand_calculation_of_sse():
    # (0,0), (1,1), (2,2), (3,4): best line y = 1.3x - 0.2, SSE = 0.30
    fit = fit_line([0, 1, 2, 3], [0, 1, 2, 4])
    assert fit["a"] == pytest.approx(1.3)
    assert fit["b"] == pytest.approx(-0.2)
    assert fit["sse"] == pytest.approx(0.30)
