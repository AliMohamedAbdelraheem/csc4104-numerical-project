"""Role A tests: the four case types for error_report, plus the cleaning rules."""

import math
import pathlib

import pytest

from smartmon.models import nominal_temperature
from smartmon.role_a_data import (DataError, clean_series, complete_series,
                                  error_report, load_series, validate_dataset)

ROOT = pathlib.Path(__file__).resolve().parents[1]


# --- valid case ------------------------------------------------------------

def test_valid_reading_is_accepted_with_all_three_errors():
    r = error_report(71.76, 69.0, tolerance_percent=5.0)
    assert r["accepted"] is True
    assert r["abs_error"] == pytest.approx(2.76, abs=1e-9)
    assert r["rel_error"] == pytest.approx(0.04, abs=1e-9)
    assert r["percent_error"] == pytest.approx(4.0, abs=1e-9)
    assert "ACCEPTED" in r["verdict"]


def test_the_brief_case_four_percent_error_five_percent_tolerance():
    # brief section 7, team case 1
    r = error_report(104.0, 100.0, 5.0)
    assert r["percent_error"] == pytest.approx(4.0)
    assert r["accepted"] is True


# --- edge cases ------------------------------------------------------------

def test_edge_error_exactly_equal_to_the_tolerance_is_accepted():
    r = error_report(105.0, 100.0, 5.0)
    assert r["percent_error"] == pytest.approx(5.0)
    assert r["accepted"] is True          # the rule is "within or equal"
    assert r["margin_percent"] == pytest.approx(0.0, abs=1e-12)


def test_edge_zero_error_and_a_negative_measured_value():
    r = error_report(42.0, 42.0, 1.0)
    assert r["percent_error"] == 0.0
    assert r["accepted"] is True
    r2 = error_report(-7.5, -6.0, 30.0)
    assert r2["abs_error"] == pytest.approx(1.5)
    assert r2["percent_error"] == pytest.approx(25.0)


def test_edge_a_rejected_reading_says_by_how_much():
    r = error_report(104.0, 100.0, 3.0)
    assert r["accepted"] is False
    assert r["margin_percent"] == pytest.approx(-1.0)
    assert "REJECTED" in r["verdict"]


# --- rejected invalid inputs ----------------------------------------------

@pytest.mark.parametrize("measured,reference,tolerance", [
    (10.0, 0.0, 5.0),        # zero reference: relative error undefined
    (10.0, 20.0, 0.0),       # zero tolerance
    (10.0, 20.0, -1.0),      # negative tolerance
    (float("nan"), 20.0, 5.0),
    (10.0, float("inf"), 5.0),
    ("10", 20.0, 5.0),       # not a number
    (True, 20.0, 5.0),       # bool is not a measurement
])
def test_invalid_inputs_are_rejected(measured, reference, tolerance):
    with pytest.raises(ValueError):
        error_report(measured, reference, tolerance)


# --- comparison with a hand calculation -----------------------------------

def test_hand_calculation_three_and_four_percent():
    # 103 vs 100: absolute 3, relative 0.03, percentage 3.0 %
    r = error_report(103.0, 100.0, 5.0)
    assert r["abs_error"] == pytest.approx(3.0)
    assert r["rel_error"] == pytest.approx(0.03)
    assert r["percent_error"] == pytest.approx(3.0)
    # 96 vs 100: absolute 4 (the sign of the difference does not matter)
    r2 = error_report(96.0, 100.0, 5.0)
    assert r2["abs_error"] == pytest.approx(4.0)
    assert r2["percent_error"] == pytest.approx(4.0)


# --- the series and its cleaning ------------------------------------------

def test_cleaning_keeps_51_rows_and_reports_every_edit():
    raw = load_series(ROOT / "data" / "raw_data.csv")
    cleaned = clean_series(raw)
    assert cleaned["n_raw"] == 53
    assert cleaned["n_kept"] == 51
    assert cleaned["n_dropped"] == 2
    assert cleaned["missing_at"] == [105.0]
    assert len(cleaned["edits"]) == 3
    assert cleaned["y"][cleaned["t"].index(105.0)] is None
    info = validate_dataset(cleaned)
    assert info["n_points"] == 51
    assert info["step"] == 5.0


def test_cleaning_rejects_a_broken_step():
    broken = {"t": [0.0, 5.0, 12.0], "y": [1.0, 2.0, 3.0],
              "reference": [None] * 3, "notes": [""] * 3, "path": "memory"}
    with pytest.raises(DataError):
        clean_series(broken)


def test_validate_dataset_rejects_two_missing_readings():
    series = {"t": [float(5 * i) for i in range(41)],
              "y": [None if i in (3, 9) else 30.0 for i in range(41)],
              "reference": [None] * 41, "notes": [""] * 41, "path": "memory"}
    with pytest.raises(DataError):
        validate_dataset(series)


def test_complete_series_fills_only_the_missing_point():
    series = {"t": [0.0, 5.0, 10.0], "y": [1.0, None, 3.0],
              "reference": [None] * 3, "notes": [""] * 3, "path": "memory"}
    t, y, filled = complete_series(series, {5.0: 2.0})
    assert y == [1.0, 2.0, 3.0]
    assert filled == [5.0]
    with pytest.raises(DataError):
        complete_series(series, {})
