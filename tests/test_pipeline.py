"""Role H tests: the whole tool runs end to end and the numbers agree."""

import math

import pytest

import main as pipeline


@pytest.fixture(scope="module")
def results():
    return pipeline.run_pipeline(verbose=False, make_figures=False)


def test_every_loop_returns_a_result(results):
    assert set(results) == {"A", "B", "C", "D", "E", "F", "G"}


def test_the_error_report_matches_the_data_card(results):
    assert results["A"]["percent_error"] == pytest.approx(4.0, abs=0.05)
    assert results["A"]["accepted"] is True
    assert results["A"]["accepted_at_3pct"] is False


def test_the_gap_is_filled_and_the_outside_answer_is_worse(results):
    assert abs(results["B"]["inside_error"]) < 1.0
    assert abs(results["B"]["outside_error"]) > 2.0


def test_the_trend_and_the_decision_are_consistent(results):
    assert 0.2 < results["C"]["load"]["a"] < 0.5           # degC per min
    decision = results["D"]["decision_min"]
    assert 110.0 < decision < 130.0
    assert abs(results["D"]["decision_error_min"]) < 10.0
    assert results["D"]["model_spread_min"] > 1.0          # the model matters more than the solver


def test_the_integrals_sit_close_to_the_exact_value(results):
    full = results["F"]["full"]
    assert full["exact"] > 0
    assert abs(full["trapz"] - full["exact"]) / full["exact"] < 0.01
    assert abs(full["simpson"] - full["exact"]) / full["exact"] < 0.01


def test_the_forecast_is_after_the_switch_off(results):
    assert results["G"]["forecast_safe_time"] > results["G"]["t0"]
    assert results["G"]["k"] == pytest.approx(0.0242, abs=0.005)
    for h in ("0.5", "0.1"):
        assert results["G"]["paths"][h]["rk4_max_error"] < results["G"]["paths"][h]["euler_max_error"]


def test_no_result_is_nan(results):
    def walk(node):
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif isinstance(node, float):
            assert not math.isnan(node)

    walk(results)
