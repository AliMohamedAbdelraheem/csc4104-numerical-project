"""Role F (lecture 7): integration, the accumulated quantity.

How much temperature did the machine carry over the window? That is the area
under the curve, in degree-minutes (degC*min). Two hand-coded composite rules:

    trapz     works with any spacing, second order
    simpson   needs a uniform step and an even number of intervals, fourth order

The brief requires Simpson to refuse an odd number of intervals, because the
1/3 rule pairs up intervals two at a time.
"""

from __future__ import annotations

import math


def _validate(x, y):
    if isinstance(x, (str, bytes)) or isinstance(y, (str, bytes)):
        raise ValueError("x and y must be sequences of numbers, not strings")
    xs = [float(v) for v in x]
    ys = [float(v) for v in y]
    if len(xs) != len(ys):
        raise ValueError(f"x and y must have the same length, got {len(xs)} and {len(ys)}")
    if not all(math.isfinite(v) for v in xs + ys):
        raise ValueError("x and y must be finite: fill or drop missing readings first")
    if len(set(xs)) != len(xs):
        raise ValueError("duplicate x values are not allowed")
    for a, b in zip(xs, xs[1:]):
        if b <= a:
            raise ValueError(f"x must be strictly increasing, but {a:g} comes before {b:g}")
    return xs, ys


def _uniform_step(xs, rule):
    if len(xs) < 2:
        raise ValueError(f"{rule} needs at least two points, got {len(xs)}")
    h = xs[1] - xs[0]
    if h <= 0.0:
        raise ValueError(f"the step h must be positive, got h={h:g}")
    for a, b in zip(xs, xs[1:]):
        if abs((b - a) - h) > 1e-9 * max(1.0, abs(h)):
            raise ValueError(
                f"{rule} needs equal spacing, but the step changes from {h:g} to {b - a:g} "
                f"at x={a:g}"
            )
    return h


def trapz(x, y, unit_x="min", unit_y="degC"):
    """Composite trapezoid rule. Accepts unequal spacing."""
    xs, ys = _validate(x, y)
    if len(xs) < 2:
        raise ValueError(f"the trapezoid rule needs at least two points, got {len(xs)}")

    total = 0.0
    for i in range(len(xs) - 1):
        total += 0.5 * (ys[i] + ys[i + 1]) * (xs[i + 1] - xs[i])

    steps = [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
    uniform = all(abs(s - steps[0]) <= 1e-9 * max(1.0, abs(steps[0])) for s in steps)

    return {
        "value": total,
        "unit": f"{unit_y}*{unit_x}",
        "rule": "trapezoid (composite)",
        "n_intervals": len(xs) - 1,
        "h": steps[0] if uniform else None,
        "uniform": uniform,
        "order": "O(h^2)",
        "method_limit": (
            "The trapezoid rule is exact for a straight line and second order otherwise: "
            "halving h cuts the error by about four. It needs no uniform spacing, but it "
            "under-estimates a convex curve and over-estimates a concave one, and it says "
            "nothing about the error unless a reference value exists."
        ),
    }


def simpson(x, y, unit_x="min", unit_y="degC"):
    """Composite Simpson 1/3 rule. Uniform step, even number of intervals."""
    xs, ys = _validate(x, y)
    n_points = len(xs)
    if n_points < 3:
        raise ValueError(f"Simpson's rule needs at least three points, got {n_points}")

    n_intervals = n_points - 1
    if n_intervals % 2 != 0:
        raise ValueError(
            f"Simpson's 1/3 rule needs an even number of intervals, got {n_intervals} "
            f"(odd). Drop one end point, merge the last panel with the trapezoid rule, "
            f"or resample the series."
        )

    h = _uniform_step(xs, "Simpson's rule")

    total = ys[0] + ys[-1]
    for i in range(1, n_points - 1):
        total += (4.0 if i % 2 == 1 else 2.0) * ys[i]
    total *= h / 3.0

    return {
        "value": total,
        "unit": f"{unit_y}*{unit_x}",
        "rule": "Simpson 1/3 (composite)",
        "n_intervals": n_intervals,
        "h": h,
        "uniform": True,
        "order": "O(h^4)",
        "method_limit": (
            "Simpson's rule is exact up to cubics and fourth order otherwise: halving h cuts "
            "the error by about sixteen, but only while the curve is smooth on the scale of "
            "the panels. It requires a uniform step and an even number of intervals, and on "
            "noisy data the noise floor, not the rule, sets the error."
        ),
    }


def to_degree_hours(value, unit_x="min"):
    """Convert an integral in degC*min to degC*hour (the reporting unit)."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("value must be a number")
    if unit_x != "min":
        raise ValueError("only degree-minutes can be converted here")
    return float(value) / 60.0
