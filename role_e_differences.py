"""Role E (lecture 6): finite differences.

How fast is the quantity changing right now? Three one-sided/centred stencils
for the first derivative and one for the second, plus the h study that shows
where truncation error gives way to rounding error.

Every stencil needs a positive step h. A zero or negative h is rejected: the
difference quotient is undefined there.
"""

from __future__ import annotations

import math


def _validate_series(x, y):
    if isinstance(x, (str, bytes)) or isinstance(y, (str, bytes)):
        raise ValueError("x and y must be sequences of numbers, not strings")
    xs = [float(v) for v in x]
    ys = [float(v) for v in y]
    if len(xs) != len(ys):
        raise ValueError(f"x and y must have the same length, got {len(xs)} and {len(ys)}")
    if len(xs) < 2:
        raise ValueError(f"at least two points are needed, got {len(xs)}")
    if not all(math.isfinite(v) for v in xs + ys):
        raise ValueError("x and y must be finite: fill or drop missing readings first")
    if len(set(xs)) != len(xs):
        raise ValueError("duplicate x values are not allowed")
    h = xs[1] - xs[0]
    if h <= 0.0:
        raise ValueError(f"the step h must be positive, got h={h:g}")
    for a, b in zip(xs, xs[1:]):
        if b <= a:
            raise ValueError(f"x must be strictly increasing, but {a:g} comes before {b:g}")
        if abs((b - a) - h) > 1e-9 * max(1.0, abs(h)):
            raise ValueError(
                f"the stencils need a uniform step, but the spacing changes from {h:g} "
                f"to {b - a:g} at x={a:g}"
            )
    return xs, ys, h


def _check_h(h):
    if isinstance(h, bool) or not isinstance(h, (int, float)):
        raise ValueError(f"h must be a number, got {type(h).__name__}")
    h = float(h)
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError(f"h must be positive and finite, got {h!r}")
    return h


def _pack(h, values, order, extra=""):
    return {
        "h": h,
        "values": values,
        "order": order,
        "method_limit": (
            f"Local truncation error {order}. Total error is truncation plus rounding: as h "
            f"shrinks the truncation term falls but the subtraction in the numerator loses "
            f"significant digits, so the error turns back up below h ~ sqrt(machine epsilon) "
            f"for a first difference. {extra}".strip()
        ),
    }


def forward_diff(x, y, unit_x="min", unit_y="degC"):
    """Forward difference (y[i+1]-y[i])/h. The last point has no value."""
    xs, ys, h = _validate_series(x, y)
    n = len(xs)
    values = [(ys[i + 1] - ys[i]) / h for i in range(n - 1)] + [None]
    return _pack(h, values, "O(h)", "The forward stencil leans on the next reading, so the last "
                                    "point of the series has no estimate.")


def backward_diff(x, y, unit_x="min", unit_y="degC"):
    """Backward difference (y[i]-y[i-1])/h. The first point has no value."""
    xs, ys, h = _validate_series(x, y)
    values = [None] + [(ys[i] - ys[i - 1]) / h for i in range(1, len(xs))]
    return _pack(h, values, "O(h)", "The backward stencil leans on the previous reading, so the "
                                    "first point of the series has no estimate.")


def central_diff(x, y, unit_x="min", unit_y="degC"):
    """Central difference (y[i+1]-y[i-1])/(2h). First and last points have no value."""
    xs, ys, h = _validate_series(x, y)
    n = len(xs)
    if n < 3:
        raise ValueError(f"the central stencil needs at least three points, got {n}")
    values = [None] + [(ys[i + 1] - ys[i - 1]) / (2.0 * h) for i in range(1, n - 1)] + [None]
    return _pack(h, values, "O(h^2)", "The central stencil is one order more accurate than the "
                                      "one-sided ones but loses the two end points.")


def second_derivative(x, y, unit_x="min", unit_y="degC"):
    """Second difference (y[i+1]-2y[i]+y[i-1])/h^2. First and last points have no value."""
    xs, ys, h = _validate_series(x, y)
    n = len(xs)
    if n < 3:
        raise ValueError(f"the second difference needs at least three points, got {n}")
    values = [None] + [(ys[i + 1] - 2.0 * ys[i] + ys[i - 1]) / (h * h)
                       for i in range(1, n - 1)] + [None]
    return _pack(h, values, "O(h^2)",
                 "The second difference subtracts three nearly equal numbers, so it amplifies "
                 "noise: on a 2 % noisy series the second derivative is the noisiest column in "
                 "the table and should not be read point by point.")


# --- scalar versions, used by the h study ---------------------------------

def forward_difference_at(f, t, h):
    """(f(t+h) - f(t)) / h for one point, with h checked to be positive."""
    if not callable(f):
        raise ValueError("f must be callable")
    h = _check_h(h)
    return (f(t + h) - f(t)) / h


def central_difference_at(f, t, h):
    """(f(t+h) - f(t-h)) / (2h) for one point."""
    if not callable(f):
        raise ValueError("f must be callable")
    h = _check_h(h)
    return (f(t + h) - f(t - h)) / (2.0 * h)


def second_derivative_at(f, t, h):
    """(f(t+h) - 2f(t) + f(t-h)) / h^2 for one point."""
    if not callable(f):
        raise ValueError("f must be callable")
    h = _check_h(h)
    return (f(t + h) - 2.0 * f(t) + f(t - h)) / (h * h)


def h_study(f, df_exact, t0, h_values):
    """Compare forward and central differences with the exact derivative.

    The point of the table: as h shrinks the truncation error falls, until the
    subtraction in the numerator runs out of significant digits and rounding
    takes over. Returns one row per h.
    """
    if not callable(f) or not callable(df_exact):
        raise ValueError("f and df_exact must be callable")
    hs = [_check_h(h) for h in h_values]
    if not hs:
        raise ValueError("h_values must not be empty")

    exact = float(df_exact(t0))
    rows = []
    prev_best = None
    for h in hs:
        fwd = forward_difference_at(f, t0, h)
        cen = central_difference_at(f, t0, h)
        err_f = abs(fwd - exact)
        err_c = abs(cen - exact)
        best = min(err_f, err_c)
        if prev_best is None:
            regime = "baseline"
        elif best < prev_best:
            regime = "truncation still falling"
        else:
            regime = "rounding now dominates"
        prev_best = best if prev_best is None else min(prev_best, best)
        rows.append({
            "h": h,
            "forward": fwd,
            "central": cen,
            "exact": exact,
            "err_forward": err_f,
            "err_central": err_c,
            "regime": regime,
        })
    return rows
