"""Role G (lecture 8): how the system will change next.

The cooling phase is modelled by Newton's law of cooling,

    dT/dt = -k (T - T_env),   T(t0) = T0

which has a closed-form solution, so both integrators can be compared with the
truth at h = 0.5 min and h = 0.1 min.

Euler takes one tangent step per interval (first order). RK4 takes four
weighted samples per interval (fourth order).
"""

from __future__ import annotations

import math

import numpy as np


def _validate(rhs, t0, temp0, t_end, h):
    if not callable(rhs):
        raise ValueError("rhs must be callable as rhs(t, T)")
    for name, v in (("t0", t0), ("temp0", temp0), ("t_end", t_end)):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{name} must be a number, got {type(v).__name__}")
        if not math.isfinite(float(v)):
            raise ValueError(f"{name} must be finite, got {v!r}")
    if isinstance(h, bool) or not isinstance(h, (int, float)):
        raise ValueError(f"h must be a number, got {type(h).__name__}")
    h = float(h)
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError(f"h must be positive and finite, got {h!r}")
    t0, temp0, t_end = float(t0), float(temp0), float(t_end)
    if t_end <= t0:
        raise ValueError(f"t_end must be greater than t0, got t0={t0:g}, t_end={t_end:g}")
    if h > (t_end - t0) + 1e-12:
        raise ValueError(f"h={h:g} is larger than the whole interval {t_end - t0:g}")
    n_float = (t_end - t0) / h
    n = int(round(n_float))
    if abs(n_float - n) > 1e-9:
        raise ValueError(
            f"h={h:g} does not divide the interval {t0:g}..{t_end:g} exactly "
            f"({n_float:.6f} steps); choose an h that does"
        )
    return t0, temp0, t_end, h, n


def solve_euler(rhs, t0, temp0, t_end, h, unit="degC"):
    """Explicit Euler path from ``t0`` to ``t_end``. Returns the whole path."""
    t0, temp0, t_end, h, n = _validate(rhs, t0, temp0, t_end, h)

    t_values = [t0]
    temp_values = [temp0]
    t, temp = t0, temp0
    for _ in range(n):
        temp = temp + h * rhs(t, temp)
        t = t + h
        t_values.append(t)
        temp_values.append(temp)

    return {
        "t": t_values,
        "T": temp_values,
        "n_steps": n,
        "h": h,
        "method": "explicit Euler",
        "order": "O(h)",
        "unit": unit,
        "final": temp_values[-1],
        "method_limit": (
            "Euler follows the tangent at the start of every step, so it always cuts the "
            "corner on a curved solution: first order, the error falls only linearly with h, "
            "and it is unstable for stiff problems where h*k is large."
        ),
    }


def solve_rk4(rhs, t0, temp0, t_end, h, unit="degC"):
    """Classical fourth-order Runge-Kutta path. Returns the whole path."""
    t0, temp0, t_end, h, n = _validate(rhs, t0, temp0, t_end, h)

    t_values = [t0]
    temp_values = [temp0]
    t, temp = t0, temp0
    for _ in range(n):
        k1 = rhs(t, temp)
        k2 = rhs(t + 0.5 * h, temp + 0.5 * h * k1)
        k3 = rhs(t + 0.5 * h, temp + 0.5 * h * k2)
        k4 = rhs(t + h, temp + h * k3)
        temp = temp + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t = t + h
        t_values.append(t)
        temp_values.append(temp)

    return {
        "t": t_values,
        "T": temp_values,
        "n_steps": n,
        "h": h,
        "method": "classical RK4",
        "order": "O(h^4)",
        "unit": unit,
        "final": temp_values[-1],
        "method_limit": (
            "RK4 samples the slope four times per step, so the error falls like h^4 and a "
            "coarse step is often enough. It costs four function evaluations per step, it is "
            "still not exact, and it can be fooled by a discontinuous right-hand side."
        ),
    }


def path_error(path, exact_fn):
    """Largest and final absolute deviation of a path from the exact solution."""
    if not callable(exact_fn):
        raise ValueError("exact_fn must be callable as exact_fn(t)")
    errors = [abs(T - exact_fn(t)) for t, T in zip(path["t"], path["T"])]
    return {
        "max_error": max(errors),
        "final_error": errors[-1],
        "n_points": len(errors),
    }


def estimate_cooling_k(t, y, t_env=25.0, margin=8.0, window=None):
    """Estimate the cooling constant k from the data, in 1/min.

    On the cooling branch, ln(T - T_env) is a straight line of slope -k, so a
    least squares line through the logarithms gives k. Points within ``margin``
    degrees of the ambient are excluded: there the logarithm amplifies noise
    and the reading is dominated by sensor resolution.
    """
    ts = np.asarray(list(t), dtype=float)
    ys = np.asarray(list(y), dtype=float)
    if ts.size != ys.size:
        raise ValueError("t and y must have the same length")
    if not (np.all(np.isfinite(ts)) and np.all(np.isfinite(ys))):
        raise ValueError("t and y must be finite")

    mask = (ys - t_env) > margin
    if window is not None:
        lo, hi = window
        mask &= (ts >= lo) & (ts <= hi)
    n = int(mask.sum())
    if n < 3:
        raise ValueError(
            f"only {n} points are more than {margin:g} degC above ambient; "
            f"k cannot be estimated from them"
        )

    tt = ts[mask]
    logs = np.log(ys[mask] - t_env)
    slope, intercept = np.polyfit(tt, logs, 1)
    predicted = slope * tt + intercept
    ss_res = float(np.sum((logs - predicted) ** 2))
    ss_tot = float(np.sum((logs - logs.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

    return {
        "k": float(-slope),
        "intercept": float(intercept),
        "n_points": n,
        "r2": r2,
        "window": window,
        "method_limit": (
            "k is a fitted number, not a measurement: it inherits the sensor noise, and the "
            "logarithm of a small difference from ambient magnifies that noise. Near ambient "
            "the estimate is unreliable, which is why the margin exists."
        ),
    }
