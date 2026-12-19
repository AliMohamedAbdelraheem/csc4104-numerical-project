"""Role D (lecture 5): the decision point.

When does the monitored quantity reach its limit? That is a root of

    f(t) = model(t) - limit

Two hand-coded solvers answer it: bisection (safe, slow, always bracketed) and
Newton (fast, needs a derivative and a good start). The comparison of iteration
counts is the deliverable.
"""

from __future__ import annotations

import math


def _check_callable(f, name="f"):
    if not callable(f):
        raise ValueError(f"{name} must be callable")


def _check_scalar(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _check_tolerance(tol, max_iter):
    if not isinstance(tol, (int, float)) or isinstance(tol, bool):
        raise ValueError("tol must be a number")
    if not math.isfinite(float(tol)) or float(tol) <= 0.0:
        raise ValueError(f"tol must be positive, got {tol!r}")
    if not isinstance(max_iter, int) or isinstance(max_iter, bool):
        raise ValueError("max_iter must be an integer")
    if max_iter < 1:
        raise ValueError(f"max_iter must be at least 1, got {max_iter}")


def bisection(f, a, b, tol=1e-6, max_iter=100, unit_x="min"):
    """Bracketed root of ``f`` on ``[a, b]`` by repeated halving.

    Rejects an interval whose endpoints do not have opposite signs: without a
    sign change the method has no root to close in on.
    """
    _check_callable(f)
    a = _check_scalar(a, "a")
    b = _check_scalar(b, "b")
    _check_tolerance(tol, max_iter)
    if a >= b:
        raise ValueError(f"a must be smaller than b, got a={a:g}, b={b:g}")

    fa = _check_scalar(f(a), "f(a)")
    fb = _check_scalar(f(b), "f(b)")
    if fa == 0.0:
        return _result(a, 0, True, 0.0, 0.0, tol, max_iter, [], "root sits on the left end")
    if fb == 0.0:
        return _result(b, 0, True, 0.0, 0.0, tol, max_iter, [], "root sits on the right end")
    if fa * fb > 0.0:
        raise ValueError(
            f"no sign change on [{a:g}, {b:g}]: f(a)={fa:+.6g} and f(b)={fb:+.6g} "
            f"have the same sign, so the interval does not bracket a root"
        )

    history = []
    lo, hi, flo = a, b, fa
    converged = False
    it = 0
    mid = 0.5 * (lo + hi)
    for it in range(1, max_iter + 1):
        mid = 0.5 * (lo + hi)
        fmid = _check_scalar(f(mid), "f(mid)")
        history.append({"iter": it, "a": lo, "b": hi, "mid": mid, "f(mid)": fmid})
        if fmid == 0.0 or 0.5 * (hi - lo) <= tol:
            converged = True
            break
        if flo * fmid < 0.0:
            hi = mid
        else:
            lo, flo = mid, fmid
    width = 0.5 * (hi - lo) if converged else hi - lo

    note = ("converged: the bracket is narrower than the tolerance" if converged
            else "iteration limit reached before the tolerance was met")
    return _result(mid, it, converged, abs(_check_scalar(f(mid), "f(mid)")),
                   width, tol, max_iter, history, note)


def _result(root, iterations, converged, residual, width, tol, max_iter, history, note):
    guaranteed = math.ceil(math.log2(1.0 / 1e-12))  # only for the message below
    return {
        "root": root,
        "iterations": iterations,
        "converged": converged,
        "residual": residual,
        "bracket_width": width,
        "tol": tol,
        "max_iter": max_iter,
        "history": history,
        "note": note,
        "method_limit": (
            "Bisection halves the bracket every step, so the error is guaranteed below the "
            "final bracket width and the iteration count is predictable (about "
            f"{guaranteed} halvings for full double precision). It never diverges, but it is "
            "slow and it needs a sign change to start. It finds one root, not all of them."
        ),
    }


def newton(f, df, x0, tol=1e-6, max_iter=100, unit_x="min"):
    """Root of ``f`` from the start point ``x0`` by Newton's method.

    Needs the derivative ``df``. Rejects a zero derivative at the start (the
    tangent is horizontal, the step is undefined) and stops with a clear error
    if the iteration walks off to infinity.
    """
    _check_callable(f)
    _check_callable(df, "df")
    x = _check_scalar(x0, "x0")
    _check_tolerance(tol, max_iter)

    history = []
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        fx = _check_scalar(f(x), "f(x)")
        dfx = _check_scalar(df(x), "df(x)")
        if dfx == 0.0:
            raise ValueError(
                f"zero derivative at x={x:.6g}: the Newton step is undefined "
                f"(the tangent is horizontal, the method stalls)"
            )
        step = fx / dfx
        x_new = x - step
        if not math.isfinite(x_new):
            raise ValueError(f"Newton diverged from x0={x0:g}: the step left the finite range")
        history.append({"iter": it, "x": x, "f(x)": fx, "df(x)": dfx, "step": step})
        x = x_new
        if abs(step) <= tol:
            converged = True
            break

    residual = abs(_check_scalar(f(x), "f(x)"))
    note = ("converged: the last step was smaller than the tolerance" if converged
            else "iteration limit reached before the tolerance was met")
    return {
        "root": x,
        "iterations": it,
        "converged": converged,
        "residual": residual,
        "bracket_width": None,
        "tol": tol,
        "max_iter": max_iter,
        "history": history,
        "note": note,
        "method_limit": (
            "Newton converges quadratically near a simple root, so it usually needs a handful "
            "of steps, but it can diverge, cycle, or land on a different root depending on the "
            "start. It needs an analytic derivative and a root with a non-zero slope. Its speed "
            "is a local promise, not a global one: the guarantee belongs to bisection."
        ),
    }


def find_brackets(f, a, b, n=200):
    """Scan ``[a, b]`` on ``n`` sub-intervals and return every sign-change bracket."""
    _check_callable(f)
    a = _check_scalar(a, "a")
    b = _check_scalar(b, "b")
    if not isinstance(n, int) or isinstance(n, bool) or n < 2:
        raise ValueError(f"n must be an integer >= 2, got {n!r}")
    if a >= b:
        raise ValueError(f"a must be smaller than b, got a={a:g}, b={b:g}")

    step = (b - a) / n
    brackets = []
    x_prev = a
    f_prev = _check_scalar(f(a), "f(a)")
    for k in range(1, n + 1):
        x = a + k * step
        fx = _check_scalar(f(x), "f(x)")
        if f_prev == 0.0:
            # the root sits exactly on a scan node: return the interval around it
            left = x_prev - step if x_prev - step >= a else x_prev
            right = x_prev + step if x_prev + step <= b else x_prev
            if (left, right) not in brackets:
                brackets.append((left, right))
        elif f_prev * fx < 0.0:
            brackets.append((x_prev, x))
        x_prev, f_prev = x, fx
    return brackets
