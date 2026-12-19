"""Role C (lecture 4): least squares line through noisy readings.

The trend despite the noise: y = a*x + b, with the residuals, the sum of
squared errors and the slope read in its own units.

NumPy is used only for vectorised sums, which the brief allows; the closed-form
least squares formulas are written out, not called from a fitting library.
"""

from __future__ import annotations

import math

import numpy as np


def _validate(x, y):
    if isinstance(x, (str, bytes)) or isinstance(y, (str, bytes)):
        raise ValueError("x and y must be sequences of numbers, not strings")
    xs = np.asarray(list(x), dtype=float)
    ys = np.asarray(list(y), dtype=float)
    if xs.ndim != 1 or ys.ndim != 1:
        raise ValueError("x and y must be one-dimensional")
    if xs.size != ys.size:
        raise ValueError(f"x and y must have the same length, got {xs.size} and {ys.size}")
    if xs.size < 3:
        raise ValueError(f"at least three points are needed to judge a fit, got {xs.size}")
    if not np.all(np.isfinite(xs)) or not np.all(np.isfinite(ys)):
        raise ValueError("x and y must be finite: fill or drop missing readings first")
    if len(np.unique(xs)) != xs.size:
        raise ValueError("duplicate x values are not allowed in a least squares fit")
    if np.ptp(xs) == 0.0:
        raise ValueError("x has no spread: a slope is undefined")
    return xs, ys


def fit_line(x, y, unit_x="min", unit_y="degC"):
    """Least squares line ``y = a*x + b``.

    Returns a, b, the predicted values, the residuals, SSE, R^2, the standard
    error of the slope and a plain-language reading of the slope in its units.
    """
    xs, ys = _validate(x, y)
    n = xs.size

    mean_x = float(xs.mean())
    mean_y = float(ys.mean())
    sxx = float(np.sum((xs - mean_x) ** 2))
    sxy = float(np.sum((xs - mean_x) * (ys - mean_y)))

    a = sxy / sxx
    b = mean_y - a * mean_x

    y_pred = a * xs + b
    residuals = ys - y_pred
    sse = float(np.sum(residuals ** 2))
    sst = float(np.sum((ys - mean_y) ** 2))
    r2 = 1.0 - sse / sst if sst > 0.0 else 1.0
    residual_std = math.sqrt(sse / (n - 2)) if n > 2 else float("nan")
    se_a = residual_std / math.sqrt(sxx) if sxx > 0.0 else float("nan")

    per_hour = a * 60.0
    interpretation = (
        f"the series changes by {a:+.4f} {unit_y} per {unit_x}, "
        f"that is {per_hour:+.2f} {unit_y} per hour"
    )

    return {
        "a": a,
        "b": b,
        "n": n,
        "y_pred": y_pred.tolist(),
        "residuals": residuals.tolist(),
        "sse": sse,
        "sst": sst,
        "r2": r2,
        "residual_std": residual_std,
        "se_slope": se_a,
        "slope_unit": f"{unit_y} per {unit_x}",
        "intercept_unit": unit_y,
        "interpretation": interpretation,
        "method_limit": (
            "Least squares minimises the squared vertical distance, so one bad reading pulls "
            "the line. The line describes the window it was fitted on and says nothing outside "
            "it; a single slope over two regimes averages a rise and a fall into a flat, "
            "meaningless trend. R^2 is a fit measure, not a physical claim."
        ),
    }


def plot_fit(x, y, fit, path, title="Least squares trend", xlabel="time (min)",
             ylabel="temperature (degC)"):
    """Save observations + fitted line to ``path``. Returns the path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = np.asarray(list(x), dtype=float)
    ys = np.asarray(list(y), dtype=float)
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    ax.plot(xs, ys, "o", ms=3.5, color="#1f4e79", label="readings")
    ax.plot(xs, fit["a"] * xs + fit["b"], "-", lw=1.8, color="#c00000",
            label=f"fit: y = {fit['a']:.4f}x {fit['b']:+.2f}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}  (R^2 = {fit['r2']:.4f}, SSE = {fit['sse']:.2f})", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
