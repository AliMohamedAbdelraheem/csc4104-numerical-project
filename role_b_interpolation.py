"""Role B (lecture 3): linear interpolation, and the difference between
interpolating inside the data range and extrapolating outside it.

One function does both, but it always says which one it did, because the two
answers do not carry the same confidence.
"""

from __future__ import annotations

import math


def _as_float_list(values, name):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of numbers, not a string")
    try:
        seq = list(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence of numbers") from exc
    out = []
    for v in seq:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{name} holds a non-numeric entry: {v!r}")
        v = float(v)
        if not math.isfinite(v):
            raise ValueError(f"{name} holds a non-finite entry: {v!r}")
        out.append(v)
    return out


def _validate_nodes(x, y):
    xs = _as_float_list(x, "x")
    ys = _as_float_list(y, "y")
    if len(xs) != len(ys):
        raise ValueError(f"x and y must have the same length, got {len(xs)} and {len(ys)}")
    if len(xs) < 2:
        raise ValueError(f"at least two nodes are needed, got {len(xs)}")
    if len(set(xs)) != len(xs):
        raise ValueError("duplicate x values are not allowed: the interpolant would be ambiguous")
    for a, b in zip(xs, xs[1:]):
        if b <= a:
            raise ValueError(f"x must be strictly increasing, but {a:g} comes before {b:g}")
    return xs, ys


def interpolate(x, y, xq, unit_x="min", unit_y="degC"):
    """Linear interpolation of ``y`` at ``xq``, with the mode stated.

    Inside the node range this is interpolation and the error is bounded by the
    local curvature, roughly (h^2/8) * max|y''|. Outside the range the same
    straight line is used but it is extrapolation: there is no error bound and
    confidence falls as the query walks away from the data.

    Returns a dict:
        estimate, mode ('interpolation' | 'extrapolation'), bracket, y0, y1,
        slope, bracket_width, distance_to_nearest_node, method_limit, note.
    """
    xs, ys = _validate_nodes(x, y)

    if isinstance(xq, bool) or not isinstance(xq, (int, float)):
        raise ValueError(f"xq must be a single number, got {type(xq).__name__}")
    xq = float(xq)
    if not math.isfinite(xq):
        raise ValueError(f"xq must be finite, got {xq!r}")

    inside = xs[0] <= xq <= xs[-1]

    # Locate the segment. Hand-written search: no library interpolation is used.
    if inside:
        i = 0
        for k in range(len(xs) - 1):
            if xs[k] <= xq <= xs[k + 1]:
                i = k
                break
        mode = "interpolation"
    elif xq < xs[0]:
        i = 0
        mode = "extrapolation"
    else:
        i = len(xs) - 2
        mode = "extrapolation"

    x0, x1 = xs[i], xs[i + 1]
    y0, y1 = ys[i], ys[i + 1]
    if x1 == x0:  # guarded by the duplicate check, kept as a hard stop
        raise ValueError("the located segment has zero width")
    slope = (y1 - y0) / (x1 - x0)
    estimate = y0 + slope * (xq - x0)

    distance = min(abs(xq - xi) for xi in xs)
    width = x1 - x0

    if mode == "interpolation":
        note = (f"{xq:g} {unit_x} lies between the nodes {x0:g} and {x1:g}; the answer is "
                f"bounded by the data on both sides")
        method_limit = (
            "Linear interpolation error is bounded by (h^2/8)*max|d2y/dx2| on the segment, "
            "h being the node spacing. The bound is small here because h is fixed and the "
            "curve is smooth, but the true value is never known at the query point."
        )
    else:
        side = "below the first node" if xq < xs[0] else "beyond the last node"
        note = (f"{xq:g} {unit_x} lies {side} ({xs[0]:g}..{xs[-1]:g}); the answer leans on the "
                f"nearest segment only and is an extrapolation")
        method_limit = (
            "Extrapolation has no error bound: the straight line is forced past the last "
            "measured point and any curvature or change of regime is invisible. Confidence "
            f"falls with the distance from the data, here {distance:g} {unit_x}."
        )

    return {
        "xq": xq,
        "estimate": estimate,
        "mode": mode,
        "bracket": (x0, x1),
        "y0": y0,
        "y1": y1,
        "slope": slope,
        "slope_unit": f"{unit_y} per {unit_x}",
        "bracket_width": width,
        "distance_to_nearest_node": distance,
        "unit_y": unit_y,
        "method_limit": method_limit,
        "note": note,
    }
