"""Role A (lecture 1): collection, cleaning, and the error report.

Deliverables of this module
---------------------------
data.csv + DATA_CARD.md   (written by scripts/generate_data.py)
error_report              absolute, relative and percentage error, plus the
                          accept / reject verdict against a tolerance.

The cleaning rules are deliberately small and explicit, because the brief
requires every manual edit on the values to be declared on the data card:

    R1  rows whose temperature is outside the sensor's valid range
        [0, 120] degC are dropped (999 is the logger's saturation sentinel)
    R2  duplicate timestamps keep the first surviving row
    R3  rows are sorted by time, then the fixed step is verified
    R4  an empty temperature stays empty: it is a missing reading, not a zero
"""

from __future__ import annotations

import csv
import math

from .models import STEP_MIN

SENSOR_MIN_C = 0.0
SENSOR_MAX_C = 120.0
MIN_POINTS = 40          # brief section 4: at least 40 readings


class DataError(ValueError):
    """Raised when the monitoring series cannot be used as it stands."""


# --- loading ---------------------------------------------------------------

def _to_float_or_none(text):
    text = (text or "").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError as exc:
        raise DataError(f"not a number in the series file: {text!r}") from exc


def load_series(path):
    """Read a series file (raw or cleaned) into column lists.

    Empty temperature cells become ``None``: the reading is missing, it is not
    zero and it must never be silently replaced by zero.
    """
    t, temp, reference, notes = [], [], [], []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        required = {"t_min", "temp_c", "reference_c", "note"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise DataError(f"{path}: missing column(s) {sorted(missing)}")
        for row in reader:
            t.append(_to_float_or_none(row["t_min"]))
            temp.append(_to_float_or_none(row["temp_c"]))
            reference.append(_to_float_or_none(row["reference_c"]))
            notes.append((row["note"] or "").strip())
    if not t:
        raise DataError(f"{path}: the file holds no readings")
    return {"t": t, "y": temp, "reference": reference, "notes": notes, "path": str(path)}


# --- cleaning --------------------------------------------------------------

def clean_series(series, step=STEP_MIN,
                 sensor_min=SENSOR_MIN_C, sensor_max=SENSOR_MAX_C,
                 source_path=None):
    """Apply rules R1-R4 and return the cleaned series plus an edit log.

    Returns a dict with ``t``, ``y`` (None where the reading is missing),
    ``reference``, ``notes``, ``edits`` (list of human-readable strings),
    ``missing_at`` (times of missing readings) and the counts.
    """
    rows = list(zip(series["t"], series["y"], series["reference"], series["notes"]))
    edits = []
    n_raw = len(rows)

    # R1: sensor range. A saturation sentinel is a sensor reset, not a temperature.
    kept = []
    for row in rows:
        t_i, y_i = row[0], row[1]
        if y_i is not None and not (sensor_min <= y_i <= sensor_max):
            edits.append(f"t={t_i:g} min: value {y_i:g} degC is outside the sensor "
                         f"range [{sensor_min:g}, {sensor_max:g}] - row dropped (sentinel)")
            continue
        kept.append(row)

    # R3a: sort by time (stable, so the logger's own order breaks ties).
    kept.sort(key=lambda r: r[0])

    # R2: duplicate timestamps keep the first surviving row.
    deduped = []
    seen = set()
    for row in kept:
        if row[0] in seen:
            edits.append(f"t={row[0]:g} min: duplicate timestamp - later row dropped "
                         f"(value {row[1] if row[1] is not None else 'empty'})")
            continue
        seen.add(row[0])
        deduped.append(row)

    # R3b: the step must be fixed.
    times = [r[0] for r in deduped]
    for a, b in zip(times, times[1:]):
        if abs((b - a) - step) > 1e-9:
            raise DataError(f"step is not fixed: {b - a:g} min between t={a:g} "
                            f"and t={b:g}, expected {step:g} min")

    # R4: an empty cell stays empty.
    missing_at = [r[0] for r in deduped if r[1] is None]
    for t_i in missing_at:
        edits.append(f"t={t_i:g} min: no reading was logged - kept as missing "
                     f"(filled later by linear interpolation, see role B)")

    return {
        "t": times,
        "y": [r[1] for r in deduped],
        "reference": [r[2] for r in deduped],
        "notes": [r[3] for r in deduped],
        "edits": edits,
        "n_raw": n_raw,
        "n_kept": len(deduped),
        "n_dropped": n_raw - len(deduped),
        "missing_at": missing_at,
        "step": step,
        "path": source_path or series.get("path", ""),
    }


def validate_dataset(series, step=STEP_MIN, min_points=MIN_POINTS):
    """Check the brief's data acceptance conditions (section 4)."""
    t = series["t"]
    if len(t) < min_points:
        raise DataError(f"only {len(t)} readings; the brief requires at least {min_points}")
    for a, b in zip(t, t[1:]):
        if abs((b - a) - step) > 1e-9:
            raise DataError(f"step is not fixed between t={a:g} and t={b:g}")
    if series["y"].count(None) > 1:
        raise DataError(f"{series['y'].count(None)} missing readings; the brief allows one")
    return {
        "n_points": len(t),
        "step": step,
        "span": (t[0], t[-1]),
        "missing": [t[i] for i, v in enumerate(series["y"]) if v is None],
    }


def complete_series(series, fill):
    """Return (t, y) with the missing readings replaced by ``fill``.

    ``fill`` maps a time to the interpolated estimate. Filling is a manual edit
    on the values, so every filled point is reported on the data card.
    """
    y = []
    filled = []
    for t_i, v in zip(series["t"], series["y"]):
        if v is None:
            if t_i not in fill:
                raise DataError(f"no replacement supplied for the missing reading at t={t_i:g}")
            y.append(float(fill[t_i]))
            filled.append(t_i)
        else:
            y.append(v)
    return series["t"], y, filled


# --- the error report ------------------------------------------------------

def error_report(measured, reference, tolerance_percent=5.0,
                 unit="degC", quantity="CPU temperature"):
    """Compare one reading with its reference and decide whether to trust it.

    Returns absolute error, relative error, percentage error and the verdict
    against ``tolerance_percent``.

    The reference is the yardstick, so a zero reference is rejected: relative
    error would be undefined there. A pass means "this reading is within
    tolerance of this reference", not "this sensor is unbiased" - see
    ``method_limit`` in the result.
    """
    for name, value in (("measured", measured), ("reference", reference)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number, got {type(value).__name__}")
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite, got {value!r}")
    if float(reference) == 0.0:
        raise ValueError("relative error is undefined for a zero reference")
    if isinstance(tolerance_percent, bool) or not isinstance(tolerance_percent, (int, float)):
        raise ValueError("tolerance_percent must be a number")
    if not math.isfinite(float(tolerance_percent)) or float(tolerance_percent) <= 0.0:
        raise ValueError(f"tolerance_percent must be positive, got {tolerance_percent!r}")

    measured = float(measured)
    reference = float(reference)
    tolerance_percent = float(tolerance_percent)

    abs_error = abs(measured - reference)
    rel_error = abs_error / abs(reference)
    percent_error = 100.0 * rel_error
    accepted = percent_error <= tolerance_percent
    margin = tolerance_percent - percent_error

    if accepted:
        verdict = (f"ACCEPTED: {percent_error:.2f}% error is within the "
                   f"{tolerance_percent:.2f}% tolerance (margin {margin:.2f} points)")
    else:
        verdict = (f"REJECTED: {percent_error:.2f}% error exceeds the "
                   f"{tolerance_percent:.2f}% tolerance (over by {-margin:.2f} points)")

    return {
        "measured": measured,
        "reference": reference,
        "unit": unit,
        "quantity": quantity,
        "abs_error": abs_error,
        "rel_error": rel_error,
        "percent_error": percent_error,
        "tolerance_percent": tolerance_percent,
        "accepted": accepted,
        "margin_percent": margin,
        "verdict": verdict,
        "method_limit": (
            "Relative error divides by the reference, so it is undefined at a zero "
            "reference and unstable for references near zero. The verdict judges one "
            "reading against one reference: a pass does not prove the sensor is "
            "unbiased, and the reference carries its own uncertainty."
        ),
    }
