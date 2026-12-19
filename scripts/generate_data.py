#!/usr/bin/env python3
"""Generate the monitoring series and its data card.

Run from the project root:

    python scripts/generate_data.py

Writes
    data/raw_data.csv      exactly what the logger wrote, kept before cleaning
    data/data.csv          the cleaned series the team works on (51 readings)
    DATA_CARD.md           source, units, step, date, manual edits
    outputs/generation_log.txt

The series is synthetic and reproducible: same seed, same file, byte for byte.
The model is described in smartmon/models.py.
"""

from __future__ import annotations

import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from smartmon import models as M                       # noqa: E402
from smartmon.role_a_data import clean_series, load_series, validate_dataset  # noqa: E402

SEED = 4104
NOISE_FRACTION = 0.02      # 2 % of the reading, as the brief asks
GENERATED_ON = "2026-12-19"
MISSING_AT = 105.0         # one lost packet
FAULT_AT = 120.0           # one reading with a known +4.0 % error
FAULT_FACTOR = 1.04
SENTINEL_AT = 40.0         # logger reset wrote its saturation value
SENTINEL_VALUE = 999.0
DUPLICATE_AT = 175.0       # the logger buffer wrote the same minute twice


def build_raw_rows():
    rng = random.Random(SEED)
    rows = []
    for i in range(M.N_READINGS):
        t = round(i * M.STEP_MIN, 6)
        nominal = M.nominal_temperature(t)
        note = ""

        if t == MISSING_AT:
            rows.append({"t_min": t, "temp_c": None, "reference_c": None,
                         "note": "packet lost, no reading logged"})
            continue

        if t == FAULT_AT:
            measured = round(nominal * FAULT_FACTOR, 1)
            rows.append({"t_min": t, "temp_c": measured,
                         "reference_c": round(nominal, 1),
                         "note": "calibration fault: logged +4.0% above the reference probe"})
            continue

        value = nominal + rng.gauss(0.0, NOISE_FRACTION * nominal)
        value = round(value, 1)  # the sensor reports 0.1 degC resolution

        if t == SENTINEL_AT:
            rows.append({"t_min": t, "temp_c": SENTINEL_VALUE, "reference_c": None,
                         "note": "sensor reset, saturation sentinel"})

        rows.append({"t_min": t, "temp_c": value, "reference_c": None, "note": note})

        if t == DUPLICATE_AT:
            again = round(nominal + rng.gauss(0.0, NOISE_FRACTION * nominal), 1)
            rows.append({"t_min": t, "temp_c": again, "reference_c": None,
                         "note": "duplicate write from the logger buffer"})
    return rows


def write_csv(path, rows):
    lines = ["t_min,temp_c,reference_c,note"]
    for r in rows:
        temp = "" if r["temp_c"] is None else f"{r['temp_c']:.1f}"
        ref = "" if r["reference_c"] is None else f"{r['reference_c']:.1f}"
        note = r["note"] or ""
        lines.append(f"{r['t_min']:g},{temp},{ref},{note}")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    raw_path = os.path.join(ROOT, "data", "raw_data.csv")
    clean_path = os.path.join(ROOT, "data", "data.csv")

    raw_rows = build_raw_rows()
    write_csv(raw_path, raw_rows)

    raw = load_series(raw_path)
    cleaned = clean_series(raw)
    info = validate_dataset(cleaned)

    rows = []
    for t, y, ref, note in zip(cleaned["t"], cleaned["y"], cleaned["reference"], cleaned["notes"]):
        rows.append({"t_min": t, "temp_c": y, "reference_c": ref, "note": note})
    write_csv(clean_path, rows)

    card = render_card(raw_rows, cleaned, info)
    with open(os.path.join(ROOT, "DATA_CARD.md"), "w", encoding="utf-8") as fh:
        fh.write(card)

    log = [
        f"seed = {SEED}",
        f"readings requested = {M.N_READINGS}",
        f"rows written to raw_data.csv = {len(raw_rows)}",
        f"rows kept in data.csv = {cleaned['n_kept']}",
        f"rows dropped by cleaning = {cleaned['n_dropped']}",
        f"missing readings = {len(cleaned['missing_at'])} at {cleaned['missing_at']}",
        f"step = {cleaned['step']:g} min, span = {cleaned['t'][0]:g}..{cleaned['t'][-1]:g} min",
    ]
    with open(os.path.join(ROOT, "outputs", "generation_log.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(log) + "\n")

    print("\n".join(log))


def render_card(raw_rows, cleaned, info):
    edits = "\n".join(f"{i+1}. {e}" for i, e in enumerate(cleaned["edits"]))
    return f"""# Data card - CPU temperature series

**Project** CSC4104 Numerical Methods, team project "Smart Monitoring System".
**File** `data/data.csv` (cleaned) and `data/raw_data.csv` (original, untouched).
**Generated on** {GENERATED_ON} by `scripts/generate_data.py`, seed {SEED}.

## Source

Synthetic series produced by the team's own generator, as allowed by brief
section 4 ("generation by a Python script", the script itself is part of the
submission). The generator simulates a laptop CPU temperature sensor under a
scripted three-phase workload:

| phase | minutes | load | model |
|---|---|---|---|
| 1 | 0-60 | idle warm-up | T -> 45 degC, tau = 20 min |
| 2 | 60-150 | heavy load | T -> 78 degC, tau = 25 min |
| 3 | 150-250 | load off, cooling | Newton cooling, tau = 40 min |

The nominal curve is `smartmon.models.nominal_temperature`. Noise: Gaussian,
standard deviation 2 % of the reading (brief section 4). Values are rounded to
0.1 degC, the sensor's resolution.

**This is simulated data, not a measurement of a real machine.** Any physical
claim in the report is a claim about this model. That limit is repeated in the
report's conclusion.

## Units

| column | meaning | unit |
|---|---|---|
| `t_min` | time since the start of the log | minute (min) |
| `temp_c` | CPU package temperature | degree Celsius (degC) |
| `reference_c` | independent reference probe, filled only where it exists | degree Celsius (degC) |
| `note` | logger comment, free text | - |

Derived units used later: degC/min for rate of change, degC/min^2 for the
second derivative, degC*min for the accumulated temperature (integral).

## Step and size

Fixed step **{cleaned['step']:g} min**, span **{cleaned['t'][0]:g} to {cleaned['t'][-1]:g} min**,
**{info['n_points']} readings** (brief requires 40 to 60). The step is verified in
code by `clean_series` and `validate_dataset`; a broken step raises.

## Cleaning log (every manual edit on the values)

`raw_data.csv` holds {len(raw_rows)} rows; `data.csv` holds {cleaned['n_kept']}. Rules: R1 range filter,
R2 duplicate timestamps keep the first row, R3 sort then verify the step, R4 an
empty cell stays empty.

{edits}

## Known-error reading

`t = {FAULT_AT:g} min`: the logger recorded a value 4.0 % above the reference probe
(`temp_c` = {1.04:.2f} x nominal, `reference_c` = nominal). Rounded to the sensor's
0.1 degC the stored pair is 77.9 and 74.9, which is 4.01 % in `error_report`. This is the reading role A
uses to test `error_report` against a 5 % tolerance, and it is the team test
case 1 of brief section 7. The row is kept in `data.csv`: deleting an inconvenient
reading is exactly what the brief forbids.

## Missing reading

`t = {MISSING_AT:g} min` has no value. It is filled once, by linear interpolation
(role B), and every number produced from the filled series says so. The fill is
reported in `main.py` output and in the report.

## AI assistance

The generator, the modules, the tests, the README and the report draft were
written with AI assistance (the assistant used by the team), as the brief
allows. Section 9 of the report lists exactly which parts and what each member
still has to explain in their own words.
"""


if __name__ == "__main__":
    main()
