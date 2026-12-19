# Data card - CPU temperature series

**Project** CSC4104 Numerical Methods, team project "Smart Monitoring System".
**File** `data/data.csv` (cleaned) and `data/raw_data.csv` (original, untouched).
**Generated on** 2026-12-19 by `scripts/generate_data.py`, seed 4104.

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

Fixed step **5 min**, span **0 to 250 min**,
**51 readings** (brief requires 40 to 60). The step is verified in
code by `clean_series` and `validate_dataset`; a broken step raises.

## Cleaning log (every manual edit on the values)

`raw_data.csv` holds 53 rows; `data.csv` holds 51. Rules: R1 range filter,
R2 duplicate timestamps keep the first row, R3 sort then verify the step, R4 an
empty cell stays empty.

1. t=40 min: value 999 degC is outside the sensor range [0, 120] - row dropped (sentinel)
2. t=175 min: duplicate timestamp - later row dropped (value 54.6)
3. t=105 min: no reading was logged - kept as missing (filled later by linear interpolation, see role B)

## Known-error reading

`t = 120 min`: the logger recorded a value 4.0 % above the reference probe
(`temp_c` = 1.04 x nominal, `reference_c` = nominal). Rounded to the sensor's
0.1 degC the stored pair is 77.9 and 74.9, which is 4.01 % in `error_report`. This is the reading role A
uses to test `error_report` against a 5 % tolerance, and it is the team test
case 1 of brief section 7. The row is kept in `data.csv`: deleting an inconvenient
reading is exactly what the brief forbids.

## Missing reading

`t = 105 min` has no value. It is filled once, by linear interpolation
(role B), and every number produced from the filled series says so. The fill is
reported in `main.py` output and in the report.

## AI assistance

The generator, the modules, the tests, the README and the report draft were
written with AI assistance (the assistant used by the team), as the brief
allows. Section 9 of the report lists exactly which parts and what each member
still has to explain in their own words.
