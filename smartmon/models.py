"""The physical model behind the monitoring series.

One story for the whole team: a laptop CPU temperature sensor, sampled every
5 minutes for 250 minutes under a scripted three-phase workload.

    phase 1   0 ..  60 min   idle warm-up       T -> 45 degC, tau = 20 min
    phase 2  60 .. 150 min   heavy load         T -> 78 degC, tau = 25 min
    phase 3 150 .. 250 min   load off, cooling  T -> ambient, tau = 40 min

The curve is analytic on purpose. Every numeric result in the project can be
compared with a truth value, which is what the brief asks for: no number
without its error, and no number without its method limits.

Units: t in minutes (min), temperature in degrees Celsius (degC).
"""

from __future__ import annotations

import math

# --- physical constants of the scripted experiment -------------------------

T_ENV = 25.0          # room / ambient temperature, degC
T_IDLE_INF = 45.0     # plateau of phase 1, degC
TAU_LOAD = 20.0       # time constant of phase 1, min
T_LOAD_INF = 78.0     # plateau of phase 2, degC
TAU_RISE = 25.0       # time constant of phase 2, min
TAU_COOL = 40.0       # time constant of phase 3, min

PHASE1_END = 60.0     # min
PHASE2_END = 150.0    # min
T_END = 250.0         # min
STEP_MIN = 5.0        # sampling step, min
N_READINGS = 51       # 0 .. 250 min inclusive, fixed step

THERMAL_LIMIT = 75.0  # vendor thermal limit, degC  (the decision threshold)
SAFE_TEMP = 60.0      # temperature considered safe to handle, degC
COOLING_K = 1.0 / TAU_COOL  # cooling rate constant, 1/min


def nominal_temperature(t):
    """Noise-free temperature of the scripted workload at time ``t`` (min)."""
    t = float(t)
    if not math.isfinite(t):
        raise ValueError(f"time must be finite, got {t!r}")
    if t < 0.0:
        raise ValueError(f"time must be non-negative, got {t}")
    if t <= PHASE1_END:
        a = T_IDLE_INF - T_ENV
        return T_ENV + a * (1.0 - math.exp(-t / TAU_LOAD))
    if t <= PHASE2_END:
        t60 = nominal_temperature(PHASE1_END)
        b = T_LOAD_INF - t60
        return t60 + b * (1.0 - math.exp(-(t - PHASE1_END) / TAU_RISE))
    t150 = nominal_temperature(PHASE2_END)
    return T_ENV + (t150 - T_ENV) * math.exp(-(t - PHASE2_END) / TAU_COOL)


def nominal_derivative(t):
    """Exact derivative dT/dt of :func:`nominal_temperature`, degC per min."""
    t = float(t)
    if not math.isfinite(t):
        raise ValueError(f"time must be finite, got {t!r}")
    if t < 0.0:
        raise ValueError(f"time must be non-negative, got {t}")
    if t <= PHASE1_END:
        a = T_IDLE_INF - T_ENV
        return (a / TAU_LOAD) * math.exp(-t / TAU_LOAD)
    if t <= PHASE2_END:
        t60 = nominal_temperature(PHASE1_END)
        b = T_LOAD_INF - t60
        return (b / TAU_RISE) * math.exp(-(t - PHASE1_END) / TAU_RISE)
    t150 = nominal_temperature(PHASE2_END)
    return -((t150 - T_ENV) / TAU_COOL) * math.exp(-(t - PHASE2_END) / TAU_COOL)


# --- exact integral of the model ------------------------------------------
# Antiderivatives of the three segments. Each one is written in the local time
# variable of its segment so the constants of integration never matter.

def _f1(t):
    a = T_IDLE_INF - T_ENV
    return T_ENV * t + a * t + a * TAU_LOAD * math.exp(-t / TAU_LOAD)


def _f2(t):
    t60 = nominal_temperature(PHASE1_END)
    b = T_LOAD_INF - t60
    u = t - PHASE1_END
    return t60 * t + b * u + b * TAU_RISE * math.exp(-u / TAU_RISE)


def _f3(t):
    t150 = nominal_temperature(PHASE2_END)
    c = t150 - T_ENV
    u = t - PHASE2_END
    return T_ENV * t - c * TAU_COOL * math.exp(-u / TAU_COOL)


def exact_integral(t0, t1):
    """Exact integral of the nominal temperature over ``[t0, t1]``.

    Returns degree-minutes (degC * min), the same unit as trapz/simpson.
    """
    t0 = float(t0)
    t1 = float(t1)
    if not (math.isfinite(t0) and math.isfinite(t1)):
        raise ValueError("integration limits must be finite")
    if t1 <= t0:
        raise ValueError(f"t1 must be greater than t0, got t0={t0}, t1={t1}")
    if t0 < 0.0:
        raise ValueError(f"t0 must be non-negative, got {t0}")

    total = 0.0
    lo, hi = t0, min(t1, PHASE1_END)
    if hi > lo:
        total += _f1(hi) - _f1(lo)
    lo, hi = max(t0, PHASE1_END), min(t1, PHASE2_END)
    if hi > lo:
        total += _f2(hi) - _f2(lo)
    lo, hi = max(t0, PHASE2_END), t1
    if hi > lo:
        total += _f3(hi) - _f3(lo)
    return total


# --- the cooling law used by role G ---------------------------------------

def cooling_rhs(t, temp, k, t_env=T_ENV):
    """Right-hand side of Newton's law of cooling: dT/dt = -k (T - T_env)."""
    return -k * (temp - t_env)


def cooling_exact(t, t0, temp0, k, t_env=T_ENV):
    """Exact solution of the cooling law with ``T(t0) = temp0``."""
    t = float(t)
    if t < t0:
        raise ValueError(f"t={t} is before the initial time t0={t0}")
    return t_env + (temp0 - t_env) * math.exp(-k * (t - t0))
