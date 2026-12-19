#!/usr/bin/env python3
"""main.py - role H: one series, seven loops, one decision.

    python main.py            run everything, print every number with its error,
                              its iteration count or its method limits, and save
                              the figures and outputs/results.json

Every loop prints the same three things, as the brief demands:
    the number  |  its error  |  the method limit or iteration count.
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from smartmon import models as M
from smartmon.role_a_data import (clean_series, complete_series, error_report,
                                  load_series, validate_dataset)
from smartmon.role_b_interpolation import interpolate
from smartmon.role_c_fit import fit_line, plot_fit
from smartmon.role_d_roots import bisection, find_brackets, newton
from smartmon.role_e_differences import (backward_diff, central_diff, forward_diff,
                                         h_study, second_derivative)
from smartmon.role_f_integration import simpson, to_degree_hours, trapz
from smartmon.role_g_ode import (estimate_cooling_k, path_error, solve_euler,
                                 solve_rk4)
from smartmon.models import cooling_exact, cooling_rhs

DATA = os.path.join(ROOT, "data", "data.csv")
RAW = os.path.join(ROOT, "data", "raw_data.csv")
FIG = os.path.join(ROOT, "figures")
OUT = os.path.join(ROOT, "outputs")

LIMIT = M.THERMAL_LIMIT
LOAD_WINDOW = (M.PHASE1_END, M.PHASE2_END)


_VERBOSE = True          # run_pipeline(verbose=False) turns the printing off


def rule(char="-", width=78):
    if _VERBOSE:
        print(char * width)


def head(tag, title):
    if not _VERBOSE:
        return
    print()
    rule("=")
    print(f" {tag}  {title}")
    rule("=")


def limits(text, width=76):
    if not _VERBOSE:
        return
    words, line = text.split(), ""
    for w in words:
        if len(line) + len(w) + 1 > width:
            print(f"    limits: {line}")
            line = w
        else:
            line = f"{line} {w}".strip()
    if line:
        print(f"    limits: {line}")


def run_pipeline(verbose=True, make_figures=True):
    global _VERBOSE
    _VERBOSE = verbose
    say = print if verbose else (lambda *a, **k: None)
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    results = {}

    # ---------------------------------------------------------------- role A
    head("A", "Is the reading trustworthy?  error_report  (lecture 1)")
    raw = load_series(RAW)
    series = clean_series(raw, source_path=DATA)
    info = validate_dataset(series)
    say(f"raw file      : {raw['path']}  ({len(raw['t'])} rows as logged)")
    say(f"cleaned file  : {series['path']}  ({series['n_kept']} rows kept, "
        f"{series['n_dropped']} dropped)")
    say(f"step          : {series['step']:g} min, span {series['t'][0]:g} to "
        f"{series['t'][-1]:g} min, {info['n_points']} readings")
    say(f"missing       : {info['missing']} min")
    for e in series["edits"]:
        say(f"  edit: {e}")

    fault_i = next(i for i, n in enumerate(series["notes"]) if "calibration fault" in n)
    measured, reference = series["y"][fault_i], series["reference"][fault_i]
    rep = error_report(measured, reference, tolerance_percent=5.0)
    rep_strict = error_report(measured, reference, tolerance_percent=3.0)
    say("")
    say(f"reading at t={series['t'][fault_i]:g} min : {measured:.1f} degC, "
        f"reference probe {reference:.1f} degC")
    say(f"  absolute error : {rep['abs_error']:.2f} degC")
    say(f"  relative error : {rep['rel_error']:.4f}")
    say(f"  percentage     : {rep['percent_error']:.2f} %")
    say(f"  tolerance 5 %  : {rep['verdict']}")
    say(f"  tolerance 3 %  : {rep_strict['verdict']}")
    limits(rep["method_limit"])

    rep_normal = error_report(series["y"][0], M.nominal_temperature(series["t"][0]), 5.0)
    say(f"  control, t={series['t'][0]:g} min: {rep_normal['percent_error']:.2f} % -> "
        f"{'accepted' if rep_normal['accepted'] else 'rejected'}")
    results["A"] = {"measured": measured, "reference": reference,
                    "percent_error": rep["percent_error"], "accepted": rep["accepted"],
                    "percent_error_at_3pct_tolerance": rep_strict["percent_error"],
                    "accepted_at_3pct": rep_strict["accepted"]}

    # ---------------------------------------------------------------- role B
    head("B", "What is the missing value?  interpolate  (lecture 3)")
    t_valid = [t for t, v in zip(series["t"], series["y"]) if v is not None]
    y_valid = [v for v in series["y"] if v is not None]
    gap_t = info["missing"][0]
    inside = interpolate(t_valid, y_valid, gap_t)
    outside = interpolate(t_valid, y_valid, 270.0)
    truth_in = M.nominal_temperature(gap_t)
    truth_out = M.nominal_temperature(270.0)

    say(f"inside the range   t={gap_t:g} min : {inside['estimate']:.3f} degC   "
        f"({inside['mode']}, between {inside['bracket'][0]:g} and {inside['bracket'][1]:g})")
    say(f"  error vs model   : {inside['estimate'] - truth_in:+.3f} degC "
        f"({100 * abs(inside['estimate'] - truth_in) / truth_in:.2f} %)")
    say(f"outside the range  t=270 min : {outside['estimate']:.3f} degC   "
        f"({outside['mode']}, past the last node {t_valid[-1]:g})")
    say(f"  error vs model   : {outside['estimate'] - truth_out:+.3f} degC "
        f"({100 * abs(outside['estimate'] - truth_out) / truth_out:.2f} %)")
    say(f"  the difference   : inside, the answer is squeezed between two real readings "
        f"({inside['bracket_width']:g} min apart); outside, one segment is extended "
        f"{outside['distance_to_nearest_node']:g} min past the data and nothing holds it")
    limits(inside["method_limit"])
    limits(outside["method_limit"])

    fill = {gap_t: inside["estimate"]}
    t_fill, y_fill, filled = complete_series(series, fill)
    say(f"  filled series    : {len(filled)} point(s) filled at t={filled} - this is a "
        f"manual edit on the values, recorded on the data card")
    results["B"] = {"gap_t": gap_t, "inside": inside["estimate"], "inside_error": inside["estimate"] - truth_in,
                    "outside_t": 270.0, "outside": outside["estimate"],
                    "outside_error": outside["estimate"] - truth_out}

    # ---------------------------------------------------------------- role C
    head("C", "What is the trend despite the noise?  fit_line  (lecture 4)")
    fit_all = fit_line(t_fill, y_fill)
    mask = [(LOAD_WINDOW[0] <= t <= LOAD_WINDOW[1]) for t in t_fill]
    t_load = [t for t, m in zip(t_fill, mask) if m]
    y_load = [y for y, m in zip(y_fill, mask) if m]
    fit_load = fit_line(t_load, y_load)
    truth_slope = ((M.nominal_temperature(LOAD_WINDOW[1]) - M.nominal_temperature(LOAD_WINDOW[0]))
                   / (LOAD_WINDOW[1] - LOAD_WINDOW[0]))

    say(f"whole series 0..250 min : y = {fit_all['a']:+.4f} t {fit_all['b']:+.2f}, "
        f"R^2 = {fit_all['r2']:.4f}, SSE = {fit_all['sse']:.2f} degC^2")
    say(f"  slope         : {fit_all['a']:+.4f} degC/min ({fit_all['a'] * 60:+.2f} degC/h), "
        f"+- {fit_all['se_slope']:.4f}")
    say(f"  reading       : {fit_all['interpretation']}")
    say(f"  why it is bad : a rise and a fall in one window average out; the line says "
        f"'almost flat' while the machine went 25 -> 77 -> 29 degC")
    say("")
    say(f"load window 60..150 min : y = {fit_load['a']:+.4f} t {fit_load['b']:+.2f}, "
        f"R^2 = {fit_load['r2']:.4f}, SSE = {fit_load['sse']:.2f} degC^2")
    say(f"  slope         : {fit_load['a']:+.4f} degC/min ({fit_load['a'] * 60:+.2f} degC/h), "
        f"+- {fit_load['se_slope']:.4f}")
    say(f"  model slope   : {truth_slope:+.4f} degC/min (exact, same window)")
    say(f"  slope error   : {fit_load['a'] - truth_slope:+.4f} degC/min "
        f"({100 * abs(fit_load['a'] - truth_slope) / truth_slope:.1f} %)")
    say(f"  reading       : {fit_load['interpretation']}")
    limits(fit_load["method_limit"])
    results["C"] = {"all": {"a": fit_all["a"], "b": fit_all["b"], "r2": fit_all["r2"], "sse": fit_all["sse"]},
                    "load": {"a": fit_load["a"], "b": fit_load["b"], "r2": fit_load["r2"],
                             "sse": fit_load["sse"], "se_slope": fit_load["se_slope"]},
                    "truth_slope": truth_slope}

    if make_figures:
        plot_fit(t_fill, y_fill, fit_all, os.path.join(FIG, "c1_fit_whole_series.png"),
                 title="Least squares line over the whole series")
        plot_fit(t_load, y_load, fit_load, os.path.join(FIG, "c2_fit_load_window.png"),
                 title="Least squares line over the load window")

    # ---------------------------------------------------------------- role D
    head("D", "At what moment does the system reach the limit?  bisection / newton  (lecture 5)")
    truth_root = bisection(lambda t: M.nominal_temperature(t) - LIMIT, LOAD_WINDOW[0],
                           LOAD_WINDOW[1], tol=1e-9, max_iter=200)
    say(f"truth (model, same bracket): the curve crosses {LIMIT:g} degC at "
        f"t = {truth_root['root']:.3f} min ({truth_root['iterations']} halvings to 1e-9 min)")
    say("")
    say("A root needs a continuous model of the trend, so a quadratic is fitted by least")
    say("squares on two windows. The fit is local: it claims nothing outside its window.")

    decision_models = [
        ("load window 60..150 min", LOAD_WINDOW[0], LOAD_WINDOW[1]),
        ("final hour 90..150 min", 90.0, LOAD_WINDOW[1]),
    ]
    model_rows = []
    for label, lo_w, hi_w in decision_models:
        sel = [(t, y) for t, y in zip(t_fill, y_fill) if lo_w <= t <= hi_w]
        tl = [t for t, _ in sel]
        yl = [y for _, y in sel]
        quad = np.polyfit(np.asarray(tl), np.asarray(yl), 2)  # least squares, allowed
        a2, b1, c0 = float(quad[0]), float(quad[1]), float(quad[2])

        def f_limit(t, a2=a2, b1=b1, c0=c0):
            return a2 * t * t + b1 * t + c0 - LIMIT

        def df_limit(t, a2=a2, b1=b1):
            return 2.0 * a2 * t + b1

        brackets = find_brackets(f_limit, lo_w, hi_w, n=400)
        say("")
        say(f"{label}: T(t) = {a2:+.5f} t^2 {b1:+.5f} t {c0:+.2f} degC from {len(tl)} readings, "
            f"{len(brackets)} sign change(s) of f(t) = T(t) - {LIMIT:g}")
        if not brackets:
            say("  no crossing inside this window")
            continue
        lo, hi = brackets[0]
        bis = bisection(f_limit, lo, hi, tol=1e-6, max_iter=200)
        start_x = 0.5 * (lo + hi)
        new = newton(f_limit, df_limit, start_x, tol=1e-6, max_iter=200)
        say(f"  bracket [{lo:.3f}, {hi:.3f}] min")
        say(f"  bisection : t = {bis['root']:.6f} min  |f| = {bis['residual']:.3e} degC  "
            f"{bis['iterations']} iterations, bracket width <= {bis['tol']:.0e} min")
        say(f"  newton    : t = {new['root']:.6f} min  |f| = {new['residual']:.3e} degC  "
            f"{new['iterations']} iterations from t = {start_x:.1f} min")
        say(f"  agreement : {abs(bis['root'] - new['root']):.1e} min between the two methods, "
            f"both {bis['root'] - truth_root['root']:+.2f} min from the truth")
        model_rows.append({"label": label, "a": a2, "b": b1, "c": c0, "lo": lo, "hi": hi,
                           "bisection": bis["root"], "newton": new["root"],
                           "bisection_iter": bis["iterations"], "newton_iter": new["iterations"],
                           "residual": bis["residual"], "error": bis["root"] - truth_root["root"],
                           "bisection_limit": bis["method_limit"], "newton_limit": new["method_limit"]})

    if not model_rows:
        raise RuntimeError("neither local model reaches the thermal limit inside its window")
    best = model_rows[-1]
    spread = abs(model_rows[0]["bisection"] - best["bisection"])
    say("")
    say(f"decision : the trend reaches the {LIMIT:g} degC limit at t = {best['bisection']:.1f} min "
        f"(final-hour model: bisection {best['bisection_iter']} iterations, "
        f"Newton {best['newton_iter']})")
    say(f"error    : {best['error']:+.2f} min against the model truth. The solvers agree to "
        f"{abs(best['bisection'] - best['newton']):.1e} min, the two models disagree by "
        f"{spread:.1f} min - the model, not the solver, is the weak link")
    limits(best["bisection_limit"])
    limits(best["newton_limit"])
    results["D"] = {"limit": LIMIT,
                    "truth_root": truth_root["root"],
                    "models": [{"label": r["label"], "a": r["a"], "b": r["b"], "c": r["c"],
                                "bisection": r["bisection"], "newton": r["newton"],
                                "bisection_iter": r["bisection_iter"],
                                "newton_iter": r["newton_iter"],
                                "residual": r["residual"], "error_min": r["error"]}
                               for r in model_rows],
                    "decision_min": best["bisection"],
                    "decision_error_min": best["error"],
                    "model_spread_min": spread}

    if make_figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        tt = np.linspace(LOAD_WINDOW[0], LOAD_WINDOW[1], 300)
        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
        ax.plot(t_load, y_load, "o", ms=4, color="#1f4e79", label="readings (load window)")
        for r, colour in zip(model_rows, ("#c00000", "#2e7d32")):
            ax.plot(tt, r["a"] * tt * tt + r["b"] * tt + r["c"], "-", lw=1.5, color=colour,
                    label=f"quadratic on {r['label']}")
            ax.plot([r["bisection"]], [LIMIT], "*", ms=12, color=colour,
                    label=f"crossing {r['bisection']:.2f} min")
        ax.axhline(LIMIT, ls="--", color="#555555", lw=1, label=f"limit {LIMIT:g} degC")
        ax.axvline(truth_root["root"], ls=":", color="k", lw=1,
                   label=f"model truth {truth_root['root']:.2f} min")
        ax.set_xlabel("time (min)")
        ax.set_ylabel("temperature (degC)")
        ax.set_title("Role D: the crossing, and how far the model choice moves it", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "d1_limit_crossing.png"))
        plt.close(fig)

    # ---------------------------------------------------------------- role E
    head("E", "How fast is it changing now?  finite differences  (lecture 6)")
    fwd = forward_diff(t_fill, y_fill)
    bwd = backward_diff(t_fill, y_fill)
    cen = central_diff(t_fill, y_fill)
    sec = second_derivative(t_fill, y_fill)
    say(f"step h = {cen['h']:g} min, {len(t_fill)} points; forward/backward are {fwd['order']}, "
        f"central and second difference are {cen['order']}")
    say("")
    say(" t (min)   T (degC)   forward    backward   central    second     exact dT/dt   error")
    checkpoints = [60, 90, 120, 150, 180, 210]
    idx = {t: i for i, t in enumerate(t_fill)}
    errs = []
    for t in checkpoints:
        i = idx[float(t)]
        exact = M.nominal_derivative(float(t))
        c = cen["values"][i]
        if c is None:
            continue
        errs.append(abs(c - exact))
        say(f" {t:6.0f}   {y_fill[i]:8.2f}   {fwd['values'][i]:8.4f}   {bwd['values'][i]:8.4f}   "
            f"{c:8.4f}   {sec['values'][i]:9.5f}   {exact:11.4f}   {c - exact:+.4f}")
    say(f"mean |central - exact| over the checkpoints: {sum(errs) / len(errs):.4f} degC/min")
    say("  note: the readings carry 2 % noise and the difference quotient divides by h = 5 min, "
        "so a 1.4 degC wobble becomes a 0.28 degC/min wobble in the derivative")
    say("  note: at 60 and 150 min the load switches on and off, so the true slope jumps. The")
    say("  central difference straddles that corner and reports the average of the two slopes,")
    say("  which is why those two rows look worse than the rest")
    limits(cen["method_limit"])

    say("")
    say("h study at t = 90 min on the noise-free model curve (truncation vs rounding):")
    say("   h (min)      forward       central       exact      err forward   err central   regime")
    rows = h_study(M.nominal_temperature, M.nominal_derivative, 90.0, [0.1, 1e-4, 1e-8])
    for r in rows:
        say(f"   {r['h']:<10.0e} {r['forward']:12.8f}  {r['central']:12.8f}  {r['exact']:10.6f}  "
            f"{r['err_forward']:11.3e}  {r['err_central']:11.3e}   {r['regime']}")
    say("  reading: forward error falls like h until h ~ 1e-8 min, where the numerator "
        "subtracts two nearly equal numbers and rounding wins; central falls like h^2 and "
        "hits the same floor later")
    results["E"] = {"h": cen["h"], "checkpoints": {str(t): {"central": cen["values"][idx[float(t)]],
                                                            "exact": M.nominal_derivative(float(t))}
                                                   for t in checkpoints if cen["values"][idx[float(t)]] is not None},
                    "mean_abs_error": sum(errs) / len(errs),
                    "h_study": [{"h": r["h"], "err_forward": r["err_forward"],
                                 "err_central": r["err_central"], "regime": r["regime"]} for r in rows]}

    if make_figures:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
        ax.plot(t_fill, y_fill, "o-", ms=3, lw=0.8, color="#1f4e79", label="temperature")
        ax2 = ax.twinx()
        ax2.plot(t_fill[1:-1], cen["values"][1:-1], "-", lw=1.2, color="#c00000",
                 label="central difference")
        ax.set_xlabel("time (min)")
        ax.set_ylabel("temperature (degC)")
        ax2.set_ylabel("dT/dt (degC/min)")
        ax.set_title("Role E: the rate of change, and how noisy a derivative of noisy data is",
                     fontsize=10)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "e1_rate_of_change.png"))
        plt.close(fig)

    # ---------------------------------------------------------------- role F
    head("F", "How much did it accumulate?  trapz / simpson  (lecture 7)")
    tr_full = trapz(t_fill, y_fill)
    si_full = simpson(t_fill, y_fill)
    exact_full = M.exact_integral(t_fill[0], t_fill[-1])
    tr_load = trapz(t_load, y_load)
    si_load = simpson(t_load, y_load)
    exact_load = M.exact_integral(LOAD_WINDOW[0], LOAD_WINDOW[1])

    say(f"whole span 0..250 min ({tr_full['n_intervals']} intervals of {tr_full['h']:g} min):")
    say(f"  trapezoid : {tr_full['value']:.2f} degC*min = {to_degree_hours(tr_full['value']):.3f} degC*h"
        f"   error {tr_full['value'] - exact_full:+.2f} degC*min "
        f"({100 * abs(tr_full['value'] - exact_full) / exact_full:.3f} %)")
    say(f"  simpson   : {si_full['value']:.2f} degC*min = {to_degree_hours(si_full['value']):.3f} degC*h"
        f"   error {si_full['value'] - exact_full:+.2f} degC*min "
        f"({100 * abs(si_full['value'] - exact_full) / exact_full:.3f} %)")
    say(f"  exact     : {exact_full:.2f} degC*min = {to_degree_hours(exact_full):.3f} degC*h "
        f"(analytic integral of the model)")
    say("")
    say(f"load window 60..150 min ({tr_load['n_intervals']} intervals):")
    say(f"  trapezoid : {tr_load['value']:.2f} degC*min   error {tr_load['value'] - exact_load:+.2f} "
        f"({100 * abs(tr_load['value'] - exact_load) / exact_load:.3f} %)")
    say(f"  simpson   : {si_load['value']:.2f} degC*min   error {si_load['value'] - exact_load:+.2f} "
        f"({100 * abs(si_load['value'] - exact_load) / exact_load:.3f} %)")
    say(f"  exact     : {exact_load:.2f} degC*min")

    y_nom = [M.nominal_temperature(t) for t in t_fill]
    tr_nom = trapz(t_fill, y_nom)
    si_nom = simpson(t_fill, y_nom)
    say("")
    say("same grid on the noise-free model curve, to see the order of each rule:")
    say(f"  trapezoid error {tr_nom['value'] - exact_full:+.3f} degC*min, "
        f"simpson error {si_nom['value'] - exact_full:+.3f} degC*min "
        f"(ratio {abs((tr_nom['value'] - exact_full) / (si_nom['value'] - exact_full)):.0f}x)")
    say(f"  on the noisy series the two errors are {tr_full['value'] - exact_full:+.2f} and "
        f"{si_full['value'] - exact_full:+.2f} degC*min, so here Simpson is the worse of the two.")
    say("  That is not a bug: Simpson weights an odd node with 4h/3 = 6.67 min and a trapezoid")
    say("  panel with h = 5 min, so the calibration fault at 120 min (an odd node, +3 degC) costs")
    say("  Simpson about a third more than trapz. On smooth data the order wins; on data with one")
    say("  bad reading the more accurate rule is also the more exposed one")
    limits(si_full["method_limit"])
    results["F"] = {"full": {"trapz": tr_full["value"], "simpson": si_full["value"], "exact": exact_full,
                             "trapz_error": tr_full["value"] - exact_full,
                             "simpson_error": si_full["value"] - exact_full},
                    "load": {"trapz": tr_load["value"], "simpson": si_load["value"], "exact": exact_load},
                    "clean_model": {"trapz_error": tr_nom["value"] - exact_full,
                                    "simpson_error": si_nom["value"] - exact_full}}

    # ---------------------------------------------------------------- role G
    head("G", "How will it change next?  solve_euler / solve_rk4  (lecture 8)")
    k_fit = estimate_cooling_k(t_valid, y_valid, t_env=M.T_ENV, margin=8.0,
                              window=(M.PHASE2_END, M.T_END))
    k = k_fit["k"]
    t0 = M.PHASE2_END
    T0 = y_fill[idx[t0]]          # the measured state at switch-off, not a fitted one
    T0_fit = M.T_ENV + math.exp(k_fit["intercept"] - k * t0)
    say(f"cooling constant from the data : k = {k:.5f} 1/min (tau = {1 / k:.1f} min), "
        f"{k_fit['n_points']} points, R^2 = {k_fit['r2']:.4f}")
    say(f"  model value                  : k = {M.COOLING_K:.5f} 1/min, so the fit is "
        f"{100 * (k - M.COOLING_K) / M.COOLING_K:+.1f} %")
    say(f"initial condition              : T({t0:g}) = {T0:.1f} degC, the measured state at "
        f"switch-off (the same log-linear fit would place it at {T0_fit:.1f} degC, "
        f"{T0 - T0_fit:+.1f} degC lower)")

    rhs = lambda t, T: cooling_rhs(t, T, k)
    exact = lambda t: cooling_exact(t, t0, T0, k)
    t_end = t0 + 60.0
    paths = {}
    say("")
    say("  h (min)   method    steps    T(210) degC   max |error| degC   final |error| degC")
    for h in (0.5, 0.1):
        e = solve_euler(rhs, t0, T0, t_end, h)
        r = solve_rk4(rhs, t0, T0, t_end, h)
        ee = path_error(e, exact)
        er = path_error(r, exact)
        paths[h] = {"euler": e, "rk4": r, "euler_err": ee, "rk4_err": er}
        say(f"  {h:5.2f}   Euler    {e['n_steps']:5d}    {e['final']:9.3f}     "
            f"{ee['max_error']:12.3e}      {ee['final_error']:12.3e}")
        say(f"  {h:5.2f}   RK4      {r['n_steps']:5d}    {r['final']:9.3f}     "
            f"{er['max_error']:12.3e}      {er['final_error']:12.3e}")
    say("")
    e5, e1 = paths[0.5]["euler_err"]["max_error"], paths[0.1]["euler_err"]["max_error"]
    r5, r1 = paths[0.5]["rk4_err"]["max_error"], paths[0.1]["rk4_err"]["max_error"]
    say(f"  cutting h from 0.5 to 0.1 min: the Euler error falls {e5 / e1:.1f}x (first order "
        f"predicts 5), the RK4 error falls {r5 / r1:.0f}x (fourth order predicts 625)")
    say(f"  RK4 at h = 0.1 is already down at {r1:.0e} degC, near the rounding floor of double "
        f"precision: at these steps it is not the truncation that limits it any more")
    say(f"  exact T(210) = {exact(t_end):.4f} degC")
    limits(paths[0.5]["euler"]["method_limit"])
    limits(paths[0.5]["rk4"]["method_limit"])

    obs = [(t, y) for t, y in zip(t_fill, y_fill) if t0 <= t <= t_end]
    model_dev = sum(abs(y - exact(t)) for t, y in obs) / len(obs)
    say("")
    say(f"model against the readings: RK4 follows the exact solution to "
        f"{paths[0.1]['rk4_err']['max_error']:.0e} degC, but that solution sits {model_dev:.2f} degC "
        f"from the logged readings on average, most of it inherited from the initial condition, "
        f"which sits {T0 - T0_fit:+.1f} degC above where the fit would put it")
    say("  the integrator's error is not the model's error: an accurate solution of a rough")
    say("  model is still a rough answer")

    forecast = t0 + math.log((T0 - M.T_ENV) / (M.SAFE_TEMP - M.T_ENV)) / k
    forecast_true = t0 + math.log((T0 - M.T_ENV) / (M.SAFE_TEMP - M.T_ENV)) / M.COOLING_K
    say("")
    say(f"forecast from the fitted k      : T falls back to {M.SAFE_TEMP:g} degC at "
        f"t = {forecast:.1f} min, that is {forecast - t0:.1f} min after the load was switched off")
    say(f"same forecast with the model k  : t = {forecast_true:.1f} min "
        f"(difference {forecast - forecast_true:+.1f} min)")
    say("  the gap between those two numbers is the honest error bar on the forecast: k is "
        "fitted from 16 noisy points")
    results["G"] = {"k": k, "k_model": M.COOLING_K, "T0": T0, "t0": t0,
                    "paths": {str(h): {"euler_max_error": paths[h]["euler_err"]["max_error"],
                                       "rk4_max_error": paths[h]["rk4_err"]["max_error"],
                                       "euler_steps": paths[h]["euler"]["n_steps"],
                                       "rk4_steps": paths[h]["rk4"]["n_steps"],
                                       "final": paths[h]["rk4"]["final"]} for h in paths},
                    "forecast_safe_time": forecast, "forecast_model_time": forecast_true}

    if make_figures:
        import matplotlib.pyplot as plt
        dense_t = np.linspace(t0, t_end, 300)
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.9), dpi=150)

        ax.plot(dense_t, [exact(t) for t in dense_t], "-", lw=2.2, color="#1f4e79",
                label="exact solution")
        for h, style in ((0.5, "--"), (0.1, ":")):
            ax.plot(paths[h]["euler"]["t"], paths[h]["euler"]["T"], style, lw=1.3,
                    color="#c00000" if h == 0.5 else "#e08a00", label=f"Euler h = {h}")
        ax.plot(paths[0.5]["rk4"]["t"][::20], paths[0.5]["rk4"]["T"][::20], "o", ms=4,
                color="#2e7d32", label="RK4 h = 0.5 (every 10 min)")
        ax.set_xlabel("time (min)")
        ax.set_ylabel("temperature (degC)")
        ax.set_title("cooling phase: the paths", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5)

        for h, style in ((0.5, "--"), (0.1, ":")):
            for name, colour in (("euler", "#c00000"), ("rk4", "#2e7d32")):
                path = paths[h][name]
                errs = [max(abs(T - exact(t)), 1e-16) for t, T in zip(path["t"], path["T"])]
                ax2.semilogy(path["t"], errs, style, lw=1.3, color=colour,
                             label=f"{name.upper()} h = {h}")
        ax2.set_xlabel("time (min)")
        ax2.set_ylabel("|error| vs exact (degC)")
        ax2.set_title("the same runs, error on a log scale", fontsize=10)
        ax2.grid(alpha=0.3, which="both")
        ax2.legend(fontsize=7.5)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "g1_cooling_paths.png"))
        plt.close(fig)

    # ---------------------------------------------------------------- summary
    head("H", "The decision, with its evidence")
    say(f"1. trust     : the {series['t'][fault_i]:g} min reading is {rep['percent_error']:.2f} % off "
        f"the reference probe -> {'accepted' if rep['accepted'] else 'rejected'} at 5 % tolerance, "
        f"{'rejected' if not rep_strict['accepted'] else 'accepted'} at 3 %")
    say(f"2. gap       : the missing {gap_t:g} min reading is {inside['estimate']:.2f} degC "
        f"({inside['mode']}), good to a few tenths of a degree")
    say(f"3. trend     : inside the load window the temperature climbs "
        f"{fit_load['a'] * 60:+.1f} degC/h (+- {fit_load['se_slope'] * 60:.1f})")
    say(f"4. decision  : the trend reaches the {LIMIT:g} degC limit at t = {best['bisection']:.1f} min "
        f"(bisection {best['bisection_iter']} iterations, Newton {best['newton_iter']}; the two "
        f"solve to {abs(best['bisection'] - best['newton']):.1e} min, and the model choice moves "
        f"it by {spread:.1f} min)")
    say(f"5. rate      : at t = 90 min the temperature rises {cen['values'][idx[90.0]]:.2f} degC/min")
    say(f"6. total     : the machine carried {si_full['value']:.0f} degC*min "
        f"({to_degree_hours(si_full['value']):.1f} degC*h) of accumulated temperature")
    say(f"7. forecast  : after the load stops it is back under {M.SAFE_TEMP:g} degC at "
        f"t = {forecast:.0f} min, {forecast - t0:.0f} min after switch-off "
        f"(+- {abs(forecast - forecast_true):.1f} min between the fitted k and the model k)")

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    summary_lines = []
    for key in ("A", "B", "C", "D", "E", "F", "G"):
        summary_lines.append(f"{key}: {json.dumps(results[key], ensure_ascii=False)}")
    with open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(summary_lines) + "\n")

    say("")
    say(f"results written to {os.path.join('outputs', 'results.json')} and outputs/summary.txt")
    say(f"figures written to figures/")
    return results


def main():
    run_pipeline(verbose=True, make_figures=True)


if __name__ == "__main__":
    main()
