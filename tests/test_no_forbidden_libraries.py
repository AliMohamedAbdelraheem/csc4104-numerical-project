"""The brief's hard rule, checked by a test instead of a promise.

Every method is hand-coded. NumPy is allowed for vectorised operations and for
least squares only. scipy.integrate, scipy.optimize and odeint are forbidden, and
so is any library call that would do a loop of this project for us.
"""

import pathlib

FORBIDDEN = [
    "scipy",
    "odeint",
    "solve_ivp",
    "fsolve",
    "brentq",
    "np.trapz",
    "numpy.trapz",
    "np.interp",
    "numpy.interp",
    "np.gradient",
    "numpy.gradient",
    "np.diff",
    "numpy.diff",
    "np.polyval",
    "sklearn",
    "statsmodels",
]

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCES = sorted(ROOT.glob("smartmon/*.py")) + [ROOT / "main.py"] + sorted(ROOT.glob("scripts/*.py"))


def test_no_forbidden_library_is_imported_or_called():
    hits = []
    for path in SOURCES:
        text = path.read_text(encoding="utf-8")
        for word in FORBIDDEN:
            if word in text:
                hits.append(f"{path.name}: {word}")
    assert hits == [], "forbidden library used: " + ", ".join(hits)


def test_numpy_is_used_only_where_the_brief_allows_it():
    # numpy may appear in role C (vectorised sums), role G (the log-linear fit)
    # and main (the local quadratic). Nowhere else.
    allowed = {"role_c_fit.py", "role_g_ode.py", "main.py", "models.py"}
    for path in sorted(ROOT.glob("smartmon/*.py")):
        text = path.read_text(encoding="utf-8")
        if "import numpy" in text:
            assert path.name in allowed, f"numpy imported in {path.name} without a reason"
