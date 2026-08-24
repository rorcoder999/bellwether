"""Compressible-flow foundation for BELLWETHER.

Everything in this module is *analytic* -- the closed-form perfect-gas relations
for steady, one-dimensional, calorically perfect flow.  There are no empirical
correlations here and therefore no citations of the kind rule 3 of CLAUDE.md
demands; the standard references for the relations themselves are:

    Ames Research Staff, "Equations, Tables, and Charts for Compressible Flow",
    NACA Report 1135, 1953.
    Anderson, J. D., "Modern Compressible Flow", 3rd ed., McGraw-Hill, 2003.

Conventions
-----------
* SI throughout.  Pressures in Pa, temperatures in K, lengths in m, angles in
  **radians**.  Degrees never appear inside the library.
* Static-over-stagnation is the direction of every isentropic ratio returned
  here (``p/p0``, not ``p0/p``), so all of them lie in (0, 1].
* ``area_ratio`` means A/A*, the local-to-sonic-throat area ratio, and is >= 1.
* Explicit relations are numpy-vectorised and take array_like.  Inverses that
  need a solver are scalar-only and return a :class:`SolverResult` (rule 6:
  a numerical method reports its own convergence).

Solver policy
-------------
Every iterative inverse in this module brackets the root first, then runs a
safeguarded Newton iteration that falls back to bisection whenever the Newton
step would leave the bracket, and finally to Brent if that still has not
converged.  This matters more than it sounds: dAR/dM and dnu/dM both vanish at
M = 1, so a naive Newton started near the sonic point diverges or lands on the
wrong branch.  The branch of the area-Mach inverse is never guessed -- the
caller states it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from scipy.optimize import brentq

__all__ = [
    "ConvergenceError",
    "SolverResult",
    "R_UNIVERSAL",
    "G0",
    "mach_angle",
    "temperature_ratio",
    "pressure_ratio",
    "density_ratio",
    "mach_from_pressure_ratio",
    "characteristic_mach",
    "mach_from_characteristic_mach",
    "area_ratio",
    "mach_from_area_ratio",
    "prandtl_meyer",
    "prandtl_meyer_max",
    "mach_from_prandtl_meyer",
    "normal_shock_mach",
    "normal_shock_pressure_ratio",
    "normal_shock_density_ratio",
    "normal_shock_temperature_ratio",
    "normal_shock_stagnation_pressure_ratio",
    "specific_gas_constant",
    "vandenkerckhove",
    "characteristic_velocity",
    "throat_mass_flow",
]

#: Universal gas constant [J/(mol*K)].  CODATA 2018 exact value.
R_UNIVERSAL = 8.31446261815324

#: Standard gravity [m/s^2], used only to turn C_F*c* into Isp.
G0 = 9.80665

_DEFAULT_TOL = 1.0e-12
_DEFAULT_MAX_ITER = 100
_M_MAX = 1.0e3  # ceiling for bracket expansion; no nozzle design goes near this


class ConvergenceError(RuntimeError):
    """An iterative solver failed to reach tolerance.

    Rule 6 of CLAUDE.md: silent non-convergence is a bug, so the default
    behaviour of every solver here is to raise rather than return a number that
    merely looks plausible.  Pass ``strict=False`` to get the unconverged
    :class:`SolverResult` back instead and decide for yourself.
    """

    def __init__(self, message: str, result: "SolverResult | None" = None):
        super().__init__(message)
        self.result = result


@dataclass(frozen=True)
class SolverResult:
    """Outcome of an iterative solve, convergence evidence included.

    Attributes
    ----------
    value : float
        The converged root.
    iterations : int
        Number of iterations actually taken.
    residual : float
        |f(value)| for the residual function the solver drove to zero.  Each
        caller documents what f is, because "residual" is meaningless without
        it (the area-Mach inverse works on log(A/A*), for instance).
    converged : bool
        Whether ``residual`` met the requested tolerance.
    method : str
        Which path produced the answer: ``"exact"``, ``"newton"``,
        ``"newton+bisection"`` or ``"brentq"``.  Useful when a solve is
        unexpectedly slow -- a Newton that keeps falling back to bisection is
        telling you the bracket or the derivative is wrong.
    """

    value: float
    iterations: int
    residual: float
    converged: bool
    method: str

    def __float__(self) -> float:
        return float(self.value)


def _check_gamma(gamma: float) -> float:
    gamma = float(gamma)
    if not np.isfinite(gamma) or gamma <= 1.0:
        raise ValueError("gamma must be a finite value > 1, got %r" % (gamma,))
    return gamma


def _as_mach(M, *, minimum: float = 0.0, name: str = "M"):
    M = np.asarray(M, dtype=float)
    if np.any(~np.isfinite(M)) or np.any(M < minimum):
        raise ValueError("%s must be finite and >= %g" % (name, minimum))
    return M


# ---------------------------------------------------------------------------
# Isentropic relations
# ---------------------------------------------------------------------------


def mach_angle(M):
    """Mach angle mu = arcsin(1/M) [rad].  Requires M >= 1."""
    M = _as_mach(M, minimum=1.0)
    return np.arcsin(1.0 / M)


def temperature_ratio(M, gamma: float):
    """Static-to-stagnation temperature ratio T/T0 [-]."""
    gamma = _check_gamma(gamma)
    M = _as_mach(M)
    return 1.0 / (1.0 + 0.5 * (gamma - 1.0) * M**2)


def pressure_ratio(M, gamma: float):
    """Static-to-stagnation pressure ratio p/p0 [-]."""
    gamma = _check_gamma(gamma)
    return temperature_ratio(M, gamma) ** (gamma / (gamma - 1.0))


def density_ratio(M, gamma: float):
    """Static-to-stagnation density ratio rho/rho0 [-]."""
    gamma = _check_gamma(gamma)
    return temperature_ratio(M, gamma) ** (1.0 / (gamma - 1.0))


def mach_from_pressure_ratio(p_over_p0, gamma: float):
    """Mach number from p/p0 [-].  Closed form -- no solver needed.

    Valid over the whole range 0 < p/p0 <= 1; the isentropic pressure ratio is
    monotone in M, so unlike the area ratio there is no branch ambiguity.
    """
    gamma = _check_gamma(gamma)
    r = np.asarray(p_over_p0, dtype=float)
    if np.any(r <= 0.0) or np.any(r > 1.0):
        raise ValueError("p/p0 must lie in (0, 1]")
    return np.sqrt(2.0 / (gamma - 1.0) * (r ** (-(gamma - 1.0) / gamma) - 1.0))


def characteristic_mach(M, gamma: float):
    """Characteristic Mach number M* = V/a* [-].

    M*^2 = ((g+1)/2 M^2) / (1 + (g-1)/2 M^2)

    Unlike M, this is bounded (M* -> sqrt((g+1)/(g-1)) as M -> inf), which is
    what makes it the natural variable for transonic small-disturbance work:
    the Sauer initial line is solved in terms of V/a*, not M.
    """
    gamma = _check_gamma(gamma)
    M = _as_mach(M)
    return np.sqrt(
        (0.5 * (gamma + 1.0) * M**2) / (1.0 + 0.5 * (gamma - 1.0) * M**2)
    )


def mach_from_characteristic_mach(M_star, gamma: float):
    """Mach number from M* = V/a* [-].  Closed form.

    M^2 = 2 M*^2 / ((g+1) - (g-1) M*^2), valid for 0 <= M* < sqrt((g+1)/(g-1)).
    """
    gamma = _check_gamma(gamma)
    ms = np.asarray(M_star, dtype=float)
    limit = np.sqrt((gamma + 1.0) / (gamma - 1.0))
    if np.any(ms < 0.0) or np.any(ms >= limit):
        raise ValueError(
            "M* must lie in [0, %g) for gamma = %g" % (limit, gamma)
        )
    return np.sqrt(2.0 * ms**2 / ((gamma + 1.0) - (gamma - 1.0) * ms**2))


def area_ratio(M, gamma: float):
    """Local-to-sonic area ratio A/A* [-].

    A/A* = (1/M) * [(2/(g+1)) * (1 + (g-1)/2 * M^2)] ^ ((g+1)/(2(g-1)))

    Minimum 1 at M = 1, rising on both the subsonic and the supersonic side --
    which is exactly why the inverse needs an explicit branch.
    """
    gamma = _check_gamma(gamma)
    M = _as_mach(M)
    if np.any(M <= 0.0):
        raise ValueError("area ratio is undefined at M = 0")
    exponent = (gamma + 1.0) / (2.0 * (gamma - 1.0))
    core = (2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * M**2)
    return core**exponent / M


def _d_log_area_ratio_dM(M: float, gamma: float) -> float:
    """d/dM of log(A/A*) = (M^2 - 1) / (M * (1 + (g-1)/2 * M^2)).

    Note the zero at M = 1: the area-Mach relation is stationary at the sonic
    point, so Newton on A/A* is singular there.  Hence the safeguarding.
    """
    return float((M * M - 1.0) / (M * (1.0 + 0.5 * (gamma - 1.0) * M * M)))


# ---------------------------------------------------------------------------
# Root finding: bracket -> safeguarded Newton -> Brent
# ---------------------------------------------------------------------------


def _safeguarded_newton(
    f: Callable[[float], float],
    fprime: Callable[[float], float],
    lo: float,
    hi: float,
    x0: float,
    tol: float,
    max_iter: int,
) -> SolverResult:
    """Newton inside a known bracket, bisecting whenever Newton misbehaves.

    The bracket is maintained as an invariant: every accepted iterate tightens
    it, so the method cannot run away even where f' vanishes.  If it still has
    not converged in ``max_iter``, the caller falls back to Brent on the same
    (now much tighter) bracket.
    """
    f_lo = f(lo)
    f_hi = f(hi)
    if f_lo == 0.0:
        return SolverResult(lo, 0, 0.0, True, "exact")
    if f_hi == 0.0:
        return SolverResult(hi, 0, 0.0, True, "exact")
    if f_lo * f_hi > 0.0:
        raise ValueError(
            "root is not bracketed: f(%g) = %g, f(%g) = %g" % (lo, f_lo, hi, f_hi)
        )

    x = float(min(max(x0, lo), hi))
    used_bisection = False
    residual = float("inf")

    for iteration in range(1, max_iter + 1):
        fx = f(x)
        residual = abs(fx)
        if residual <= tol:
            method = "newton+bisection" if used_bisection else "newton"
            return SolverResult(float(x), iteration, residual, True, method)

        # tighten the bracket around the current iterate
        if fx * f_lo < 0.0:
            hi, f_hi = x, fx
        else:
            lo, f_lo = x, fx

        dfx = fprime(x)
        x_new = float(x - fx / dfx) if dfx != 0.0 else float("inf")
        if not np.isfinite(x_new) or not (lo < x_new < hi):
            x_new = 0.5 * (lo + hi)
            used_bisection = True

        step = abs(x_new - x)
        x = x_new
        if step <= tol * max(1.0, abs(x)):
            residual = abs(f(x))
            method = "newton+bisection" if used_bisection else "newton"
            return SolverResult(float(x), iteration, residual, residual <= tol, method)

    return SolverResult(float(x), max_iter, residual, False, "newton+bisection")


def _solve_bracketed(
    f: Callable[[float], float],
    fprime: Callable[[float], float],
    lo: float,
    hi: float,
    x0: float,
    tol: float,
    max_iter: int,
    strict: bool,
    what: str,
) -> SolverResult:
    """Run the safeguarded Newton, fall back to Brent, honour ``strict``."""
    result = _safeguarded_newton(f, fprime, lo, hi, x0, tol, max_iter)
    if not result.converged:
        root, info = brentq(
            f, lo, hi, xtol=tol, maxiter=max_iter, full_output=True, disp=False
        )
        result = SolverResult(
            float(root),
            int(info.iterations) + max_iter,
            abs(f(root)),
            bool(info.converged),
            "brentq",
        )
    if strict and not result.converged:
        raise ConvergenceError(
            "%s failed to converge: residual %g after %d iterations"
            % (what, result.residual, result.iterations),
            result,
        )
    return result


def mach_from_area_ratio(
    ar: float,
    gamma: float,
    branch: Literal["subsonic", "supersonic"],
    *,
    tol: float = _DEFAULT_TOL,
    max_iter: int = _DEFAULT_MAX_ITER,
    strict: bool = True,
) -> SolverResult:
    """Invert A/A* -> M on an explicitly chosen branch.

    Parameters
    ----------
    ar : float
        Area ratio A/A* [-], >= 1.
    gamma : float
        Ratio of specific heats [-].
    branch : {"subsonic", "supersonic"}
        Which root to return.  There is deliberately no default: both roots are
        physical, and silently picking one is how a nozzle code ends up
        reporting chamber conditions for an exit station.

    Returns
    -------
    SolverResult
        ``residual`` is |log(A/A*(M)) - log(ar)| -- the solve is done in log
        space, where the function is far better conditioned at large area
        ratios than it is on the raw ratio.

    Notes
    -----
    ar == 1 returns M = 1 exactly on either branch, flagged ``method="exact"``.
    """
    gamma = _check_gamma(gamma)
    ar = float(ar)
    if branch not in ("subsonic", "supersonic"):
        raise ValueError("branch must be 'subsonic' or 'supersonic', got %r" % (branch,))
    if not np.isfinite(ar) or ar < 1.0:
        raise ValueError("area ratio must be finite and >= 1, got %r" % (ar,))
    if ar == 1.0:
        return SolverResult(1.0, 0, 0.0, True, "exact")

    log_target = float(np.log(ar))

    def f(M: float) -> float:
        return float(np.log(area_ratio(M, gamma))) - log_target

    def fprime(M: float) -> float:
        return _d_log_area_ratio_dM(M, gamma)

    if branch == "supersonic":
        lo = 1.0
        hi = 2.0
        while f(hi) < 0.0:
            hi *= 2.0
            if hi > _M_MAX:
                raise ValueError(
                    "area ratio %g implies M > %g at gamma = %g" % (ar, _M_MAX, gamma)
                )
    else:
        # A/A* -> inf as M -> 0, so shrink the low end until it brackets.
        lo = 0.5
        hi = 1.0
        while f(lo) < 0.0:
            lo *= 0.5
            if lo < 1.0 / _M_MAX:
                raise ValueError(
                    "area ratio %g implies M < %g at gamma = %g"
                    % (ar, 1.0 / _M_MAX, gamma)
                )

    x0 = 0.5 * (lo + hi)
    return _solve_bracketed(
        f, fprime, lo, hi, x0, tol, max_iter, strict, "area-Mach inverse (%s)" % branch
    )


# ---------------------------------------------------------------------------
# Prandtl-Meyer
# ---------------------------------------------------------------------------


def prandtl_meyer(M, gamma: float):
    """Prandtl-Meyer function nu(M) [rad].  Requires M >= 1.

    nu = sqrt((g+1)/(g-1)) * atan(sqrt((g-1)(M^2-1)/(g+1))) - atan(sqrt(M^2-1))
    """
    gamma = _check_gamma(gamma)
    M = _as_mach(M, minimum=1.0)
    m2m1 = np.maximum(M**2 - 1.0, 0.0)  # guards -0.0 at M == 1
    a = np.sqrt((gamma + 1.0) / (gamma - 1.0))
    return a * np.arctan(np.sqrt(m2m1) / a) - np.arctan(np.sqrt(m2m1))


def prandtl_meyer_max(gamma: float) -> float:
    """Limiting turn angle nu(M -> inf) [rad] = (pi/2)(sqrt((g+1)/(g-1)) - 1)."""
    gamma = _check_gamma(gamma)
    return float(0.5 * np.pi * (np.sqrt((gamma + 1.0) / (gamma - 1.0)) - 1.0))


def _d_prandtl_meyer_dM(M: float, gamma: float) -> float:
    """dnu/dM = sqrt(M^2 - 1) / (M * (1 + (g-1)/2 * M^2)).

    Zero at M = 1 -- the same sonic-point stationarity as the area relation, and
    the same reason the inverse is safeguarded rather than plain Newton.
    """
    return float(
        np.sqrt(max(M * M - 1.0, 0.0)) / (M * (1.0 + 0.5 * (gamma - 1.0) * M * M))
    )


def mach_from_prandtl_meyer(
    nu: float,
    gamma: float,
    *,
    guess: float | None = None,
    tol: float = _DEFAULT_TOL,
    max_iter: int = _DEFAULT_MAX_ITER,
    strict: bool = True,
) -> SolverResult:
    """Invert nu -> M [rad -> -].  ``residual`` is |nu(M) - nu| in radians.

    ``guess`` seeds the Newton iteration and is used only if it falls inside the
    bracket, so a bad guess costs nothing and cannot move the answer.  The MOC
    corrector calls this once per node per pass with the previous pass's Mach
    number, which typically halves the iteration count.
    """
    gamma = _check_gamma(gamma)
    nu = float(nu)
    if not np.isfinite(nu) or nu < 0.0:
        raise ValueError("nu must be finite and >= 0 rad, got %r" % (nu,))
    nu_max = prandtl_meyer_max(gamma)
    if nu >= nu_max:
        raise ValueError(
            "nu = %g rad is at or beyond the limiting turn angle %g rad for gamma = %g"
            % (nu, nu_max, gamma)
        )
    if nu == 0.0:
        return SolverResult(1.0, 0, 0.0, True, "exact")

    def f(M: float) -> float:
        return float(prandtl_meyer(M, gamma)) - nu

    def fprime(M: float) -> float:
        return _d_prandtl_meyer_dM(M, gamma)

    lo = 1.0
    hi = 2.0
    while f(hi) < 0.0:
        hi *= 2.0
        if hi > _M_MAX:
            raise ValueError(
                "nu = %g rad implies M > %g at gamma = %g" % (nu, _M_MAX, gamma)
            )
    x0 = 0.5 * (lo + hi)
    if guess is not None and lo < float(guess) < hi:
        x0 = float(guess)
    return _solve_bracketed(
        f, fprime, lo, hi, x0, tol, max_iter, strict, "Prandtl-Meyer inverse"
    )


# ---------------------------------------------------------------------------
# Normal shock
# ---------------------------------------------------------------------------


def normal_shock_mach(M1, gamma: float):
    """Downstream Mach number across a normal shock [-].  Requires M1 >= 1."""
    gamma = _check_gamma(gamma)
    M1 = _as_mach(M1, minimum=1.0, name="M1")
    num = 1.0 + 0.5 * (gamma - 1.0) * M1**2
    den = gamma * M1**2 - 0.5 * (gamma - 1.0)
    return np.sqrt(num / den)


def normal_shock_pressure_ratio(M1, gamma: float):
    """Static pressure jump p2/p1 [-]."""
    gamma = _check_gamma(gamma)
    M1 = _as_mach(M1, minimum=1.0, name="M1")
    return (2.0 * gamma * M1**2 - (gamma - 1.0)) / (gamma + 1.0)


def normal_shock_density_ratio(M1, gamma: float):
    """Density jump rho2/rho1 [-]."""
    gamma = _check_gamma(gamma)
    M1 = _as_mach(M1, minimum=1.0, name="M1")
    return ((gamma + 1.0) * M1**2) / (2.0 + (gamma - 1.0) * M1**2)


def normal_shock_temperature_ratio(M1, gamma: float):
    """Static temperature jump T2/T1 [-]."""
    return normal_shock_pressure_ratio(M1, gamma) / normal_shock_density_ratio(M1, gamma)


def normal_shock_stagnation_pressure_ratio(M1, gamma: float):
    """Stagnation pressure loss p02/p01 [-] -- the shock's entropy signature."""
    gamma = _check_gamma(gamma)
    M1 = _as_mach(M1, minimum=1.0, name="M1")
    a = ((gamma + 1.0) * M1**2 / (2.0 + (gamma - 1.0) * M1**2)) ** (
        gamma / (gamma - 1.0)
    )
    b = ((gamma + 1.0) / (2.0 * gamma * M1**2 - (gamma - 1.0))) ** (1.0 / (gamma - 1.0))
    return a * b


# ---------------------------------------------------------------------------
# Chamber / throat quantities
# ---------------------------------------------------------------------------


def specific_gas_constant(molar_mass: float) -> float:
    """R = R_u / M_w  [J/(kg*K)] from molar mass [kg/mol].

    Note the unit: kg/mol, not g/mol.  Combustion products of LOX/LH2 sit around
    0.010-0.014 kg/mol, kerolox around 0.021-0.024 kg/mol.
    """
    molar_mass = float(molar_mass)
    if not np.isfinite(molar_mass) or molar_mass <= 0.0:
        raise ValueError("molar mass must be finite and > 0 kg/mol, got %r" % (molar_mass,))
    return R_UNIVERSAL / molar_mass


def vandenkerckhove(gamma: float) -> float:
    """Vandenkerckhove function Gamma(g) = sqrt(g) * (2/(g+1))^((g+1)/(2(g-1))).

    The compact form of the choked-flow constant: mdot = p_c * A_t * Gamma /
    sqrt(R * T_c), and c* = sqrt(R * T_c) / Gamma.
    """
    gamma = _check_gamma(gamma)
    return float(
        np.sqrt(gamma)
        * (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))
    )


def characteristic_velocity(gamma: float, T_c: float, R: float) -> float:
    """Ideal characteristic velocity c* [m/s].

    c* = sqrt(g * R * T_c) / (g * (2/(g+1))^((g+1)/(2(g-1))))
       = sqrt(R * T_c) / Gamma(g)

    Parameters
    ----------
    gamma : float
        Ratio of specific heats [-].
    T_c : float
        Chamber stagnation temperature [K].
    R : float
        Specific gas constant [J/(kg*K)] -- use :func:`specific_gas_constant` to
        get it from molar mass.
    """
    gamma = _check_gamma(gamma)
    T_c = float(T_c)
    R = float(R)
    if T_c <= 0.0 or R <= 0.0:
        raise ValueError("T_c [K] and R [J/(kg*K)] must both be > 0")
    return float(np.sqrt(R * T_c) / vandenkerckhove(gamma))


def throat_mass_flow(p_c: float, A_t: float, gamma: float, T_c: float, R: float) -> float:
    """Choked mass flow through the throat [kg/s] = p_c * A_t / c*."""
    p_c = float(p_c)
    A_t = float(A_t)
    if p_c <= 0.0 or A_t <= 0.0:
        raise ValueError("p_c [Pa] and A_t [m^2] must both be > 0")
    return p_c * A_t / characteristic_velocity(gamma, T_c, R)
