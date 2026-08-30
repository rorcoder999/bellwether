"""The three axisymmetric MOC unit processes.

CLAUDE.md rule 1: this is axisymmetric, not planar.  ``theta -/+ nu`` are NOT
conserved.  What follows is the derivation of what *is* true, because the sign
pairing is the single easiest thing in the whole project to get backwards and
the resulting contour looks entirely plausible when you do.

Derivation
----------
Steady, irrotational, isentropic supersonic flow.  In intrinsic coordinates
(s along the streamline, n normal to it), continuity and irrotationality are

    (1/rho V) d(rho V)/ds + dtheta/dn + delta sin(theta)/y = 0
    (1/V) dV/dn - dtheta/ds = 0

with delta = 1 axisymmetric, 0 planar.  Using dp = -rho V dV and the isentropic
relation drho/rho = -M^2 dV/V, the first becomes (1 - M^2)(1/V)dV/ds + ... , and
with the definition of the Prandtl-Meyer function

    dnu = sqrt(M^2 - 1) dV/V                                              (*)

(which follows from dnu/dM = sqrt(M^2-1)/(M(1 + (g-1)/2 M^2)) and
dV/V = dM/(M(1 + (g-1)/2 M^2)) -- the two are the same statement) the pair
reduces to, writing B = sqrt(M^2 - 1) = cot(mu),

    B dnu/ds - dtheta/dn = delta sin(theta)/y
    dnu/dn - B dtheta/ds = 0

Adding and subtracting these turns both left-hand sides into derivatives along
the directions at +/- mu to the streamline, i.e. along the characteristics:

    along C+ (direction theta + mu):   d(nu - theta) = delta sin(mu) sin(theta)/y * dxi
    along C- (direction theta - mu):   d(nu + theta) = delta sin(mu) sin(theta)/y * dxi

where dxi is **arc length along the characteristic**.  Setting delta = 0 gives
back nu -/+ theta = const, the planar Riemann invariants, which is the planar
limit test.

Two independent confirmations that the pairing above is the right way round,
both of which are in the test suite:

1. A Prandtl-Meyer fan on a wall turning away from the flow.  Its Mach waves
   leave the corner along theta + mu, so they are C+ lines; across the fan
   theta goes 0 -> -D while nu goes nu1 -> nu1 + D, so it is theta + nu that is
   unchanged -- and theta + nu is what the relation above carries along C-, the
   family that crosses the fan.  Consistent.

2. Spherical source flow, an exact axisymmetric solution.  Along a C- segment
   of it, dtheta = -sin(mu) dxi/R and dnu = 2 sin(mu) dxi/R, so
   d(nu + theta) = sin(mu) dxi/R; and since y = R sin(theta), the right-hand
   side above is sin(mu) sin(theta) dxi/(R sin(theta)) = sin(mu) dxi/R.  Exact
   agreement, including the factor the axisymmetric term contributes.

Numerical scheme
----------------
Modified Euler (predictor-corrector) on each characteristic segment.  The
predictor uses the known upstream point's properties for the segment direction
and for the source coefficient; the corrector re-evaluates both at the segment's
**mean state** and repeats until the node stops moving.

Note "mean state", not "mean of the endpoint coefficients".  Averaging the two
endpoint values of sin(mu) sin(theta)/y blows up when one endpoint is on the
axis, and every MOC text then needs a special-cased axis process with an
l'Hopital argument bolted on.  Evaluating the coefficient once at the mean of
the endpoint *states* -- theta_m, mu_m, y_m each the arithmetic mean -- is the
midpoint rule instead of the trapezoid rule, is second-order accurate just the
same, and is perfectly finite on the axis because y_m is half the off-axis
point's radius.  The axis process below therefore needs no special pleading,
and the source-flow test confirms the second-order rate survives.

References
----------
Zucrow, M. J. and Hoffman, J. D., "Gas Dynamics, Volume 2: Multidimensional
Flow", Wiley, 1977, Chapters 12 and 16.
Anderson, J. D., "Modern Compressible Flow", 3rd ed., McGraw-Hill, 2003, Ch. 11.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from scipy.optimize import brentq

from core.gasdynamics import ConvergenceError
from core.moc.point import FlowPoint

__all__ = [
    "UnitProcessResult",
    "WallGeometry",
    "interior_point",
    "axis_point",
    "wall_point",
    "wall_point_cancelling",
    "wall_point_pressure",
    "compatibility_residual",
]

_DEFAULT_TOL = 1.0e-11
_DEFAULT_MAX_ITER = 40

# Below this the two characteristic directions are too nearly parallel for the
# intersection to be meaningful -- it happens as M -> 1 (mu -> 90 deg, the two
# families nearly coincident with the normal) and as M -> inf (mu -> 0).
_MIN_INTERSECTION_ANGLE = 1.0e-6


@dataclass(frozen=True)
class UnitProcessResult:
    """A computed node plus the evidence that the iteration converged.

    Attributes
    ----------
    point : FlowPoint
        The new node: position [m], theta [rad], nu [rad], M [-].
    iterations : int
        Corrector passes taken.
    residual : float
        Dimensionless: the largest change over the final pass among
        (dx/L, dy/L, dtheta, dnu), with L the segment length.  It measures
        convergence of the *iteration*, not the truncation error of the
        scheme -- the mesh-convergence study measures that.
    converged : bool
    """

    point: FlowPoint
    iterations: int
    residual: float
    converged: bool

    def __post_init__(self) -> None:
        if math.isnan(self.residual):
            raise ValueError("unit process produced a NaN residual")
        # An infinite residual is legitimate and means "only one pass was run,
        # so nothing has been compared yet".  It reports as not converged,
        # which is exactly right; NaN is the case that is always a bug.


class WallGeometry(Protocol):
    """A prescribed wall the mesh can terminate on.

    Concrete implementations live in :mod:`core.moc.wall`; the unit process
    only needs to ask the wall where it is and which way it points.
    """

    def y(self, x: float) -> float:
        """Wall radius [m] at station x [m]."""
        ...

    def angle(self, x: float) -> float:
        """Wall slope angle [rad] at station x [m], positive away from axis."""
        ...


# ---------------------------------------------------------------------------
# shared machinery
# ---------------------------------------------------------------------------


def _source_coefficient(
    a: FlowPoint, theta_b: float, mu_b: float, y_b: float, delta: int
) -> float:
    """delta * sin(mu_m) sin(theta_m) / y_m at the mean state of a segment.

    ``a`` is the known end, the rest is the state at the far end.  Finite even
    when y_b is exactly zero (an axis node), which is the whole reason for
    evaluating at the mean state rather than averaging endpoint values.
    """
    if delta == 0:
        return 0.0
    theta_m = 0.5 * (a.theta + theta_b)
    mu_m = 0.5 * (a.mu + mu_b)
    y_m = 0.5 * (a.y + y_b)
    if y_m <= 0.0:
        # Both ends on the axis: the segment is degenerate, and there theta is
        # zero anyway, so the source term vanishes.
        return 0.0
    return math.sin(mu_m) * math.sin(theta_m) / y_m


def _node(
    x: float,
    y: float,
    theta: float,
    nu: float,
    gamma: float,
    guess: FlowPoint | None,
    what: str,
) -> FlowPoint:
    """Build the new node, turning an unphysical nu into a useful diagnosis.

    A step that overshoots produces nu beyond the limiting turn angle, and the
    bare message from the Prandtl-Meyer inverse ("nu is beyond the limiting
    turn angle") gives no clue where it came from.  It nearly always means the
    mesh spacing is too coarse for the local flow gradient, so say that.
    """
    try:
        return FlowPoint.from_nu(
            x, y, theta, nu, gamma, guess=guess.mach if guess is not None else None
        )
    except ValueError as exc:
        raise ConvergenceError(
            "%s produced an unphysical state (nu = %g rad) at (%g, %g) m: the "
            "mesh spacing is too coarse for the local gradient -- %s"
            % (what, nu, x, y, exc)
        ) from exc


def _intersect(
    p_plus: FlowPoint, alpha_plus: float, p_minus: FlowPoint, alpha_minus: float
) -> tuple[float, float, float, float]:
    """Intersect a C+ ray from ``p_plus`` with a C- ray from ``p_minus``.

    Returns (x, y, xi_plus, xi_minus) with the xi's the signed arc lengths
    travelled along each ray.

    Solved as a 2x2 system in the *direction-vector* form rather than by
    equating slopes.  This matters near the start line: just downstream of the
    throat M is barely above 1, mu is within a few degrees of 90, and
    tan(theta + mu) is enormous or infinite.  The slope form loses all its
    precision there; the direction form does not notice.
    """
    ca, sa = math.cos(alpha_plus), math.sin(alpha_plus)
    cb, sb = math.cos(alpha_minus), math.sin(alpha_minus)
    det = math.sin(alpha_plus - alpha_minus)
    if abs(det) < _MIN_INTERSECTION_ANGLE:
        raise ConvergenceError(
            "characteristics are parallel to within %g rad (alpha+ = %g, "
            "alpha- = %g): the mesh has degenerated, usually because M is too "
            "close to 1" % (det, alpha_plus, alpha_minus)
        )
    bx = p_minus.x - p_plus.x
    by = p_minus.y - p_plus.y
    xi_plus = (-bx * sb + by * cb) / det
    xi_minus = (ca * by - sa * bx) / det
    return p_plus.x + xi_plus * ca, p_plus.y + xi_plus * sa, xi_plus, xi_minus


def _converged_result(
    point: FlowPoint,
    iterations: int,
    residual: float,
    tol: float,
    strict: bool,
    what: str,
) -> UnitProcessResult:
    converged = residual <= tol
    if strict and not converged:
        raise ConvergenceError(
            "%s did not converge: residual %g after %d corrector passes"
            % (what, residual, iterations)
        )
    return UnitProcessResult(point, iterations, residual, converged)


def _state_change(
    old: FlowPoint | None, new: FlowPoint, length_scale: float
) -> float:
    if old is None:
        return math.inf
    scale = max(abs(length_scale), 1.0e-30)
    return max(
        abs(new.x - old.x) / scale,
        abs(new.y - old.y) / scale,
        abs(new.theta - old.theta),
        abs(new.nu - old.nu),
    )


# ---------------------------------------------------------------------------
# the three unit processes
# ---------------------------------------------------------------------------


def interior_point(
    c_plus: FlowPoint,
    c_minus: FlowPoint,
    *,
    axisymmetric: bool = True,
    tol: float = _DEFAULT_TOL,
    max_iter: int = _DEFAULT_MAX_ITER,
    strict: bool = True,
) -> UnitProcessResult:
    """Node where a C+ from ``c_plus`` meets a C- from ``c_minus``.

    Parameters
    ----------
    c_plus : FlowPoint
        The upstream node whose C+ characteristic (direction theta + mu, up and
        downstream) runs to the new node.  In a mesh marching away from the
        axis this is the node *below*.
    c_minus : FlowPoint
        The upstream node whose C- characteristic (direction theta - mu, down
        and downstream) runs to the new node -- the node *above*.

    Returns
    -------
    UnitProcessResult

    Notes
    -----
    The two compatibility relations

        nu4 - theta4 = (nu - theta)|c_plus  + A+ xi+
        nu4 + theta4 = (nu + theta)|c_minus + A- xi-

    are linear in (nu4, theta4) once the geometry is fixed, so each corrector
    pass solves them directly rather than iterating on them: nu4 is the half
    sum, theta4 the half difference.  The iteration is over the geometry and
    the coefficients A, not over the algebra.
    """
    delta = 1 if axisymmetric else 0
    gamma = c_plus.gamma
    if abs(c_minus.gamma - gamma) > 1e-12:
        raise ValueError("both parents must share the same gamma")

    guess: FlowPoint | None = None
    residual = math.inf
    length = 1.0

    for iteration in range(1, max_iter + 1):
        if guess is None:
            # predictor: directions and coefficients from the known ends alone
            alpha_p = c_plus.alpha_plus
            alpha_m = c_minus.alpha_minus
        else:
            alpha_p = 0.5 * (c_plus.alpha_plus + guess.alpha_plus)
            alpha_m = 0.5 * (c_minus.alpha_minus + guess.alpha_minus)

        x4, y4, xi_p, xi_m = _intersect(c_plus, alpha_p, c_minus, alpha_m)
        if y4 < 0.0:
            raise ConvergenceError(
                "unit process stepped across the axis to y = %g m; the mesh "
                "spacing is too coarse for this flow" % y4
            )

        theta_g = guess.theta if guess is not None else c_plus.theta
        mu_g = guess.mu if guess is not None else c_plus.mu
        a_plus = _source_coefficient(c_plus, theta_g, mu_g, y4, delta)
        theta_g = guess.theta if guess is not None else c_minus.theta
        mu_g = guess.mu if guess is not None else c_minus.mu
        a_minus = _source_coefficient(c_minus, theta_g, mu_g, y4, delta)

        j_plus = c_plus.j_plus + a_plus * xi_p
        j_minus = c_minus.j_minus + a_minus * xi_m
        nu4 = 0.5 * (j_minus + j_plus)
        theta4 = 0.5 * (j_minus - j_plus)

        new = _node(x4, y4, theta4, nu4, gamma, guess, "interior_point")
        length = max(abs(xi_p), abs(xi_m))
        residual = _state_change(guess, new, length)
        guess = new
        if residual <= tol:
            break

    assert guess is not None
    return _converged_result(guess, iteration, residual, tol, strict, "interior_point")


def axis_point(
    c_minus: FlowPoint,
    *,
    axisymmetric: bool = True,
    tol: float = _DEFAULT_TOL,
    max_iter: int = _DEFAULT_MAX_ITER,
    strict: bool = True,
) -> UnitProcessResult:
    """Node on the axis, reached by the C- characteristic from ``c_minus``.

    Symmetry supplies the second condition that an interior node gets from its
    second characteristic: theta = 0 on the axis, exactly.  nu then follows from
    the C- relation alone.

    There is no l'Hopital special case here.  The source coefficient is
    evaluated at the segment's mean state, where y_m = y(c_minus)/2 > 0 and
    theta_m = theta(c_minus)/2, so nothing is being divided by zero -- see the
    module docstring.
    """
    delta = 1 if axisymmetric else 0
    gamma = c_minus.gamma
    if c_minus.y <= 0.0:
        raise ValueError("axis_point needs a parent off the axis")

    guess: FlowPoint | None = None
    residual = math.inf

    for iteration in range(1, max_iter + 1):
        if guess is None:
            alpha_m = c_minus.alpha_minus
        else:
            alpha_m = 0.5 * (c_minus.alpha_minus + guess.alpha_minus)
        if math.sin(alpha_m) >= 0.0:
            raise ConvergenceError(
                "the C- characteristic from y = %g m runs away from the axis "
                "(direction %g rad)" % (c_minus.y, alpha_m)
            )
        xi = -c_minus.y / math.sin(alpha_m)
        x4 = c_minus.x + xi * math.cos(alpha_m)

        mu_g = guess.mu if guess is not None else c_minus.mu
        a_minus = _source_coefficient(c_minus, 0.0, mu_g, 0.0, delta)
        nu4 = c_minus.j_minus + a_minus * xi  # theta4 = 0, so j_minus == nu4

        new = _node(x4, 0.0, 0.0, nu4, gamma, guess, "axis_point")
        residual = _state_change(guess, new, xi)
        guess = new
        if residual <= tol:
            break

    assert guess is not None
    return _converged_result(guess, iteration, residual, tol, strict, "axis_point")


def wall_point(
    c_plus: FlowPoint,
    wall: WallGeometry,
    *,
    axisymmetric: bool = True,
    tol: float = _DEFAULT_TOL,
    max_iter: int = _DEFAULT_MAX_ITER,
    strict: bool = True,
) -> UnitProcessResult:
    """Node where the C+ from ``c_plus`` meets a **prescribed** wall.

    The wall supplies the second condition directly: the wall is a streamline,
    so theta at the node is the wall's own slope angle there, and nu follows
    from the C+ relation.  Well posed with no modelling assumption -- this is
    the analysis problem (given a nozzle, find the flow), not the design
    problem.

    The ray-wall intersection is bracketed and solved with Brent rather than
    stepped to, so a wall with rapidly changing slope cannot quietly return the
    wrong crossing.
    """
    delta = 1 if axisymmetric else 0
    gamma = c_plus.gamma

    guess: FlowPoint | None = None
    residual = math.inf
    xi = 0.0

    for iteration in range(1, max_iter + 1):
        alpha_p = (
            c_plus.alpha_plus
            if guess is None
            else 0.5 * (c_plus.alpha_plus + guess.alpha_plus)
        )
        ca, sa = math.cos(alpha_p), math.sin(alpha_p)

        def gap(t: float) -> float:
            return (c_plus.y + t * sa) - wall.y(c_plus.x + t * ca)

        g0 = gap(0.0)
        if g0 > 0.0:
            # The node one C- step below the wall sits within a nodal spacing
            # of it, and the intersection that placed it was not constrained to
            # stay inside the wall -- so at fine resolution it can land a little
            # outside.  Measured on a 40-node mesh: 4.4e-5 m against a 0.056 m
            # radius, which is 3% of a nodal spacing.  That is a discretisation
            # artifact, so it is projected onto the wall rather than treated as
            # a failure.  The bound is deliberately at the mesh's own scale and
            # not at round-off: anything larger means the mesh really has
            # crossed its boundary and still raises.
            tolerance = 1.0e-3 * max(wall.y(c_plus.x), abs(c_plus.y))
            if g0 > tolerance:
                raise ValueError(
                    "the C+ parent at (%g, %g) m lies outside the wall by %g m, "
                    "far more than the %g m round-off tolerance: the mesh has "
                    "crossed its own boundary"
                    % (c_plus.x, c_plus.y, g0, tolerance)
                )
            x4 = c_plus.x
            y4 = wall.y(x4)
            theta4 = wall.angle(x4)
            new = _node(x4, y4, theta4, c_plus.j_plus + theta4, gamma, guess,
                        "wall_point")
            return _converged_result(new, iteration, 0.0, tol, strict, "wall_point")
        hi = max(abs(c_plus.y), 1.0e-6)
        for _ in range(60):
            if gap(hi) > 0.0:
                break
            hi *= 2.0
        else:
            raise ConvergenceError(
                "the C+ characteristic from (%g, %g) m never reaches the wall"
                % (c_plus.x, c_plus.y)
            )
        xi = float(brentq(gap, 0.0, hi, xtol=1e-15, rtol=8.9e-16, maxiter=200))
        x4 = c_plus.x + xi * ca
        y4 = wall.y(x4)
        theta4 = wall.angle(x4)

        mu_g = guess.mu if guess is not None else c_plus.mu
        a_plus = _source_coefficient(c_plus, theta4, mu_g, y4, delta)
        nu4 = c_plus.j_plus + a_plus * xi + theta4  # j_plus = nu - theta

        new = _node(x4, y4, theta4, nu4, gamma, guess, "wall_point")
        residual = _state_change(guess, new, xi)
        guess = new
        if residual <= tol:
            break

    assert guess is not None
    return _converged_result(guess, iteration, residual, tol, strict, "wall_point")


def wall_point_cancelling(
    c_plus: FlowPoint,
    previous_wall: FlowPoint,
    *,
    axisymmetric: bool = True,
    tol: float = _DEFAULT_TOL,
    max_iter: int = _DEFAULT_MAX_ITER,
    strict: bool = True,
) -> UnitProcessResult:
    """Node on a wall that is being **designed** to cancel the incident wave.

    This is the "wall angle being solved" case.  It is not as well posed as the
    prescribed-wall case, and the reason is worth stating plainly rather than
    burying: a designed wall node has four unknowns (x, y, theta, nu) and only
    three equations -- it lies on the C+ from the interior node, it lies on the
    streamline continued from the previous wall node, and the C+ compatibility
    relation connects nu to theta.  One condition has to come from the design
    intent.

    The condition used here is wave cancellation in its discrete form:

        theta4 = theta(c_plus)

    the wall turns exactly to the flow direction arriving on the C+
    characteristic, so the segment generates no reflected C- wave.  nu4 then
    comes from the axisymmetric C+ relation, which still carries the source
    term -- this is *not* the planar shortcut of copying both theta and nu
    across.

    In planar flow the two coincide: with delta = 0 the C+ relation gives
    nu4 - theta4 = nu3 - theta3, so theta4 = theta3 forces nu4 = nu3, which is
    exactly the simple-wave construction of the textbook minimum-length nozzle.
    In axisymmetric flow it is a first-order statement of cancellation whose
    error vanishes with mesh spacing -- which is precisely what the
    mesh-convergence study is for, and why that study is not optional.

    The rigorous alternative -- prescribing the exit characteristic and
    constructing the contour to give exactly uniform exit flow -- is a global
    design problem and belongs with the contour families in phase 3.
    """
    delta = 1 if axisymmetric else 0
    gamma = c_plus.gamma
    theta4 = c_plus.theta

    guess: FlowPoint | None = None
    residual = math.inf

    for iteration in range(1, max_iter + 1):
        alpha_p = (
            c_plus.alpha_plus
            if guess is None
            else 0.5 * (c_plus.alpha_plus + guess.alpha_plus)
        )
        # the wall segment is a streamline: its direction is the mean flow
        # angle between the previous wall node and this one
        alpha_w = 0.5 * (previous_wall.theta + theta4)

        pseudo = FlowPoint(
            previous_wall.x,
            previous_wall.y,
            previous_wall.theta,
            previous_wall.nu,
            previous_wall.mach,
            gamma,
        )
        det = math.sin(alpha_p - alpha_w)
        if abs(det) < _MIN_INTERSECTION_ANGLE:
            raise ConvergenceError(
                "the C+ characteristic is parallel to the wall streamline "
                "(within %g rad); the wall cannot be continued here" % det
            )
        bx = pseudo.x - c_plus.x
        by = pseudo.y - c_plus.y
        ca, sa = math.cos(alpha_p), math.sin(alpha_p)
        cw, sw = math.cos(alpha_w), math.sin(alpha_w)
        xi_p = (-bx * sw + by * cw) / det
        x4 = c_plus.x + xi_p * ca
        y4 = c_plus.y + xi_p * sa

        mu_g = guess.mu if guess is not None else c_plus.mu
        a_plus = _source_coefficient(c_plus, theta4, mu_g, y4, delta)
        nu4 = c_plus.j_plus + a_plus * xi_p + theta4

        new = _node(x4, y4, theta4, nu4, gamma, guess, "wall_point_cancelling")
        residual = _state_change(guess, new, xi_p)
        guess = new
        if residual <= tol:
            break

    assert guess is not None
    return _converged_result(
        guess, iteration, residual, tol, strict, "wall_point_cancelling"
    )


def wall_point_pressure(
    c_plus: FlowPoint,
    previous_wall: FlowPoint,
    nu_target: Callable[[float, float], float],
    *,
    axisymmetric: bool = True,
    tol: float = _DEFAULT_TOL,
    max_iter: int = _DEFAULT_MAX_ITER,
    strict: bool = True,
) -> UnitProcessResult:
    """Node on a wall being designed to follow a prescribed pressure law.

    This is the other "wall angle being solved" case, and unlike the
    wave-cancellation one it is **properly determined**.  The four unknowns
    (x, y, theta, nu) get four equations:

    1. the node lies on the C+ characteristic from ``c_plus``;
    2. it lies on the streamline continued from ``previous_wall`` (the wall is
       a streamline);
    3. the C+ compatibility relation, axisymmetric source term included;
    4. ``nu_target(x, y)`` -- the design intent.

    Condition 4 is what the ideal contour lacked.  "Uniform exit flow" is a
    statement about the whole field and cannot close a single node; "the wall
    pressure here shall be p" is local, and since the flow is isentropic a wall
    pressure is a wall Mach number is a nu.  That is why the dual-bell
    extension families can be generated exactly while the ideal contour cannot
    -- the difference is in the kind of design condition, not in the numerics.

    Parameters
    ----------
    nu_target : callable
        ``nu_target(x, y) -> nu`` [m, m -> rad].  Called with the current
        estimate of the node's position each pass, so a law expressed in wall
        radius (as the pressure-gradient families are) works directly.

    Notes
    -----
    theta comes out of the compatibility relation rather than going in:
    theta = nu - j_plus - A xi.  A law that demands more expansion than the
    incoming characteristic can supply therefore produces a wall that turns
    outwards without limit, and the caller sees it as an unphysical angle
    rather than as a silently wrong contour.
    """
    delta = 1 if axisymmetric else 0
    gamma = c_plus.gamma

    guess: FlowPoint | None = None
    residual = math.inf

    for iteration in range(1, max_iter + 1):
        if guess is None:
            alpha_p = c_plus.alpha_plus
            theta4 = c_plus.theta
        else:
            alpha_p = 0.5 * (c_plus.alpha_plus + guess.alpha_plus)
            theta4 = guess.theta
        alpha_w = 0.5 * (previous_wall.theta + theta4)

        det = math.sin(alpha_p - alpha_w)
        if abs(det) < _MIN_INTERSECTION_ANGLE:
            raise ConvergenceError(
                "the C+ characteristic is parallel to the wall streamline "
                "(within %g rad); the pressure law cannot be followed here" % det
            )
        bx = previous_wall.x - c_plus.x
        by = previous_wall.y - c_plus.y
        ca, sa = math.cos(alpha_p), math.sin(alpha_p)
        cw, sw = math.cos(alpha_w), math.sin(alpha_w)
        xi_p = (-bx * sw + by * cw) / det
        x4 = c_plus.x + xi_p * ca
        y4 = c_plus.y + xi_p * sa
        if y4 <= 0.0:
            raise ConvergenceError(
                "the designed wall reached the axis at x = %g m" % x4
            )

        nu4 = float(nu_target(x4, y4))
        mu_g = guess.mu if guess is not None else c_plus.mu
        a_plus = _source_coefficient(c_plus, theta4, mu_g, y4, delta)
        # j_plus = nu - theta is transported along C+, so theta closes it
        theta4 = nu4 - (c_plus.j_plus + a_plus * xi_p)

        new = _node(x4, y4, theta4, nu4, gamma, guess, "wall_point_pressure")
        residual = _state_change(guess, new, xi_p)
        guess = new
        if residual <= tol:
            break

    assert guess is not None
    return _converged_result(
        guess, iteration, residual, tol, strict, "wall_point_pressure"
    )


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------


def compatibility_residual(
    upstream: FlowPoint,
    downstream: FlowPoint,
    family: str,
    *,
    axisymmetric: bool = True,
) -> float:
    """How badly a pair of nodes violates the compatibility relation [rad].

    For ``family="+"``:  (nu - theta)|down - (nu - theta)|up - A xi
    For ``family="-"``:  (nu + theta)|down - (nu + theta)|up - A xi

    with A the mean-state source coefficient and xi the straight-line distance
    between the nodes.  Zero to round-off for a converged unit process; used by
    the tests to prove the solver solved the equation it claims to, and by the
    planar-limit test, where A is identically zero and the residual collapses to
    the drift of the Riemann invariant.
    """
    if family not in ("+", "-"):
        raise ValueError("family must be '+' or '-'")
    delta = 1 if axisymmetric else 0
    xi = math.hypot(downstream.x - upstream.x, downstream.y - upstream.y)
    a = _source_coefficient(
        upstream, downstream.theta, downstream.mu, downstream.y, delta
    )
    if family == "+":
        return downstream.j_plus - upstream.j_plus - a * xi
    return downstream.j_minus - upstream.j_minus - a * xi
