"""Wall geometries, streamline tracing, and the contour that comes out.

Three things live here:

* Concrete :class:`~core.moc.unit_process.WallGeometry` implementations for the
  *analysis* problem -- a throat arc, a cone, and the two spliced together.
* :func:`trace_streamline`, which integrates dy/dx = tan(theta) through a
  computed field.  This is the literal statement of "the wall is a streamline",
  and running it through a designed contour is a self-consistency check that
  uses nothing but the mesh itself.
* :func:`analyse_nozzle`, which solves the flow in a nozzle whose wall is
  *given*: throat arc then straight cone.

What is deliberately NOT here
-----------------------------
There is no contour *designer* in phase 2.  Designing a wall to produce a
specified exit is a global problem, not the same march with a different wall
condition -- see :func:`core.moc.unit_process.wall_point_cancelling` for the
count of equations that comes up one short, and phase 3's `ideal.py` for where
it is solved properly.  The wave-cancellation closure was implemented and
measured here first: it produces a wall angle that decays asymptotically rather
than reaching zero at a finite station, so the contour's length depends on the
tolerance you stop it at (82 R_t at 3 deg, 172 R_t at 0.2 deg for the same
geometry).  That is a real property of the closure, not a bug to be tuned away,
and it is why the designer waits for the exit-characteristic construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from core import gasdynamics as gd
from core.moc.initial_line import SauerTransonic
from core.moc.kernel import Mesh, march, mass_flux, prescribed_wall
from core.contours.base import Contour
from core.moc.point import FlowPoint

__all__ = [
    "CircularArcWall",
    "ConicalWall",
    "Contour",
    "MeshField",
    "analyse_nozzle",
    "NozzleField",
    "trace_streamline",
]


# ---------------------------------------------------------------------------
# wall geometries
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CircularArcWall:
    """Circular throat arc, tangent to the axis direction at x = 0.

    y(x) = R_t + R_c - sqrt(R_c^2 - x^2),  angle(x) = asin(x / R_c)

    Beyond ``x_end`` the wall continues as the straight tangent, so a bracketing
    search that probes past the end of the arc gets a sensible answer instead of
    a domain error.  That tangent continuation is also exactly the arc-plus-cone
    wall a conical nozzle has, so :class:`ConicalWall` is this class with a
    short arc.
    """

    throat_radius: float
    radius: float
    x_end: float | None = None

    def __post_init__(self) -> None:
        if self.throat_radius <= 0.0 or self.radius <= 0.0:
            raise ValueError("throat_radius and radius [m] must both be > 0")
        if self.x_end is not None and not (0.0 < self.x_end <= self.radius):
            raise ValueError("x_end must lie in (0, radius]")

    @classmethod
    def to_angle(
        cls, throat_radius: float, radius: float, angle: float
    ) -> "CircularArcWall":
        """The arc that turns the wall to ``angle`` [rad] and then goes straight."""
        if not (0.0 < angle < 0.5 * math.pi):
            raise ValueError("turn angle must lie in (0, pi/2) rad")
        return cls(throat_radius, radius, x_end=radius * math.sin(angle))

    @property
    def _x_limit(self) -> float:
        return self.radius if self.x_end is None else self.x_end

    def y(self, x: float) -> float:
        limit = self._x_limit
        if x <= limit:
            if abs(x) >= self.radius:
                raise ValueError("station x = %g m is off the throat arc" % x)
            return self.throat_radius + self.radius - math.sqrt(
                self.radius**2 - x**2
            )
        # straight tangent continuation
        y_end = self.throat_radius + self.radius - math.sqrt(
            self.radius**2 - limit**2
        )
        return y_end + (x - limit) * math.tan(self.angle(limit))

    def angle(self, x: float) -> float:
        limit = self._x_limit
        if x <= limit:
            return math.asin(x / self.radius)
        return math.asin(limit / self.radius)


@dataclass(frozen=True)
class ConicalWall:
    """A straight wall of fixed half-angle, y = y0 + x tan(alpha)."""

    y0: float
    half_angle: float

    def y(self, x: float) -> float:
        return self.y0 + x * math.tan(self.half_angle)

    def angle(self, x: float) -> float:
        return self.half_angle


# ---------------------------------------------------------------------------
# the contour
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# streamline tracing
# ---------------------------------------------------------------------------


class MeshField:
    """theta(x, y) sampled from a computed mesh, using the mesh's own topology.

    A scattered interpolator over the node cloud is the obvious thing to reach
    for and it is wrong here.  The wall and axis nodes sit exactly on the
    convex hull, so a linear scattered interpolant returns NaN along both
    boundaries at the first rounding error, and whatever fallback you bolt on
    then decides the answer precisely where the answer matters most -- a
    streamline traced along the wall wandered 40% of the radius off it before
    this class replaced that approach.

    The mesh is structured, so use the structure.  Every line is a C-
    characteristic ordered by increasing y, and successive lines march
    downstream, so for any height y the stations x_i(y) increase with i.  A
    query is then two interpolations: along y within the bracketing lines, and
    between them in x.
    """

    def __init__(self, mesh: Mesh):
        self._y = [np.array([p.y for p in line]) for line in mesh.lines]
        self._x = [np.array([p.x for p in line]) for line in mesh.lines]
        self._theta = [np.array([p.theta for p in line]) for line in mesh.lines]
        self._mach = [np.array([p.mach for p in line]) for line in mesh.lines]
        self.n_lines = len(mesh.lines)

    def _on_line(self, i: int, y: float) -> tuple[float, float, float]:
        """(x, theta, mach) where line ``i`` sits at height ``y``.

        y is clamped to the line's own range, so querying above the wall or
        below the axis returns the boundary value rather than an extrapolation.
        """
        ys = self._y[i]
        yc = min(max(y, float(ys[0])), float(ys[-1]))
        return (
            float(np.interp(yc, ys, self._x[i])),
            float(np.interp(yc, ys, self._theta[i])),
            float(np.interp(yc, ys, self._mach[i])),
        )

    def at(self, x: float, y: float) -> tuple[float, float]:
        """(theta [rad], mach [-]) at a point, clamped to the mesh."""
        lo, hi = 0, self.n_lines - 1
        if x <= self._on_line(0, y)[0]:
            _, theta, mach = self._on_line(0, y)
            return theta, mach
        if x >= self._on_line(hi, y)[0]:
            _, theta, mach = self._on_line(hi, y)
            return theta, mach
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self._on_line(mid, y)[0] <= x:
                lo = mid
            else:
                hi = mid
        x_lo, t_lo, m_lo = self._on_line(lo, y)
        x_hi, t_hi, m_hi = self._on_line(hi, y)
        span = x_hi - x_lo
        w = 0.0 if span <= 0.0 else (x - x_lo) / span
        return t_lo + w * (t_hi - t_lo), m_lo + w * (m_hi - m_lo)

    def theta(self, x: float, y: float) -> float:
        return self.at(x, y)[0]


def trace_streamline(
    mesh: Mesh,
    start: tuple[float, float],
    *,
    x_end: float | None = None,
    n_steps: int = 400,
) -> np.ndarray:
    """Integrate dy/dx = tan(theta) through a computed field.

    Any streamline of a supersonic field is a wall that would produce that
    field, so this is a contour generator as much as a diagnostic.  Tracing the
    streamline that starts *on* the wall must give the wall back, which is how
    ``tests/test_wall.py`` checks it.

    Parameters
    ----------
    mesh : Mesh
    start : (x, y) [m]
    x_end : float, optional
        Stop station; defaults to the furthest downstream wall node, which is
        the last station the mesh actually covers from axis to wall.
    n_steps : int
        RK4 steps.

    Returns
    -------
    ndarray, shape (n_steps + 1, 2)
        Columns are x and y [m].
    """
    field = MeshField(mesh)

    def slope(x: float, y: float) -> float:
        return math.tan(field.theta(x, y))

    x0, y0 = start
    x1 = max(p.x for p in mesh.wall_nodes) if x_end is None else float(x_end)
    if x1 <= x0:
        raise ValueError(
            "nothing to trace: start x = %g m is at or past the end station %g m"
            % (x0, x1)
        )
    h = (x1 - x0) / n_steps
    out = np.empty((n_steps + 1, 2))
    out[0] = (x0, y0)
    x, y = x0, y0
    for i in range(1, n_steps + 1):
        k1 = slope(x, y)
        k2 = slope(x + 0.5 * h, y + 0.5 * h * k1)
        k3 = slope(x + 0.5 * h, y + 0.5 * h * k2)
        k4 = slope(x + h, y + h * k3)
        y = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        x = x + h
        out[i] = (x, y)
    return out


# ---------------------------------------------------------------------------
# contour design
# ---------------------------------------------------------------------------

def analyse_nozzle(
    *,
    gamma: float,
    throat_radius: float,
    curvature_ratio: float,
    wall_angle: float,
    n_points: int = 40,
    wall_mach: float = 1.05,
    start_line: str = "characteristic",
    x_end_over_rt: float = 8.0,
    axisymmetric: bool = True,
    tol: float = 1e-11,
    max_iter: int = 40,
) -> "NozzleField":
    """Solve the flow in a **prescribed** nozzle: throat arc then straight cone.

    This is the analysis problem, and it is the part of phase 2 that carries no
    modelling assumption at all: the wall is given, so every node comes from a
    unit process with two genuine conditions.  The design problem -- choosing a
    wall to produce a specified exit -- is phase 3; see the note in
    :func:`core.moc.unit_process.wall_point_cancelling` for why it is not
    simply the same march with a different wall condition.

    ``start_line`` defaults to the C- characteristic.  ``"constant_x"`` is kept
    only so the difference can be measured -- it does not converge, see
    :class:`core.moc.initial_line.InitialLine`.

    Check :meth:`NozzleField.start_line_validity` on the result before
    believing it for a tight throat: the start line has to span the throat
    radius, and for R_tc/R_t of order 1 its axis end lands well outside where
    Sauer's small-disturbance series is valid.
    """
    transonic = SauerTransonic(
        gamma=gamma,
        throat_radius=throat_radius,
        curvature_ratio=curvature_ratio,
        axisymmetric=axisymmetric,
    )
    if start_line == "characteristic":
        start = transonic.initial_characteristic(n_points, wall_mach=wall_mach)
    elif start_line == "constant_x":
        start = transonic.initial_line(n_points, axis_mach=wall_mach)
    else:
        raise ValueError(
            "start_line must be 'characteristic' or 'constant_x', got %r" % start_line
        )
    arc = CircularArcWall.to_angle(
        throat_radius, transonic.radius_of_curvature, wall_angle
    )
    x_end = x_end_over_rt * throat_radius
    mesh = march(
        start,
        prescribed_wall(arc, axisymmetric=axisymmetric, tol=tol, max_iter=max_iter),
        stop=lambda line: line[-1].x >= x_end,
        axisymmetric=axisymmetric,
        tol=tol,
        max_iter=max_iter,
    )
    return NozzleField(
        mesh=mesh,
        wall=arc,
        transonic=transonic,
        start=start,
        throat_radius=throat_radius,
    )


@dataclass(frozen=True)
class NozzleField:
    """A solved flow field in a prescribed nozzle, with its own diagnostics."""

    mesh: Mesh
    wall: CircularArcWall
    transonic: SauerTransonic
    start: object
    throat_radius: float

    def mass_conservation_error(self) -> float:
        """Relative change in mass flux between the start line and the exit.

        The strongest global check available on a marched mesh: it needs no
        reference solution, and no error in the unit processes, the marching
        order, or the wall treatment leaves it unchanged.
        """
        first = mass_flux(self.mesh.lines[0], axisymmetric=self.mesh.axisymmetric)
        last = mass_flux(self.mesh.exit_line, axisymmetric=self.mesh.axisymmetric)
        return abs(last - first) / abs(first)

    def start_line_validity(self) -> dict[str, float]:
        """How far the transonic series was stretched to build the start line.

        Sauer is a *small*-disturbance solution.  The C- start line has to span
        the throat radius, and its axis end sits some way downstream, where the
        perturbation is largest.  A ``max_perturbation`` much above ~0.15 means
        the series is being evaluated well outside its derivation and the start
        line -- and so the whole mesh -- is only qualitatively right.  That is
        the regime :class:`core.moc.initial_line.KliegelLevineTransonic` exists
        to fix, and the reason it is stubbed with a citation rather than
        guessed.
        """
        nodes = self.mesh.lines[0]
        worst = 0.0
        for p in nodes:
            u, _ = self.transonic.perturbations(p.x, p.y)
            worst = max(worst, abs(u))
        return {
            "max_perturbation": worst,
            "axis_mach": nodes[0].mach,
            "wall_mach": nodes[-1].mach,
            "curvature_ratio": self.transonic.curvature_ratio,
        }

    def field(self) -> MeshField:
        """Interpolate theta and M anywhere in the mesh."""
        return MeshField(self.mesh)

    def wall_contour(self) -> Contour:
        """The prescribed wall, with the computed flow state along it."""
        return Contour.from_nodes(self.mesh.wall_nodes, self.throat_radius)

    def streamline(self, y_fraction: float, **kwargs) -> np.ndarray:
        """Trace the streamline crossing the start line at ``y_fraction`` of it.

        ``y_fraction = 1`` starts on the wall and must reproduce the wall.
        """
        nodes = self.mesh.lines[0]
        y0 = nodes[0].y + y_fraction * (nodes[-1].y - nodes[0].y)
        x0 = float(np.interp(y0, [p.y for p in nodes], [p.x for p in nodes]))
        return trace_streamline(self.mesh, (x0, y0), **kwargs)
