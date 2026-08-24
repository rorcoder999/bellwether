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
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from core import gasdynamics as gd
from core.moc.initial_line import SauerTransonic
from core.moc.kernel import Mesh, march, mass_flux, prescribed_wall
from core.moc.point import FlowPoint

__all__ = [
    "CircularArcWall",
    "ConicalWall",
    "Contour",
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


@dataclass(frozen=True)
class Contour:
    """A nozzle wall: coordinates plus the flow state along it.

    Phase 2 keeps this deliberately thin.  The contour *families* and the
    export interface (SU2, STEP, point cloud) are phase 3; this is the raw
    output of the MOC and the thing the mesh-convergence study measures.
    """

    x: np.ndarray
    y: np.ndarray
    theta: np.ndarray
    mach: np.ndarray
    throat_radius: float
    gamma: float

    @classmethod
    def from_nodes(
        cls, nodes: Sequence[FlowPoint], throat_radius: float
    ) -> "Contour":
        return cls(
            x=np.array([p.x for p in nodes]),
            y=np.array([p.y for p in nodes]),
            theta=np.array([p.theta for p in nodes]),
            mach=np.array([p.mach for p in nodes]),
            throat_radius=float(throat_radius),
            gamma=nodes[0].gamma,
        )

    def __len__(self) -> int:
        return len(self.x)

    @property
    def area_ratio(self) -> float:
        """Exit area over throat area [-]."""
        return float((self.y[-1] / self.throat_radius) ** 2)

    @property
    def length(self) -> float:
        """Axial length from the throat plane to the exit [m]."""
        return float(self.x[-1] - self.x[0])

    @property
    def exit_angle(self) -> float:
        """Wall angle at the exit [rad]."""
        return float(self.theta[-1])

    @property
    def max_wall_angle(self) -> float:
        return float(np.max(self.theta))

    def resample(self, n: int) -> "Contour":
        """Uniform-in-x resampling, so two meshes can be compared node by node."""
        xs = np.linspace(self.x[0], self.x[-1], n)
        return Contour(
            x=xs,
            y=np.interp(xs, self.x, self.y),
            theta=np.interp(xs, self.x, self.theta),
            mach=np.interp(xs, self.x, self.mach),
            throat_radius=self.throat_radius,
            gamma=self.gamma,
        )


# ---------------------------------------------------------------------------
# streamline tracing
# ---------------------------------------------------------------------------


def trace_streamline(
    mesh: Mesh,
    start: tuple[float, float],
    *,
    x_end: float | None = None,
    n_steps: int = 400,
) -> np.ndarray:
    """Integrate dy/dx = tan(theta) through a computed field.

    Parameters
    ----------
    mesh : Mesh
    start : (x, y) [m]
    x_end : float, optional
        Stop station; defaults to the furthest downstream node of the mesh.
    n_steps : int
        RK4 steps.

    Returns
    -------
    ndarray, shape (n_steps + 1, 2)
        The streamline.

    Notes
    -----
    theta is interpolated linearly over the node cloud, with a nearest-node
    fallback outside the convex hull -- the wall nodes sit exactly on the hull
    boundary, and a streamline traced along the wall would otherwise fall off
    it and return NaN at the first rounding error.
    """
    xs = np.array([p.x for line in mesh.lines for p in line])
    ys = np.array([p.y for line in mesh.lines for p in line])
    th = np.array([p.theta for line in mesh.lines for p in line])
    pts = np.column_stack([xs, ys])
    linear = LinearNDInterpolator(pts, th)
    nearest = NearestNDInterpolator(pts, th)

    def slope(x: float, y: float) -> float:
        value = float(linear(x, y))
        if not math.isfinite(value):
            value = float(nearest(x, y))
        return math.tan(value)

    x0, y0 = start
    x1 = float(np.max(xs)) if x_end is None else float(x_end)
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
    """
    transonic = SauerTransonic(
        gamma=gamma,
        throat_radius=throat_radius,
        curvature_ratio=curvature_ratio,
        axisymmetric=axisymmetric,
    )
    start = transonic.initial_line(n_points, axis_mach=wall_mach)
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

    def wall_contour(self) -> Contour:
        """The prescribed wall, with the computed flow state along it."""
        return Contour.from_nodes(self.mesh.wall_nodes, self.throat_radius)

    def streamline_contour(self, y_fraction: float, **kwargs) -> np.ndarray:
        """Trace the streamline through the start line at ``y_fraction`` of it.

        Any streamline of a computed field is a wall that would produce that
        field, so this is a contour generator as well as a diagnostic -- and
        tracing the one that starts *on* the wall must give the wall back,
        which is how :mod:`tests.test_wall` checks the tracer.
        """
        nodes = self.mesh.lines[0]
        y0 = nodes[0].y + y_fraction * (nodes[-1].y - nodes[0].y)
        return trace_streamline(self.mesh, (nodes[0].x, y0), **kwargs)
