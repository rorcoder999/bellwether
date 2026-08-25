"""Marching the characteristic mesh downstream from the start line.

Scheme
------
The mesh advances one **C- line at a time, computed from the wall down to the
axis**.  Lines are always stored axis-first.  Given a data line ``P[0..n-1]``,
the next line ``Q`` is built in the order

    Q[n-1]  = wall condition applied to P[n-2]       (C+ arriving at the wall)
    Q[j]    = interior_point(P[j-1], Q[j+1])         (C+ from below-left,
                                                      C- from above on Q)
    Q[0]    = axis_point(Q[1])                       (C- reaching the axis)

so ``Q`` is a C- characteristic running from the wall down to the axis.  Every
node of ``P`` is used exactly once except ``P[n-1]``, the previous wall node,
whose C+ leaves the domain immediately.  The node count is constant, so the
mesh does not thin out as it marches -- unlike the triangular meshes in the
textbooks, which lose resolution exactly where a nozzle contour needs it most.

The direction matters, and getting it the other way round is not a stylistic
choice -- it is a bug with no symptom except a wrong contour.  Marching C+
lines up from the axis makes each new line start one *axis* step downstream, so
the wall advances by a whole line's worth of x per line: with 25 nodes and a
2:1 throat, the first line lands past the end of the throat arc and the entire
expansion region is represented by a single wall node.  Marching C- lines down
from the wall instead advances the wall by one *nodal* spacing per line, which
puts the resolution where the contour is, and is also the direction the physics
runs: in the expansion region the waves originate at the wall.

What the mesh is for
--------------------
Two boundary conditions can terminate a line at the wall, and they are not
equally well posed:

* :func:`prescribed_wall` -- the analysis problem.  The wall shape is known, it
  supplies theta, and nothing is assumed.
* :func:`cancelling_wall` -- the design problem.  See the discussion in
  :func:`core.moc.unit_process.wall_point_cancelling`; it carries a first-order
  closure, which is why :mod:`core.moc.wall` runs a mesh-convergence study
  rather than trusting a single mesh.

Conservation
------------
:func:`mass_flux` integrates rho (V.n) dA across any line of nodes.  Comparing
the start line against the exit line is the strongest global check available on
the mesh: it uses no reference solution, and no error in the unit processes,
the marching order, or the wall treatment leaves it unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

from core import gasdynamics as gd
from core.moc.initial_line import InitialLine
from core.moc.point import FlowPoint
from core.moc.unit_process import (
    UnitProcessResult,
    WallGeometry,
    axis_point,
    interior_point,
    wall_point,
    wall_point_cancelling,
    wall_point_pressure,
)

__all__ = [
    "Mesh",
    "MarchStats",
    "WallCondition",
    "prescribed_wall",
    "cancelling_wall",
    "pressure_wall",
    "advance_line",
    "march",
    "mass_flux",
]

#: A wall condition closes a line: given the last interior node and the wall
#: node of the previous line, it returns the new wall node.
WallCondition = Callable[[FlowPoint, FlowPoint], UnitProcessResult]


@dataclass(frozen=True)
class MarchStats:
    """Convergence evidence for a whole mesh (rule 6, aggregated).

    ``worst_residual`` is the largest unit-process residual anywhere in the
    mesh and ``worst_iterations`` the largest corrector count.  A mesh whose
    worst residual is at tolerance but whose worst iteration count is at the
    cap is a mesh that is about to fail, and only the pair says so.
    """

    nodes: int
    worst_residual: float
    worst_iterations: int

    def merged(self, res: UnitProcessResult) -> "MarchStats":
        return MarchStats(
            self.nodes + 1,
            max(self.worst_residual, res.residual),
            max(self.worst_iterations, res.iterations),
        )


@dataclass(frozen=True)
class Mesh:
    """A computed characteristic mesh: a tuple of C+ lines, axis to wall."""

    lines: tuple[tuple[FlowPoint, ...], ...]
    axisymmetric: bool
    stats: MarchStats

    @property
    def gamma(self) -> float:
        return self.lines[0][0].gamma

    @property
    def n_points(self) -> int:
        return len(self.lines[0])

    @property
    def wall_nodes(self) -> tuple[FlowPoint, ...]:
        """The outermost node of each line -- the wall, in march order."""
        return tuple(line[-1] for line in self.lines)

    @property
    def axis_nodes(self) -> tuple[FlowPoint, ...]:
        return tuple(line[0] for line in self.lines)

    @property
    def exit_line(self) -> tuple[FlowPoint, ...]:
        return self.lines[-1]

    def exit_uniformity(self) -> dict[str, float]:
        """How close the last line is to uniform parallel flow.

        For a contour designed to give a uniform exit these should all be near
        zero; they are the honest measure of whether the straightening section
        finished its job, and they feed the phase-3 ideal-contour tests.
        """
        line = self.exit_line
        machs = [p.mach for p in line]
        thetas = [p.theta for p in line]
        return {
            "mach_mean": float(np.mean(machs)),
            "mach_spread": max(machs) - min(machs),
            "theta_max_abs": max(abs(t) for t in thetas),
        }


def prescribed_wall(wall: WallGeometry, **kwargs) -> WallCondition:
    """Close each line on a known wall shape (the analysis problem)."""

    def condition(c_plus: FlowPoint, previous_wall: FlowPoint) -> UnitProcessResult:
        return wall_point(c_plus, wall, **kwargs)

    return condition


def cancelling_wall(**kwargs) -> WallCondition:
    """Close each line on a wall being designed to cancel the wave."""

    def condition(c_plus: FlowPoint, previous_wall: FlowPoint) -> UnitProcessResult:
        return wall_point_cancelling(c_plus, previous_wall, **kwargs)

    return condition


def pressure_wall(nu_target, **kwargs) -> WallCondition:
    """Close each line on a wall designed to follow a prescribed pressure law.

    The well-posed design condition -- see
    :func:`core.moc.unit_process.wall_point_pressure`.  This is what generates
    the dual-bell extension families.
    """

    def condition(c_plus: FlowPoint, previous_wall: FlowPoint) -> UnitProcessResult:
        return wall_point_pressure(c_plus, previous_wall, nu_target, **kwargs)

    return condition


def advance_line(
    previous: Sequence[FlowPoint],
    wall_condition: WallCondition,
    *,
    axisymmetric: bool = True,
    stats: MarchStats | None = None,
    **kwargs,
) -> tuple[tuple[FlowPoint, ...], MarchStats]:
    """Compute one new C- line from the line upstream of it, wall to axis.

    Returns the new line (stored axis-first) and the running statistics.  Node
    ``previous[-1]`` is deliberately unused: its C+ characteristic leaves the
    domain at the wall it already sits on.
    """
    n = len(previous)
    if n < 3:
        raise ValueError("a data line needs at least 3 nodes")
    stats = stats or MarchStats(0, 0.0, 0)

    res = wall_condition(previous[n - 2], previous[n - 1])
    stats = stats.merged(res)
    line = [res.point]  # built wall-first, reversed at the end

    for j in range(n - 2, 0, -1):
        res = interior_point(
            previous[j - 1], line[-1], axisymmetric=axisymmetric, **kwargs
        )
        stats = stats.merged(res)
        line.append(res.point)

    res = axis_point(line[-1], axisymmetric=axisymmetric, **kwargs)
    stats = stats.merged(res)
    line.append(res.point)
    return tuple(reversed(line)), stats


def march(
    initial: InitialLine | Sequence[FlowPoint],
    wall_condition: WallCondition,
    *,
    max_lines: int = 2000,
    stop: Callable[[tuple[FlowPoint, ...]], bool] | None = None,
    axisymmetric: bool = True,
    **kwargs,
) -> Mesh:
    """March the mesh downstream until ``stop`` says so or ``max_lines`` is hit.

    Parameters
    ----------
    initial : InitialLine or sequence of FlowPoint
        The start line, ordered axis -> wall.  Must be supersonic throughout
        and non-characteristic.
    wall_condition : WallCondition
        Usually :func:`prescribed_wall` or :func:`cancelling_wall`.
    stop : callable, optional
        Called with each newly computed line; marching stops when it returns
        True.  The line that triggered it *is* included in the mesh.

    Raises
    ------
    ConvergenceError
        Propagated from a unit process.  Marching does not swallow these: a
        mesh that failed halfway is not a mesh, and returning the good half
        would be the silent-failure mode rule 6 exists to prevent.
    """
    points = tuple(initial.points if isinstance(initial, InitialLine) else initial)
    lines = [points]
    stats = MarchStats(len(points), 0.0, 0)

    for _ in range(max_lines):
        new, stats = advance_line(
            lines[-1], wall_condition, axisymmetric=axisymmetric, stats=stats, **kwargs
        )
        lines.append(new)
        if stop is not None and stop(new):
            break

    return Mesh(tuple(lines), axisymmetric, stats)


def mass_flux(points: Iterable[FlowPoint], *, axisymmetric: bool = True) -> float:
    """Integral of rho (V.n) dA across a line of nodes [kg/s per rho0 a0].

    Non-dimensionalised by the stagnation density and stagnation speed of
    sound, so the number is comparable between any two lines of the same mesh
    but is not a physical mass flow until multiplied by rho0 a0.

    Each segment contributes its midpoint state times its own length and
    normal, so the estimate is second-order and does not care that the line is
    curved.  ``axisymmetric=False`` integrates per unit depth instead of around
    the axis.
    """
    nodes = list(points)
    if len(nodes) < 2:
        raise ValueError("need at least two nodes to integrate across")
    gamma = nodes[0].gamma
    total = 0.0
    for a, b in zip(nodes, nodes[1:]):
        dx = b.x - a.x
        dy = b.y - a.y
        dl = math.hypot(dx, dy)
        if dl == 0.0:
            continue
        # normal to the segment, pointing downstream for an axis->wall ordering
        nx, ny = dy / dl, -dx / dl
        theta_m = 0.5 * (a.theta + b.theta)
        mach_m = 0.5 * (a.mach + b.mach)
        y_m = 0.5 * (a.y + b.y)
        rho = float(gd.density_ratio(mach_m, gamma))
        speed = mach_m * math.sqrt(float(gd.temperature_ratio(mach_m, gamma)))
        v_n = speed * (math.cos(theta_m) * nx + math.sin(theta_m) * ny)
        width = 2.0 * math.pi * y_m if axisymmetric else 1.0
        total += rho * v_n * width * dl
    return total
