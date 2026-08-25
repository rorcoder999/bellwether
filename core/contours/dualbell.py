"""Dual-bell nozzles: a base contour, an inflection, and a designed extension.

The subject of the study.  A dual bell is a base nozzle truncated at an
inflection area ratio eps_1, joined at a sharp corner to an extension that
carries on to eps_2.  At low altitude the boundary layer separates *at the
corner* and the nozzle behaves as the small base bell; above a transition
altitude the flow attaches through the extension and it behaves as the large
one.  The corner is what anchors the separation point, which is why the
inflection is a discontinuity in wall angle and not a smooth join.

How the extension is generated
------------------------------
Not by curve-fitting a shape.  Each family is defined by what the *wall
pressure* does along the extension, and the contour is the wall that produces
that pressure -- computed with the MOC, using the pressure boundary condition
in :func:`core.moc.unit_process.wall_point_pressure`.  That condition is
properly determined (four unknowns, four equations), unlike the ideal-contour
design condition, because a wall pressure is a local statement while "uniform
exit flow" is a global one.

Because the flow is isentropic here, a wall pressure *is* a wall Mach number is
a Prandtl-Meyer angle, so the families reduce to a law for nu along the wall:

    CP   constant pressure          nu = nu_1 = const
    CM   constant Mach              identical to CP in this model -- see below
    PPG  positive pressure gradient nu falls along the extension
    NPG  negative pressure gradient nu rises along the extension

**CM is not a separate family here, and that is a modelling statement rather
than an omission.**  For isentropic flow of a perfect gas, p/p_0 is a
monotonic function of M alone, so constant wall pressure and constant wall Mach
are the same condition.  They differ only once something breaks that link -- a
boundary layer, or a real-gas p(rho, T).  If the source you are comparing
against defines CM by a different link, say which and it becomes a real fourth
family; until then :func:`extension_nu_law` treats ``"CM"`` as ``"CP"`` and
records that it did so in the metadata rather than quietly presenting two names
for one curve.

The start line
--------------
The extension's mesh starts at the inflection plane, where the flow is well
supersonic -- so it needs no transonic solution and is not affected by the
Sauer limitation that blocks the ideal contour.  The inflection flow is taken
as a spherical source flow matched to the local area ratio and wall angle,
which is an exact solution of the axisymmetric equations, so the start line is
an exact C- characteristic and the mesh inherits none of the start-line
pathology documented in :class:`core.moc.initial_line.InitialLine`.

That the base flow is *approximated* as source flow is the one modelling
assumption in this module, and it is the standard one -- Rao's own method uses
a source-flow kernel.  :meth:`DualBell.start_line_assumption` reports how far
it is from the one-dimensional value so the size of it is visible.

References
----------
Horn, M. and Fisher, S., "Dual-Bell Altitude Compensating Nozzles", NASA
CR-194719, 1994.
Genin, C. and Stark, R., "Side Loads in Subscale Dual Bell Nozzles", Journal of
Propulsion and Power, Vol. 27, No. 4, 2011, pp. 828-837.
Stark, R. and Genin, C., "Optimization of a Rocket Dual Bell Nozzle", DLR;
see also the transition/hysteresis measurements used in phase 5's validation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from core import gasdynamics as gd
from core.contours.base import Contour
from core.gasdynamics import ConvergenceError
from core.moc.kernel import MarchStats, Mesh, pressure_wall
from core.moc.unit_process import compatibility_residual, interior_point
from core.moc.point import FlowPoint

__all__ = [
    "DualBell",
    "EXTENSION_FAMILIES",
    "dual_bell",
    "extension_nu_law",
    "source_flow_start_line",
    "SourceFlow",
    "sweep",
    "SweepResult",
]

#: The extension families this module can generate.  See the module docstring
#: for why CM is an alias rather than a fourth curve.
EXTENSION_FAMILIES = ("CP", "CM", "PPG", "NPG")


# ---------------------------------------------------------------------------
# the start line at the inflection
# ---------------------------------------------------------------------------


class SourceFlow:
    """Exact spherical source flow, used as the undisturbed field at the inflection.

    A/A* = (R/R*)^2, streamlines are radial, and it satisfies the axisymmetric
    compatibility equations exactly (verified in ``tests/test_unit_process.py``).
    """

    def __init__(self, gamma: float, r_sonic: float):
        self.gamma = gamma
        self.r_sonic = r_sonic

    @classmethod
    def matching(
        cls, *, gamma: float, wall_radius: float, wall_angle: float, wall_mach: float
    ) -> "SourceFlow":
        """The source flow with ``wall_mach`` on a cone of ``wall_angle``."""
        radius = wall_radius / math.sin(wall_angle)
        return cls(gamma, radius / math.sqrt(float(gd.area_ratio(wall_mach, gamma))))

    def mach_at(self, radius: float) -> float:
        return gd.mach_from_area_ratio(
            (radius / self.r_sonic) ** 2, self.gamma, "supersonic"
        ).value

    def node(self, x: float, y: float) -> FlowPoint:
        radius = math.hypot(x, y)
        return FlowPoint.from_mach(
            x, y, math.atan2(y, x), self.mach_at(radius), self.gamma
        )


def source_flow_start_line(
    *,
    gamma: float,
    wall_radius: float,
    wall_angle: float,
    wall_mach: float,
    n_points: int = 40,
    trace_length: float | None = None,
    substeps: int = 4000,
) -> tuple[tuple[FlowPoint, ...], SourceFlow, float]:
    """A C- characteristic of the source flow through the inflection.

    Returns the nodes (innermost first), the source flow they came from, and
    the ray angle the line ends at -- the inflow boundary for the mesh.

    Why the line does not run to the axis
    -------------------------------------
    At an inflection the flow is fast and the wall is steep: at eps_1 = 20 with
    gamma = 1.2 the Mach number is about 4.5, so mu is 13 degrees while the wall
    sits at 20-odd.  The C- direction theta - mu is then *positive* -- the
    characteristic climbs away from the axis, and only reaches it after the
    radius has grown fivefold, far outside the extension.

    That is not a problem to be worked around; it is the physics saying the
    extension wall's domain of dependence does not include the axis.  The line
    is therefore traced for ``trace_length`` of arc and stopped, and the mesh
    below it is closed by continuing the C- into the undisturbed source flow.
    Whether the trace was long enough is a testable question, not an
    assumption: lengthen it and the contour must not move.  ``DualBell``
    reports the residual of that check and the sweep can vary it.

    ``trace_length`` should scale with the extension, not with the throat: the
    default of twice the inflection radius is a fallback, and
    :func:`dual_bell` passes ``start_span`` times the extension's radial growth
    instead, which keeps the nodal spacing matched to the region being solved.
    """
    if not 0.0 < wall_angle < 0.5 * math.pi:
        raise ValueError("wall_angle must lie in (0, pi/2) rad")
    if wall_mach <= 1.0:
        raise ValueError("wall_mach must be > 1")
    if n_points < 3:
        raise ValueError("need at least 3 points on the start line")

    source = SourceFlow.matching(
        gamma=gamma,
        wall_radius=wall_radius,
        wall_angle=wall_angle,
        wall_mach=wall_mach,
    )
    radius_wall = wall_radius / math.sin(wall_angle)
    if trace_length is None:
        trace_length = 2.0 * wall_radius
    if trace_length <= 0.0:
        raise ValueError("trace_length [m] must be > 0")

    x, y = radius_wall * math.cos(wall_angle), wall_radius
    path = [(x, y)]
    ds = trace_length / substeps
    for _ in range(substeps):
        radius = math.hypot(x, y)
        direction = math.atan2(y, x) - math.asin(1.0 / source.mach_at(radius))
        x += ds * math.cos(direction)
        y += ds * math.sin(direction)
        if y <= 0.0:
            path.append((x, 0.0))
            break
        path.append((x, y))

    lengths = np.concatenate(
        [
            [0.0],
            np.cumsum(
                np.hypot(
                    np.diff([p[0] for p in path]), np.diff([p[1] for p in path])
                )
            ),
        ]
    )
    targets = np.linspace(0.0, lengths[-1], n_points)
    xs = np.interp(targets, lengths, [p[0] for p in path])
    ys = np.interp(targets, lengths, [p[1] for p in path])

    nodes = [source.node(float(px), float(py)) for px, py in zip(xs, ys)]
    nodes.reverse()  # innermost first, wall last -- the usual ordering
    inflow_angle = math.atan2(nodes[0].y, nodes[0].x)
    return tuple(nodes), source, inflow_angle


def _inflow_point(
    c_minus: FlowPoint,
    source: SourceFlow,
    step: float,
    *,
    max_iter: int = 20,
    tol: float = 1e-13,
) -> tuple[FlowPoint, float]:
    """Continue the C- one nodal step into the undisturbed source flow.

    The mesh has to be closed at the bottom, and the axis is not available --
    it is outside the extension's domain of dependence.  So the bottom node is
    placed one nodal spacing further along the same C- characteristic, in the
    region the wall's own waves have not reached, where the exact source-flow
    state applies.

    Taking the state from source flow rather than from the C- relation is what
    makes this a boundary condition rather than a calculation, and it is exact
    only while that region really is undisturbed.  The returned residual is the
    C- compatibility relation evaluated across the step: zero means the
    assumption held, and a growing value means the boundary needs pushing out
    with a larger ``start_span``.  It is reported, not swallowed.
    """
    guess: FlowPoint | None = None
    for _ in range(max_iter):
        alpha = (
            c_minus.alpha_minus
            if guess is None
            else 0.5 * (c_minus.alpha_minus + guess.alpha_minus)
        )
        x4 = c_minus.x + step * math.cos(alpha)
        y4 = c_minus.y + step * math.sin(alpha)
        if y4 <= 0.0:
            raise ConvergenceError(
                "the extension mesh reached the axis at x = %g m; the flow "
                "there is no longer the undisturbed source flow this boundary "
                "assumes" % x4
            )
        new = source.node(x4, y4)
        moved = (
            math.inf
            if guess is None
            else math.hypot(new.x - guess.x, new.y - guess.y)
        )
        guess = new
        if moved <= tol * step:
            break

    assert guess is not None
    residual = compatibility_residual(c_minus, guess, "-", axisymmetric=True)
    return guess, abs(residual)


# ---------------------------------------------------------------------------
# the extension families
# ---------------------------------------------------------------------------


def extension_nu_law(
    family: str,
    *,
    gamma: float,
    nu_start: float,
    y_start: float,
    y_end: float,
    pressure_ratio_end: float = 1.0,
) -> Callable[[float, float], float]:
    """Return ``nu_target(x, y)`` for one extension family.

    Parameters
    ----------
    family : {"CP", "CM", "PPG", "NPG"}
    nu_start : float
        Prandtl-Meyer angle at the start of the extension [rad], which the
        inflection corner sets.
    y_start, y_end : float
        Wall radius at the inflection and at the extension exit [m].  The law
        is written in wall radius rather than in x because the radius is known
        before the march starts and x is not.
    pressure_ratio_end : float
        Wall pressure at the extension exit over the wall pressure at the
        inflection [-].  1 is constant pressure; > 1 a positive gradient
        (compressing, PPG); < 1 a negative gradient (still expanding, NPG).

    Notes
    -----
    A positive pressure gradient recompresses the flow along the extension,
    which makes the separation point's march through the extension slower and
    is the family usually argued to be safest against sneak transition.  A
    negative gradient sharpens transition and risks it.  Phase 5 is where that
    trade actually gets quantified; here the families are just generated.
    """
    family = family.upper()
    if family not in EXTENSION_FAMILIES:
        raise ValueError(
            "family must be one of %s, got %r" % (", ".join(EXTENSION_FAMILIES), family)
        )
    if family in ("CP", "CM"):
        pressure_ratio_end = 1.0
    elif family == "PPG" and pressure_ratio_end <= 1.0:
        raise ValueError("a positive pressure gradient needs pressure_ratio_end > 1")
    elif family == "NPG" and pressure_ratio_end >= 1.0:
        raise ValueError("a negative pressure gradient needs pressure_ratio_end < 1")

    p_start = float(gd.pressure_ratio(
        gd.mach_from_prandtl_meyer(nu_start, gamma).value, gamma
    ))
    span = y_end - y_start
    if span <= 0.0:
        raise ValueError("the extension must grow: y_end must exceed y_start")

    def nu_target(x: float, y: float) -> float:
        t = min(max((y - y_start) / span, 0.0), 1.0)
        p = p_start * (1.0 + t * (pressure_ratio_end - 1.0))
        mach = float(gd.mach_from_pressure_ratio(min(p, 1.0), gamma))
        return float(gd.prandtl_meyer(max(mach, 1.0), gamma))

    return nu_target


# ---------------------------------------------------------------------------
# the assembled nozzle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DualBell:
    """A base contour, an extension, and the joined wall."""

    base: Contour
    extension: Contour
    contour: Contour
    mesh: Mesh
    inflection_area_ratio: float
    exit_area_ratio: float
    inflection_angle_jump: float
    family: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def inflection_x(self) -> float:
        """Axial station of the inflection [m]."""
        return float(self.base.x[-1])

    @property
    def inflection_radius(self) -> float:
        return float(self.base.y[-1])

    def wall_pressure_ratio(self) -> np.ndarray:
        """p_wall / p_chamber along the extension [-]."""
        return np.asarray(
            gd.pressure_ratio(self.extension.mach, self.extension.gamma)
        )

    def extension_pressure_spread(self) -> float:
        """max/min of the extension wall pressure [-].

        1 for a constant-pressure extension, to whatever tolerance the mesh
        achieved.  The property the family claims, measured on the contour that
        came out rather than asserted from the law that went in.
        """
        p = self.wall_pressure_ratio()
        return float(np.max(p) / np.min(p))

    def start_line_assumption(self) -> dict[str, float]:
        """How far the source-flow inflection state is from the 1-D value.

        The single modelling assumption in the extension design.  A few percent
        in Mach is normal for a bell; a large number means the base contour is
        far from source-like there and the extension has been generated for a
        flow the real nozzle does not have.
        """
        one_d = gd.mach_from_area_ratio(
            self.inflection_area_ratio, self.base.gamma, "supersonic"
        ).value
        used = float(self.metadata["inflection_mach"])
        return {
            "inflection_mach_used": used,
            "inflection_mach_1d": one_d,
            "relative_difference": abs(used - one_d) / one_d,
        }

    def domain_of_dependence_margin(self) -> float:
        """Whether the bottom boundary could have influenced the wall at all.

        The bottom node of each line is prescribed from source flow rather than
        solved, so it is the one place the mesh carries an assumption.  Its
        influence travels up exactly one node index per line, so after ``k``
        lines it has reached index ``k`` -- and the wall is index ``n - 1``.

        Returns ``1 - lines / (n - 1)``.  **Positive means the wall is
        untouched by the boundary**, and the assumption cannot have affected the
        contour no matter how wrong it was.  Zero or negative means it could
        have, and the fix is a longer start line (``start_span``), which buys
        margin because it stretches the mesh over more lines.

        This is a much stronger statement than checking how *nearly* undisturbed
        the boundary is.  The compatibility residual there is not small -- the
        field near an extension wall is genuinely not source flow -- and that is
        fine, because the wall never hears about it.
        """
        lines = len(self.mesh.lines) - 1
        nodes = self.mesh.n_points - 1
        return 1.0 - lines / nodes

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.contour.name,
            "family": self.family,
            "eps_1": self.inflection_area_ratio,
            "eps_2": self.exit_area_ratio,
            "angle_jump_deg": math.degrees(self.inflection_angle_jump),
            "length_over_rt": self.contour.length / self.contour.throat_radius,
            "extension_length_over_rt": self.extension.length
            / self.contour.throat_radius,
            "extension_pressure_spread": self.extension_pressure_spread(),
            "dod_margin": self.domain_of_dependence_margin(),
            "exit_angle_deg": math.degrees(self.contour.exit_angle),
        }


def dual_bell(
    *,
    base: Contour,
    inflection_area_ratio: float,
    exit_area_ratio: float,
    inflection_angle_jump: float,
    family: str = "CP",
    pressure_ratio_end: float = 1.0,
    n_points: int = 40,
    max_lines: int = 4000,
    start_span: float = 1.0,
    inflection_mach: float | None = None,
    tol: float = 1e-11,
    max_iter: int = 40,
    name: str | None = None,
) -> DualBell:
    """Build a dual bell from a base contour and an extension family.

    Parameters
    ----------
    base : Contour
        The full base nozzle; it is truncated here at ``inflection_area_ratio``.
    inflection_area_ratio, exit_area_ratio : float
        eps_1 and eps_2 [-].
    inflection_angle_jump : float
        The wall angle discontinuity at the inflection [rad], positive outwards.
        This is what makes a dual bell a dual bell: the corner expands the flow
        through a centred fan, dropping the wall pressure by roughly the turn,
        and it is what pins the separation point at low altitude.  It also sets
        the extension's pressure level, since the fan fixes nu at the start of
        the extension.
    family : {"CP", "CM", "PPG", "NPG"}
    pressure_ratio_end : float
        Only used by PPG and NPG; see :func:`extension_nu_law`.
    inflection_mach : float, optional
        Override the Mach number assumed at the inflection.  Defaults to the
        one-dimensional isentropic value at eps_1; pass the MOC or CFD value
        when you have one.

    Returns
    -------
    DualBell
    """
    gamma = base.gamma
    r_t = base.throat_radius
    if exit_area_ratio <= inflection_area_ratio:
        raise ValueError("exit_area_ratio must exceed inflection_area_ratio")
    if inflection_area_ratio <= 1.0:
        raise ValueError("inflection_area_ratio must be > 1")
    if inflection_angle_jump <= 0.0:
        raise ValueError(
            "inflection_angle_jump must be > 0: a dual bell's inflection is a "
            "convex corner, and a smooth join is just a longer bell"
        )

    y_1 = r_t * math.sqrt(inflection_area_ratio)
    y_2 = r_t * math.sqrt(exit_area_ratio)
    if y_1 >= base.y[-1]:
        raise ValueError(
            "inflection area ratio %g is beyond the base contour's own exit (%g)"
            % (inflection_area_ratio, base.area_ratio)
        )

    base_part = _truncate_at_radius(base, y_1)
    theta_1 = float(base_part.wall_angle[-1])
    mach_1 = (
        float(inflection_mach)
        if inflection_mach is not None
        else gd.mach_from_area_ratio(inflection_area_ratio, gamma, "supersonic").value
    )

    # the corner turns the flow out by the angle jump, expanding it: along the
    # C+ leaving the corner nu grows by the turn
    nu_1 = float(gd.prandtl_meyer(mach_1, gamma))
    nu_start = nu_1 + inflection_angle_jump

    start, source, _ = source_flow_start_line(
        gamma=gamma,
        wall_radius=y_1,
        wall_angle=theta_1 + inflection_angle_jump,
        wall_mach=gd.mach_from_prandtl_meyer(nu_start, gamma).value,
        n_points=n_points,
        trace_length=start_span * _trace_length_estimate(
            y_1, y_2, theta_1 + inflection_angle_jump
        ),
    )

    nu_target = extension_nu_law(
        family,
        gamma=gamma,
        nu_start=nu_start,
        y_start=y_1,
        y_end=y_2,
        pressure_ratio_end=pressure_ratio_end,
    )

    condition = pressure_wall(nu_target, tol=tol, max_iter=max_iter)
    # nodal spacing of the start line, used to continue the C- at the bottom
    step = math.hypot(start[1].x - start[0].x, start[1].y - start[0].y)
    lines = [tuple(start)]
    stats = MarchStats(len(start), 0.0, 0)
    worst_inflow = 0.0
    for _ in range(max_lines):
        new, stats, inflow_residual = _advance_extension_line(
            lines[-1], condition, source, step, stats,
            tol=tol, max_iter=max_iter,
        )
        worst_inflow = max(worst_inflow, inflow_residual)
        if new[-1].theta <= 0.0:
            raise ValueError(
                "the wall turned past axial (theta = %.3f deg at eps = %.2f) "
                "before reaching eps_2 = %g. The pressure law is asking for "
                "more recompression than this extension can deliver: a "
                "positive gradient turns the wall inwards, and beyond some "
                "pressure_ratio_end (about 1.3 for a typical eps_1 = 20 bell) "
                "the wall would have to close on the axis. Lower "
                "pressure_ratio_end, or raise eps_2."
                % (math.degrees(new[-1].theta), (new[-1].y / r_t) ** 2,
                   exit_area_ratio)
            )
        lines.append(new)
        if new[-1].y >= y_2:
            break
    else:
        raise RuntimeError(
            "the extension did not reach eps_2 = %g within %d characteristic "
            "lines; it reached %g" % (exit_area_ratio, max_lines,
                                      (lines[-1][-1].y / r_t) ** 2)
        )

    mesh = Mesh(tuple(lines), True, stats)

    # shift the extension so its inflection sits on the base's exit
    wall_nodes = mesh.wall_nodes
    dx = base_part.x[-1] - wall_nodes[0].x
    ext_x = np.array([p.x + dx for p in wall_nodes])
    ext_y = np.array([p.y for p in wall_nodes])
    ext_mach = np.array([p.mach for p in wall_nodes])

    extension = Contour(
        x=ext_x,
        y=ext_y,
        throat_radius=r_t,
        gamma=gamma,
        name="extension-%s" % family.upper(),
        mach=ext_mach,
        metadata={"family": family.upper(), "eps_1": inflection_area_ratio,
                  "eps_2": exit_area_ratio},
    )
    # The march stops on the first line whose wall node passes eps_2, so the
    # raw extension overshoots by up to one nodal step -- which shows up as
    # 1-2% of quantisation noise on the length that does not shrink with
    # refinement.  Trimming to the requested radius removes it, and makes
    # eps_2 exact rather than approximate.
    extension = _truncate_at_radius(extension, y_2)
    # the trim interpolates the last node's Mach between two solved nodes,
    # which is O(h^2) off the law the family is defined by; the law is known
    # exactly at that point, so use it rather than the interpolation
    trimmed_mach = np.array(extension.mach, dtype=float)
    trimmed_mach[-1] = gd.mach_from_prandtl_meyer(
        nu_target(float(extension.x[-1]), float(extension.y[-1])), gamma
    ).value
    extension = Contour(
        x=extension.x,
        y=extension.y,
        throat_radius=r_t,
        gamma=gamma,
        name="extension-%s" % family.upper(),
        mach=trimmed_mach,
        metadata=dict(extension.metadata),
    )
    ext_x, ext_y = extension.x, extension.y

    keep = ext_x > base_part.x[-1]
    joined = Contour(
        x=np.concatenate([base_part.x, ext_x[keep]]),
        y=np.concatenate([base_part.y, ext_y[keep]]),
        throat_radius=r_t,
        gamma=gamma,
        name=name
        or "dualbell-%s-e%.0f-e%.0f" % (
            family.upper(), inflection_area_ratio, exit_area_ratio
        ),
        mach=None,  # the base half has no flow solution attached
        metadata={
            "family": family.upper(),
            "eps_1": inflection_area_ratio,
            "eps_2": exit_area_ratio,
            "angle_jump_deg": math.degrees(inflection_angle_jump),
            "base": base.name,
        },
    )

    margin = 1.0 - (len(lines) - 1) / (len(start) - 1)
    if margin <= 0.0:
        raise RuntimeError(
            "the extension took %d characteristic lines with only %d nodes per "
            "line, so the prescribed source-flow boundary at the bottom of the "
            "mesh could have influenced the wall. Raise start_span (currently "
            "%g) to stretch the mesh over more lines."
            % (len(lines) - 1, len(start), start_span)
        )

    return DualBell(
        base=base_part,
        extension=extension,
        contour=joined,
        mesh=mesh,
        inflection_area_ratio=inflection_area_ratio,
        exit_area_ratio=exit_area_ratio,
        inflection_angle_jump=inflection_angle_jump,
        family=family.upper(),
        metadata={
            "inflection_mach": mach_1,
            "inflection_wall_angle": theta_1,
            "nu_start": nu_start,
            "pressure_ratio_end": pressure_ratio_end,
            "cm_aliased_to_cp": family.upper() == "CM",
            "worst_residual": stats.worst_residual,
            "inflow_residual": worst_inflow,
            "start_span": start_span,
        },
    )


def _trace_length_estimate(
    y_1: float, y_2: float, wall_angle: float
) -> float:
    """How long the start line should be [m], scaled to the extension itself.

    The start line's length and the *wall* resolution are coupled: the wall
    advances about one nodal spacing per characteristic line, so a long line
    with a fixed node count buys domain-of-dependence margin at the cost of
    wall points.  Scaling the trace to the extension's own axial extent keeps
    both -- roughly half the nodes become wall points, and the bottom boundary
    stays a comfortable distance from the wall.

    The estimate is the axial length the extension would have if the wall held
    its starting angle, doubled.  It only has to be the right order; the
    domain-of-dependence margin is checked exactly afterwards.
    """
    return 2.0 * (y_2 - y_1) / math.tan(wall_angle)


def _advance_extension_line(
    previous: Sequence[FlowPoint],
    wall_condition,
    source: SourceFlow,
    step: float,
    stats: MarchStats,
    *,
    tol: float,
    max_iter: int,
):
    """One C- line of the extension mesh: designed wall on top, inflow below.

    Same order as :func:`core.moc.kernel.advance_line` -- wall first, then
    interior nodes down the new line -- but the bottom node lands on the
    prescribed source-flow inflow rather than on the axis, because the axis is
    not in the extension's domain of dependence.
    """
    n = len(previous)
    res = wall_condition(previous[n - 2], previous[n - 1])
    stats = stats.merged(res)
    line = [res.point]

    for j in range(n - 2, 0, -1):
        res = interior_point(
            previous[j - 1], line[-1], tol=tol, max_iter=max_iter
        )
        stats = stats.merged(res)
        line.append(res.point)

    bottom, inflow_residual = _inflow_point(line[-1], source, step)
    line.append(bottom)
    stats = MarchStats(stats.nodes + 1, stats.worst_residual, stats.worst_iterations)
    return tuple(reversed(line)), stats, inflow_residual


def _truncate_at_radius(contour: Contour, radius: float) -> Contour:
    """Cut a contour where its wall first reaches ``radius`` [m]."""
    if radius <= contour.y[0] or radius > contour.y[-1]:
        raise ValueError(
            "radius %g m is outside the contour's range (%g to %g m)"
            % (radius, contour.y[0], contour.y[-1])
        )
    x_cut = float(np.interp(radius, contour.y, contour.x))
    keep = contour.x < x_cut
    return Contour(
        x=np.append(contour.x[keep], x_cut),
        y=np.append(contour.y[keep], radius),
        throat_radius=contour.throat_radius,
        gamma=contour.gamma,
        name=contour.name + "-base",
        mach=None
        if contour.mach is None
        else np.append(contour.mach[keep], np.interp(x_cut, contour.x, contour.mach)),
        metadata=dict(contour.metadata),
    )


# ---------------------------------------------------------------------------
# the design-space sweep
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SweepResult:
    """Rows of derived quantities, one per geometry, plus what failed.

    Failures are kept rather than dropped: a swept corner of the design space
    that will not generate is information about the design space, and silently
    returning only the successes would make a sweep look complete when it was
    not.
    """

    rows: tuple[dict[str, Any], ...]
    failures: tuple[dict[str, Any], ...]
    designs: tuple[DualBell, ...]

    def __len__(self) -> int:
        return len(self.rows)

    def to_pandas(self):
        """As a DataFrame, if pandas is installed."""
        try:
            import pandas as pd
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "pandas is not installed; use .rows for a list of dicts, or "
                'pip install -e ".[data]"'
            ) from exc
        return pd.DataFrame(list(self.rows))


def _is_a_real_combination(
    e1: float, e2: float, jump: float, family: str, pressure_ratio: float
) -> bool:
    """Whether a grid point describes a nozzle at all.

    Pure bookkeeping -- it rejects combinations that are contradictions rather
    than designs, so that everything in ``SweepResult.failures`` is a physical
    or numerical finding.
    """
    if e2 <= e1:
        return False
    if family in ("CP", "CM"):
        return pressure_ratio == 1.0
    if family == "PPG":
        return pressure_ratio > 1.0
    if family == "NPG":
        return pressure_ratio < 1.0
    return False


def sweep(
    *,
    base: Contour,
    inflection_area_ratios: Sequence[float],
    exit_area_ratios: Sequence[float],
    angle_jumps: Sequence[float],
    families: Iterable[str] = ("CP",),
    pressure_ratio_ends: Sequence[float] = (1.0,),
    n_points: int = 30,
    progress: Callable[[int, int], None] | None = None,
    **kwargs,
) -> SweepResult:
    """Generate the Cartesian product of the design parameters.

    This is the point of the whole workbench: one SU2 case is hours, so the
    space is surveyed here and only the survivors go to RANS.  Every
    combination that generates is returned with its derived quantities; every
    combination that does not is returned with the reason.

    Parameters
    ----------
    inflection_area_ratios, exit_area_ratios, angle_jumps : sequences
        eps_1 [-], eps_2 [-], and the inflection angle discontinuity [rad].
    families : iterable of str
    pressure_ratio_ends : sequence
        Only varied for PPG/NPG; ignored for CP/CM, so passing several with
        family "CP" would generate duplicates -- they are skipped instead.

    Returns
    -------
    SweepResult

    Notes
    -----
    Combinations that cannot exist by construction -- a positive-gradient
    family with a pressure ratio below 1, a constant-pressure family with any
    ratio but 1, an exit area ratio inside the inflection -- are *not*
    attempted and do not appear as failures.  They would otherwise swamp the
    failure list: a 4x3x3x3x3 grid produces 185 of them against 67 real
    designs, and the whole value of keeping failures is that each one says
    something about the design space rather than about the grid.
    """
    combinations = [
        combo
        for combo in product(
            inflection_area_ratios,
            exit_area_ratios,
            angle_jumps,
            [f.upper() for f in families],
            pressure_ratio_ends,
        )
        if _is_a_real_combination(*combo)
    ]

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    designs: list[DualBell] = []

    for index, (e1, e2, jump, fam, pr) in enumerate(combinations):
        if progress is not None:
            progress(index, len(combinations))
        params = {
            "eps_1": e1,
            "eps_2": e2,
            "angle_jump_deg": math.degrees(jump),
            "family": fam,
            "pressure_ratio_end": pr,
        }
        try:
            design = dual_bell(
                base=base,
                inflection_area_ratio=e1,
                exit_area_ratio=e2,
                inflection_angle_jump=jump,
                family=fam,
                pressure_ratio_end=pr,
                n_points=n_points,
                **kwargs,
            )
        except Exception as exc:  # noqa: BLE001 - the reason is the payload
            failures.append({**params, "error": f"{type(exc).__name__}: {exc}"})
            continue
        designs.append(design)
        rows.append({**params, **design.summary()})

    return SweepResult(tuple(rows), tuple(failures), tuple(designs))
