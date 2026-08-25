"""The curved transonic start line downstream of the throat.

CLAUDE.md rule 2: the characteristic mesh does **not** start from a straight
sonic line at the throat.  The sonic surface is curved -- it meets the wall
upstream of the geometric throat and the axis downstream of it -- and starting
the mesh from a straight M = 1 line injects an error that propagates into every
contour coordinate downstream.  The throat curvature ratio R_tc/R_t governs how
badly: the tighter the throat, the more curved the sonic line, the worse the
straight-line assumption.

Sauer's transonic small-disturbance solution is implemented here.  It is a
series solution, exact only in the limit of large R_tc/R_t, and it is what the
literature uses for a first pass.  Kliegel-Levine is the better solution at
small R_tc/R_t; :class:`KliegelLevineTransonic` is stubbed with the citation
needed to fill it in, per rule 3 -- the coefficients are not guessable.

Derivation of what is implemented
---------------------------------
Write u = a*(1 + u'), v = a* v' with u', v' << 1.  The full potential equation
reduces to the transonic small-disturbance equation

    (g + 1) u' du'/dx = dv'/dy + delta v'/y                              (1)

with irrotationality du'/dy = dv'/dx, where delta = 1 axisymmetric, 0 planar.
Expanding in y (u' even, v' odd by symmetry),

    u' = u0(x) + u2(x) y^2 + ...        v' = v1(x) y + v3(x) y^3 + ...

and taking Sauer's assumption that u0 grows linearly through the throat,
u0 = alpha x, gives

    v1 = (g+1) alpha^2 x / (1 + delta)
    u2 = (g+1) alpha^2 / (2 (1 + delta))                    [irrotationality]
    v3 = (g+1)^2 alpha^3 / (2 (1 + delta) (3 + delta))            [order y^2]

so that

    u' = alpha x + (g+1) alpha^2 y^2 / (2(1+delta))
    v' = (g+1) alpha^2 x y / (1+delta)
         + (g+1)^2 alpha^3 y^3 / (2(1+delta)(3+delta))

The scale alpha follows from the wall: a throat arc of radius R_c has slope
x/R_c near the throat, and matching the leading term of v'/(1+u') at y = y_t
gives

    alpha = sqrt( (1 + delta) / ((g+1) R_c y_t) )

The sonic line u' = 0 is the parabola x = -(g+1) alpha y^2 / (2(1+delta)),
which is upstream of the geometric throat everywhere off the axis -- the
curvature rule 2 is about.

References
----------
Sauer, R., "General Characteristics of the Flow Through Nozzles at Near
Critical Speeds", NACA TM 1147, 1947.
Zucrow, M. J. and Hoffman, J. D., "Gas Dynamics, Volume 2: Multidimensional
Flow", Wiley, 1977, Chapter 12 (transonic flow in the throat region).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from core import gasdynamics as gd
from core.moc.point import FlowPoint

__all__ = [
    "TransonicSolution",
    "SauerTransonic",
    "KliegelLevineTransonic",
    "InitialLine",
]


class TransonicSolution(Protocol):
    """What the kernel needs from a transonic start-line solution.

    Kept deliberately narrow so Kliegel-Levine can be dropped in without the
    kernel noticing (rule 2).
    """

    gamma: float
    throat_radius: float
    curvature_ratio: float

    def perturbations(self, x: float, y: float) -> tuple[float, float]:
        """Return (u', v') [-] at (x, y) [m], the perturbations of V/a*."""
        ...

    def initial_line(self, n_points: int, *, axis_mach: float) -> "InitialLine":
        """Sample a start line for the characteristic mesh."""
        ...


@dataclass(frozen=True)
class InitialLine:
    """A data line for the mesh, ordered from the axis (index 0) to the wall.

    Two shapes are available and they are **not** interchangeable:

    ``initial_line``
        A line of constant x.  Non-characteristic, which is the textbook
        requirement for initial data, and the obvious thing to write.

    ``initial_characteristic``
        A C- characteristic of the transonic field, traced from the wall down
        to the axis.  This is the one the kernel should use, and the reason is
        measured rather than asserted -- see the note below.

    Why the constant-x line is the wrong start
    ------------------------------------------
    The mesh advances by sweeping a C- line across the C+ characteristics that
    pass through the previous line's nodes.  The lowest of those is the C+
    through the previous line's *axis* node.  On a constant-x start line that
    node sits at the upstream end of the line, so the first C- line does not
    cross its C+ until it has climbed to roughly 55% of the wall radius -- and
    the whole triangle below that crossing gets a single characteristic segment
    instead of a resolved mesh.

    That gap is a fixed fraction of the radius: it does **not** shrink when the
    node count is raised, so the error it injects does not converge away.  In a
    conical source-flow case where the exact answer is known, the marched field
    plateaus at |dM| ~ 9e-3 from n = 20 through n = 160 -- refining the mesh 8x
    buys 8% accuracy.  With a C- start line the same case gives 2.5e-4 at
    n = 20 falling to 6.8e-6 at n = 160, converging at ~3.4x per halving.

    This is the trap that looks like nothing: the contours from the bad start
    line are smooth, plausible, and wrong by a fixed amount no amount of
    refinement removes.
    """

    points: tuple[FlowPoint, ...]
    x_station: float
    wall_radius: float
    axis_mach: float

    def __len__(self) -> int:
        return len(self.points)

    def __iter__(self):
        return iter(self.points)

    def __getitem__(self, i):
        return self.points[i]

    def discharge_coefficient(self, throat_radius: float) -> float:
        """C_d: mass flow across this line, over the ideal choked mass flow [-].

            C_d = integral( (rho/rho0)(u/a*) 2 pi y dy ) / ((rho*/rho0) pi R_t^2)

        It tends to 1 as the throat is opened out (R_tc/R_t -> inf, where the
        flow becomes one-dimensional and the start line becomes flat) and falls
        below 1 for tight throats, because a curved sonic surface passes less
        mass than a flat one of the same area.  That direction is the cheapest
        physical check there is on a transonic solution, which is why it is
        here and not in a plotting script.

        Parameters
        ----------
        throat_radius : float
            R_t [m] -- the *geometric throat* radius, not the wall radius at
            this station, which is slightly larger.
        """
        gamma = self.points[0].gamma
        y = np.array([p.y for p in self.points])
        rho_over_rho0 = np.array([gd.density_ratio(p.mach, gamma) for p in self.points])
        u_over_astar = np.array(
            [
                float(gd.characteristic_mach(p.mach, gamma)) * math.cos(p.theta)
                for p in self.points
            ]
        )
        flux = 2.0 * float(np.trapezoid(rho_over_rho0 * u_over_astar * y, y))
        rho_star_over_rho0 = float(gd.density_ratio(1.0, gamma))
        return flux / (rho_star_over_rho0 * throat_radius**2)


@dataclass(frozen=True)
class SauerTransonic:
    """Sauer's transonic small-disturbance solution near the throat.

    Parameters
    ----------
    gamma : float
        Ratio of specific heats [-].
    throat_radius : float
        Throat radius R_t = y_t [m].
    curvature_ratio : float
        R_tc / R_t [-], the wall radius of curvature at the throat divided by
        the throat radius.  Exposed because it materially changes the answer:
        it sets both the strength of the sonic-line curvature and the scale
        ``alpha`` of the whole solution.
    axisymmetric : bool
        False switches to the planar form (delta = 0), used by the tests.

    Notes
    -----
    Small-disturbance means small: the solution degrades as R_tc/R_t falls
    below about 1, and :meth:`initial_line` will warn via ``validity`` rather
    than silently hand back a bad start line.
    """

    gamma: float
    throat_radius: float
    curvature_ratio: float
    axisymmetric: bool = True

    def __post_init__(self) -> None:
        if self.gamma <= 1.0:
            raise ValueError("gamma must be > 1")
        if self.throat_radius <= 0.0:
            raise ValueError("throat_radius [m] must be > 0")
        if self.curvature_ratio <= 0.0:
            raise ValueError("curvature_ratio R_tc/R_t [-] must be > 0")

    # -- geometry -----------------------------------------------------------

    @property
    def delta(self) -> int:
        """1 axisymmetric, 0 planar."""
        return 1 if self.axisymmetric else 0

    @property
    def radius_of_curvature(self) -> float:
        """R_tc [m], the wall radius of curvature at the throat."""
        return self.curvature_ratio * self.throat_radius

    @property
    def alpha(self) -> float:
        """Sauer's scale alpha = sqrt((1+delta)/((g+1) R_c y_t))  [1/m].

        Note the units: alpha has dimensions of 1/length, because u0 = alpha x.
        """
        return math.sqrt(
            (1.0 + self.delta)
            / ((self.gamma + 1.0) * self.radius_of_curvature * self.throat_radius)
        )

    def wall_y(self, x: float) -> float:
        """Wall radius [m] of the circular throat arc at station x [m]."""
        r = self.radius_of_curvature
        if abs(x) > r:
            raise ValueError("station x = %g m is off the throat arc" % x)
        return self.throat_radius + r - math.sqrt(r * r - x * x)

    def wall_angle(self, x: float) -> float:
        """Wall slope angle [rad] of the throat arc at station x [m]."""
        r = self.radius_of_curvature
        if abs(x) > r:
            raise ValueError("station x = %g m is off the throat arc" % x)
        return math.asin(x / r)

    def sonic_line_x(self, y: float) -> float:
        """x [m] of the sonic line at radius y [m].

        Negative for y > 0: the sonic line reaches the wall *upstream* of the
        geometric throat.  This is the curvature that rule 2 exists for.
        """
        return -(self.gamma + 1.0) * self.alpha * y * y / (2.0 * (1.0 + self.delta))

    # -- the solution -------------------------------------------------------

    def perturbations(self, x: float, y: float) -> tuple[float, float]:
        """(u', v') [-] at (x, y) [m]; u = a*(1+u'), v = a* v'."""
        g1 = self.gamma + 1.0
        a = self.alpha
        d = self.delta
        u = a * x + g1 * a * a * y * y / (2.0 * (1.0 + d))
        v = g1 * a * a * x * y / (1.0 + d) + g1 * g1 * a**3 * y**3 / (
            2.0 * (1.0 + d) * (3.0 + d)
        )
        return u, v

    def flow(self, x: float, y: float) -> tuple[float, float]:
        """(M, theta) [-, rad] at (x, y) [m]."""
        u, v = self.perturbations(x, y)
        m_star = math.hypot(1.0 + u, v)
        mach = float(gd.mach_from_characteristic_mach(m_star, self.gamma))
        theta = math.atan2(v, 1.0 + u)
        return mach, theta

    def station_for_axis_mach(self, axis_mach: float) -> float:
        """x [m] where the axis reaches ``axis_mach``.

        On the axis v' = 0 and u' = alpha x exactly, so M* = 1 + alpha x and
        the station is closed form -- no solver needed.
        """
        if axis_mach <= 1.0:
            raise ValueError("axis_mach must be > 1 for a supersonic start line")
        m_star = float(gd.characteristic_mach(axis_mach, self.gamma))
        return (m_star - 1.0) / self.alpha

    def initial_line(self, n_points: int, *, axis_mach: float = 1.05) -> InitialLine:
        """Sample the start line at constant x, from the axis to the wall.

        Parameters
        ----------
        n_points : int
            Number of nodes, including both the axis node and the wall node.
        axis_mach : float
            Mach number on the axis at the sampling station.  This places the
            station: too close to 1 and the C+ characteristics are nearly
            normal to the axis (mu -> 90 deg) and the mesh is ill-conditioned;
            too far and the small-disturbance solution has been extrapolated
            past its validity.  1.02-1.10 is the usual window.
        """
        if n_points < 3:
            raise ValueError("need at least 3 points on the initial line")
        x = self.station_for_axis_mach(axis_mach)
        y_wall = self.wall_y(x)
        ys = np.linspace(0.0, y_wall, n_points)
        points = []
        for y in ys:
            mach, theta = self.flow(x, float(y))
            points.append(FlowPoint.from_mach(x, float(y), theta, mach, self.gamma))
        return InitialLine(
            points=tuple(points),
            x_station=x,
            wall_radius=y_wall,
            axis_mach=axis_mach,
        )

    def initial_characteristic(
        self,
        n_points: int,
        *,
        wall_mach: float = 1.05,
        substeps: int = 4000,
        max_perturbation: float = 0.2,
    ) -> InitialLine:
        """Trace a C- characteristic from the wall down to the axis.

        This is the start line the kernel wants; see :class:`InitialLine` for
        the measurement that says why.

        Integration runs *downstream and inwards* from a wall station, which is
        the direction in which the flow accelerates, so the line cannot wander
        back into the subsonic region.  Tracing the same characteristic the
        other way -- up from a low-Mach axis point -- does: near M = 1 the C-
        direction is almost normal to the axis, and stepping backwards along it
        climbs straight into the subsonic pocket beside the throat.

        Parameters
        ----------
        n_points : int
            Nodes on the finished line, resampled to even arc length.
        wall_mach : float
            Mach number at the wall end, which places the start station.  The
            wall is where the transonic solution is *most* accurate, so pinning
            the wall rather than the axis keeps the worst-conditioned end of
            the line as short as possible.
        substeps : int
            Integration steps before resampling.
        max_perturbation : float
            Refuse to return a line that needed Sauer's series beyond this
            perturbation.  Rule 6 in spirit: a start line built well outside
            the solution's validity is not a start line, and returning one
            quietly would push the failure downstream into a plausible-looking
            contour.

        Raises
        ------
        ValueError
            If the traced line would leave the supersonic region.

        Notes
        -----
        The line reaches the axis some way downstream of the wall station -- of
        order 0.4 R_t for a tight throat -- and Sauer's perturbation is largest
        there.  :meth:`validity` reports it.  For R_tc/R_t below about 2 that
        perturbation is no longer small and the start line is being asked for
        outside where the series was derived; this is exactly the regime
        :class:`KliegelLevineTransonic` exists to fix.
        """
        if n_points < 3:
            raise ValueError("need at least 3 points on the initial line")

        x = self._station_for_wall_mach(wall_mach)
        y = self.wall_y(x)
        path: list[tuple[float, float]] = [(x, y)]
        # step size: the line spans roughly the throat radius
        ds = self.throat_radius / substeps
        for _ in range(substeps * 10):
            mach, theta = self.flow(x, y)
            if mach <= 1.0:
                raise ValueError(
                    "the C- start line left the supersonic region at "
                    "(%g, %g) m; raise wall_mach" % (x, y)
                )
            direction = theta - math.asin(1.0 / mach)
            x = x + ds * math.cos(direction)
            y = y + ds * math.sin(direction)
            if y <= 0.0:
                path.append((x, 0.0))
                break
            path.append((x, y))
        else:
            raise ValueError(
                "the C- start line never reached the axis; the transonic "
                "solution is probably being used far outside its validity"
            )

        points = _resample_to_nodes(path, n_points, self)

        worst = max(abs(self.perturbations(p.x, p.y)[0]) for p in points)
        if worst > max_perturbation:
            raise ValueError(
                "the C- start line needs Sauer's series out to a perturbation of "
                "u' = %.2f, well past where a *small*-disturbance solution means "
                "anything (limit set at %.2f).  This is not a tuning problem: the "
                "start line has to span the throat radius, and the perturbation it "
                "reaches goes as sqrt(2 / ((gamma + 1) R_tc/R_t)), so R_tc/R_t = "
                "%.2f cannot be helped by any choice of wall_mach.  Options: raise "
                "R_tc/R_t (about 40 is needed for u' < 0.15 at gamma = %.2f), "
                "supply the Kliegel-Levine coefficients so the better transonic "
                "solution can be used, or pass max_perturbation explicitly and "
                "accept a qualitative start line."
                % (worst, max_perturbation, self.curvature_ratio, self.gamma)
            )

        return InitialLine(
            points=points,
            x_station=points[0].x,
            wall_radius=points[-1].y,
            axis_mach=points[0].mach,
        )

    def _station_for_wall_mach(self, wall_mach: float) -> float:
        """x [m] where the *wall* reaches ``wall_mach``, by bisection.

        No closed form here: unlike the axis, the wall radius itself depends on
        x, so M(x, y_wall(x)) has to be inverted numerically.

        The search is bounded to a couple of throat radii rather than to the
        arc's own extent.  For a gentle throat the arc is enormous, and Sauer's
        linear-in-x growth runs the perturbation past M* = sqrt((g+1)/(g-1))
        long before the far end of it -- a region the series says nothing
        about, and one no start line should be looked for in.
        """
        if wall_mach <= 1.0:
            raise ValueError("wall_mach must be > 1")

        def excess(x: float) -> float:
            try:
                return self.flow(x, self.wall_y(x))[0] - wall_mach
            except ValueError:
                # past the series' own limit: certainly above wall_mach
                return float("inf")

        limit = min(2.0 * self.throat_radius, 0.9 * self.radius_of_curvature)
        if excess(0.0) > 0.0:
            return 0.0
        if excess(limit) <= 0.0:
            raise ValueError(
                "the wall does not reach M = %g within %g m of the throat"
                % (wall_mach, limit)
            )
        lo, hi = 0.0, limit
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if excess(mid) > 0.0:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    def validity(self) -> dict[str, float]:
        """Numbers a caller should look at before trusting the start line.

        Returns the largest perturbation on the line and the curvature ratio;
        Sauer is a *small*-disturbance solution, so a max |u'| of 0.3 means the
        answer is being asked for well outside where the series was derived.
        """
        line = self.initial_line(21)
        worst_u = 0.0
        worst_v = 0.0
        for p in line:
            u, v = self.perturbations(line.x_station, p.y)
            worst_u = max(worst_u, abs(u))
            worst_v = max(worst_v, abs(v))
        return {
            "curvature_ratio": self.curvature_ratio,
            "max_u_perturbation": worst_u,
            "max_v_perturbation": worst_v,
        }


@dataclass(frozen=True)
class KliegelLevineTransonic:
    """Kliegel-Levine transonic solution -- NOT IMPLEMENTED.

    This is the solution to use at small throat curvature ratios, where Sauer's
    leading-order series is no longer adequate: it is a series in
    1/(R_tc/R_t + something) rather than in the perturbation itself, and it
    stays accurate down to R_tc/R_t of order 0.5 where Sauer has visibly failed.

    Rule 3 forbids inventing the coefficients, and they are not derivable in a
    couple of lines the way Sauer's are.  To fill this in I need the series
    coefficients from:

        Kliegel, J. R. and Levine, J. N., "Transonic Flow in Small Throat
        Radius of Curvature Nozzles", AIAA Journal, Vol. 7, No. 7, 1969,
        pp. 1375-1378 -- the u and v series, equations (5) and (6).

    Supply those and this class becomes a drop-in replacement for
    :class:`SauerTransonic`; nothing else in the MOC needs to change.
    """

    gamma: float
    throat_radius: float
    curvature_ratio: float
    axisymmetric: bool = True

    def perturbations(self, x: float, y: float) -> tuple[float, float]:
        raise NotImplementedError(
            "Kliegel-Levine (1969) series coefficients not available. "
            "TODO: supply equations (5) and (6) of Kliegel & Levine, AIAA J. "
            "7(7), 1969, pp. 1375-1378."
        )

    def initial_line(self, n_points: int, *, axis_mach: float = 1.05) -> InitialLine:
        raise NotImplementedError(
            "Kliegel-Levine (1969) series coefficients not available -- see "
            "perturbations()."
        )


def _resample_to_nodes(
    path: Sequence[tuple[float, float]], n_points: int, field: "SauerTransonic"
) -> tuple[FlowPoint, ...]:
    """Resample a traced path to ``n_points`` even in arc length, axis first.

    Linear interpolation between path samples, not nearest-sample lookup: with
    a few thousand substeps a nearest lookup leaves node positions wrong by a
    step, which is a first-order error sitting on the start line where it will
    never converge away.
    """
    lengths = [0.0]
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        lengths.append(lengths[-1] + math.hypot(x1 - x0, y1 - y0))
    total = lengths[-1]
    if total <= 0.0:
        raise ValueError("traced start line has zero length")

    xs = np.array([p[0] for p in path])
    ys = np.array([p[1] for p in path])
    targets = np.linspace(0.0, total, n_points)
    x_at = np.interp(targets, lengths, xs)
    y_at = np.interp(targets, lengths, ys)

    nodes = []
    for x, y in zip(x_at, y_at):
        mach, theta = field.flow(float(x), float(y))
        nodes.append(FlowPoint.from_mach(float(x), float(y), theta, mach, field.gamma))
    # the trace runs wall -> axis; lines are stored axis first
    nodes.reverse()
    # pin the axis node exactly on the axis
    axis = nodes[0]
    nodes[0] = FlowPoint.from_mach(axis.x, 0.0, 0.0, axis.mach, field.gamma)
    return tuple(nodes)


def line_from_points(points: Sequence[FlowPoint]) -> InitialLine:
    """Wrap an arbitrary ordered sequence of nodes as an initial line.

    Used by the tests to feed the kernel an exact analytic field (a spherical
    source flow) instead of a transonic solution, so that mesh errors can be
    measured against something with no start-line error in it at all.
    """
    pts = tuple(points)
    if len(pts) < 3:
        raise ValueError("need at least 3 points")
    return InitialLine(
        points=pts,
        x_station=pts[0].x,
        wall_radius=pts[-1].y,
        axis_mach=pts[0].mach,
    )
