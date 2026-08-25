"""The conical nozzle -- the baseline everything else is quoted against.

Geometry: a circular throat arc turning the wall from axial to the cone
half-angle, then a straight cone out to the exit area ratio.  Both pieces are
closed form, so a conical contour needs no MOC and no chart data at all -- it
is the one family that is exactly what it says it is.

Divergence loss
---------------
    lambda = (1 + cos(alpha)) / 2

This is derivable rather than empirical, which is why it appears here with a
derivation instead of a chart citation.  Take the exit flow to be a spherical
source flow of uniform speed V filling the cone.  The axial momentum through a
spherical cap of half-angle alpha is

    integral of (rho V cos(phi)) (V) dA  over the cap,

and dA = 2 pi R^2 sin(phi) dphi, so the axial thrust carries a factor

    integral_0^alpha cos(phi) sin(phi) dphi / integral_0^alpha sin(phi) dphi
      = (1 - cos^2(alpha)) / 2 / (1 - cos(alpha))
      = (1 + cos(alpha)) / 2

against the same mass flow leaving axially.  At 15 degrees it is 0.983 -- the
1.7% that the bell families exist to recover.

References
----------
Sutton, G. P. and Biblarz, O., "Rocket Propulsion Elements", 9th ed., Wiley,
2017, Section 3.4 (the correction factor lambda and Table 3-3).
"""

from __future__ import annotations

import math

import numpy as np

from core.contours.base import Contour

__all__ = [
    "conical_contour",
    "conical_length",
    "divergence_loss",
    "DEFAULT_THROAT_ARC_RATIO",
]

#: Downstream throat arc radius as a multiple of R_t.  1.5 is the common
#: conical value; Rao bells use 0.382 (see :mod:`core.contours.rao`).
DEFAULT_THROAT_ARC_RATIO = 1.5


def divergence_loss(half_angle: float) -> float:
    """lambda = (1 + cos(alpha)) / 2 [-] for a cone half-angle [rad]."""
    if not 0.0 <= half_angle < 0.5 * math.pi:
        raise ValueError("half_angle must lie in [0, pi/2) rad")
    return 0.5 * (1.0 + math.cos(half_angle))


def conical_length(
    throat_radius: float,
    area_ratio: float,
    half_angle: float,
    *,
    arc_ratio: float = DEFAULT_THROAT_ARC_RATIO,
) -> float:
    """Axial length [m] of a conical nozzle, closed form.

        L = R_arc sin(alpha) + (R_t sqrt(eps) - y_arc_end) / tan(alpha)

    where the arc contributes its own axial extent and the cone covers the
    remaining radius.  Used on its own as the reference length for the
    percent-length convention that Rao bells are quoted in -- "80% bell" means
    80% of the length of a 15 degree cone of the same area ratio.
    """
    _check(throat_radius, area_ratio, half_angle, arc_ratio)
    r_arc = arc_ratio * throat_radius
    x_arc = r_arc * math.sin(half_angle)
    y_arc = throat_radius + r_arc * (1.0 - math.cos(half_angle))
    y_exit = throat_radius * math.sqrt(area_ratio)
    if y_exit < y_arc:
        raise ValueError(
            "area ratio %g is too small for a %g deg cone with a %g R_t throat "
            "arc: the arc alone already reaches epsilon = %g"
            % (
                area_ratio,
                math.degrees(half_angle),
                arc_ratio,
                (y_arc / throat_radius) ** 2,
            )
        )
    return x_arc + (y_exit - y_arc) / math.tan(half_angle)


def conical_contour(
    *,
    throat_radius: float,
    area_ratio: float,
    half_angle: float,
    gamma: float,
    arc_ratio: float = DEFAULT_THROAT_ARC_RATIO,
    n_points: int = 200,
    name: str | None = None,
) -> Contour:
    """Build a conical contour: throat arc then straight cone.

    Parameters
    ----------
    throat_radius : float
        R_t [m].
    area_ratio : float
        Exit area ratio epsilon [-].
    half_angle : float
        Cone half-angle alpha [rad].  15 degrees is the classical choice.
    gamma : float
        Ratio of specific heats [-], carried for downstream performance work.
    arc_ratio : float
        Throat arc radius as a multiple of R_t [-].
    n_points : int
        Points on the returned contour, split between arc and cone in
        proportion to their arc lengths.

    Returns
    -------
    Contour
        With ``mach = None``: this is a shape, not a flow solution.  Run it
        through the MOC if you want the wall Mach number.
    """
    _check(throat_radius, area_ratio, half_angle, arc_ratio)
    r_arc = arc_ratio * throat_radius
    x_arc_end = r_arc * math.sin(half_angle)
    y_arc_end = throat_radius + r_arc * (1.0 - math.cos(half_angle))
    y_exit = throat_radius * math.sqrt(area_ratio)
    if y_exit < y_arc_end:
        raise ValueError(
            "area ratio %g is reached inside the throat arc; use a smaller "
            "arc_ratio or a larger area ratio" % area_ratio
        )
    x_exit = x_arc_end + (y_exit - y_arc_end) / math.tan(half_angle)

    n_arc, n_cone = _split_points(n_points, half_angle)

    phi = np.linspace(0.0, half_angle, n_arc)
    x_arc = r_arc * np.sin(phi)
    y_arc = throat_radius + r_arc * (1.0 - np.cos(phi))

    x_cone = np.linspace(x_arc_end, x_exit, n_cone + 1)[1:]
    y_cone = y_arc_end + (x_cone - x_arc_end) * math.tan(half_angle)

    return Contour(
        x=np.concatenate([x_arc, x_cone]),
        y=np.concatenate([y_arc, y_cone]),
        throat_radius=throat_radius,
        gamma=gamma,
        name=name or "conical-%.0fdeg-eps%.0f" % (math.degrees(half_angle), area_ratio),
        mach=None,
        metadata={
            "family": "conical",
            "half_angle_deg": math.degrees(half_angle),
            "area_ratio": area_ratio,
            "arc_ratio": arc_ratio,
            "divergence_loss": divergence_loss(half_angle),
            "length": x_exit,
        },
    )


#: No point on a throat arc may be more than this much turn from the next.
#: Splitting points by arc length instead starves the arc -- it is a few
#: percent of the length but carries all of the curvature -- and a mesher's
#: spline through sparse arc points visibly cuts the corner at the throat,
#: which is precisely where the flow is most sensitive to the geometry.
MAX_ARC_ANGLE_STEP = math.radians(0.25)


def _split_points(n_points: int, turn: float) -> tuple[int, int]:
    """Divide points between the throat arc and the straight/curved section."""
    if n_points < 8:
        raise ValueError("n_points must be at least 8")
    by_turn = int(math.ceil(turn / MAX_ARC_ANGLE_STEP)) + 1
    n_arc = max(2, min(by_turn, n_points - 4))
    return n_arc, n_points - n_arc


def _check(
    throat_radius: float, area_ratio: float, half_angle: float, arc_ratio: float
) -> None:
    if throat_radius <= 0.0:
        raise ValueError("throat_radius [m] must be > 0")
    if area_ratio <= 1.0:
        raise ValueError("area_ratio must be > 1")
    if not 0.0 < half_angle < 0.5 * math.pi:
        raise ValueError("half_angle must lie in (0, pi/2) rad")
    if arc_ratio <= 0.0:
        raise ValueError("arc_ratio must be > 0")
