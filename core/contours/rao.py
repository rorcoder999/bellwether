"""The Rao / TOP parabolic bell -- the workhorse contour.

Geometry, which is exact and implemented here
---------------------------------------------
1. A circular arc of radius 0.382 R_t from the throat, turning the wall to the
   initial parabola angle theta_n.
2. A quadratic Bezier from that point N to the exit point E, with the tangent
   at N along theta_n and the tangent at E along theta_e.  Its control point Q
   is where those two tangents cross, which makes the curve the unique parabola
   with the specified end slopes.

Given theta_n and theta_e this is entirely determined, so
:func:`rao_contour` needs no chart data and no approximation.

The chart data, which is NOT implemented
----------------------------------------
Rao's theta_n and theta_e are read off a chart as functions of area ratio and
percent length.  They are the empirical part of this family, and CLAUDE.md rule
3 says they do not get invented: :func:`rao_angles` raises with a list of
exactly which curves need digitising.  Everything else works without them --
pass the angles yourself and the geometry is exact.

The 0.382 R_t downstream arc is a convention of the construction rather than a
fitted coefficient, and is stated as such in both references below.

References
----------
Rao, G. V. R., "Exhaust Nozzle Contour for Optimum Thrust", Jet Propulsion,
Vol. 28, No. 6, 1958, pp. 377-382.
Huzel, D. K. and Huang, D. H., "Modern Engineering for Design of
Liquid-Propellant Rocket Engines", AIAA Progress in Astronautics and
Aeronautics Vol. 147, 1992, Section 4.4 (bell nozzle contour construction).
Sutton, G. P. and Biblarz, O., "Rocket Propulsion Elements", 9th ed., Wiley,
2017, Figure 3-14 (theta_n and theta_e against area ratio and percent length).
"""

from __future__ import annotations

import math

import numpy as np

from core.contours.base import Contour
from core.contours.conical import _split_points, conical_length

__all__ = [
    "rao_contour",
    "rao_angles",
    "percent_length_of",
    "RAO_THROAT_ARC_RATIO",
    "REFERENCE_CONE_HALF_ANGLE",
]

#: Downstream throat arc radius as a multiple of R_t, per Rao's construction.
RAO_THROAT_ARC_RATIO = 0.382

#: Percent length is quoted against a cone of this half-angle [rad].
REFERENCE_CONE_HALF_ANGLE = math.radians(15.0)


def rao_angles(area_ratio: float, percent_length: float) -> tuple[float, float]:
    """(theta_n, theta_e) [rad] from Rao's chart -- NOT IMPLEMENTED.

    Rule 3: these come off a chart and I will not fit coefficients to a chart I
    have not read.  To fill this in I need the following digitised, each as a
    list of (area_ratio, angle_deg) pairs, from Sutton & Biblarz 9th ed.
    Figure 3-14 (or the equivalent Huzel & Huang Figure 4-16):

      1. theta_n against area ratio, for the 60% length curve
      2. theta_n against area ratio, for the 70% length curve
      3. theta_n against area ratio, for the 80% length curve
      4. theta_n against area ratio, for the 90% length curve
      5. theta_n against area ratio, for the 100% length curve
      6. theta_e against area ratio, for the same five length curves

    Area ratios of 5, 10, 20, 30, 40, 50 and 100 on each curve are enough --
    the interpolation between them is smooth and monotone.  Ten points per
    curve is plenty.  Record the source edition and figure number with them,
    because the 7th, 8th and 9th editions renumber the figures.

    Until then, pass ``theta_n`` and ``theta_e`` to :func:`rao_contour`
    directly; the geometry is exact without this function.
    """
    raise NotImplementedError(
        "Rao's theta_n / theta_e chart has not been digitised. "
        "TODO: supply the ten curves listed in rao_angles.__doc__ from Sutton "
        "& Biblarz 9th ed. Fig. 3-14 (theta_n and theta_e vs area ratio at "
        "60/70/80/90/100 percent length). Meanwhile pass theta_n and theta_e "
        "to rao_contour() explicitly -- the contour geometry needs no chart."
    )


def percent_length_of(
    length: float, throat_radius: float, area_ratio: float
) -> float:
    """Express a length [m] as a fraction of the 15 degree conical reference.

    The percent-length convention every bell is quoted in: an "80% bell" is 80%
    as long as a 15 degree cone of the same area ratio, arc included.
    """
    reference = conical_length(
        throat_radius,
        area_ratio,
        REFERENCE_CONE_HALF_ANGLE,
        arc_ratio=RAO_THROAT_ARC_RATIO,
    )
    return length / reference


def rao_contour(
    *,
    throat_radius: float,
    area_ratio: float,
    theta_n: float,
    theta_e: float,
    gamma: float,
    percent_length: float = 0.8,
    n_points: int = 200,
    arc_ratio: float = RAO_THROAT_ARC_RATIO,
    name: str | None = None,
) -> Contour:
    """Build a Rao parabolic bell.

    Parameters
    ----------
    throat_radius, area_ratio, gamma
        As elsewhere: R_t [m], epsilon [-], ratio of specific heats [-].
    theta_n : float
        Wall angle where the parabola starts [rad] -- the maximum wall angle.
    theta_e : float
        Wall angle at the exit [rad].  Must be less than ``theta_n``: the bell
        turns the flow back towards axial, which is the entire point.
    percent_length : float
        Length as a fraction of the 15 degree conical reference [-].
    arc_ratio : float
        Throat arc radius over R_t [-]; Rao's construction uses 0.382.

    Returns
    -------
    Contour
        ``mach = None`` -- a Rao bell is a shape, not a flow solution.

    Notes
    -----
    The parabola is built as a quadratic Bezier, which is the standard
    construction and is *exactly* a parabola: with control points N, Q, E the
    curve is P(t) = (1-t)^2 N + 2t(1-t) Q + t^2 E, whose tangents at t = 0 and
    t = 1 point along NQ and QE.  Placing Q where the two wall tangents cross
    therefore reproduces both end angles exactly, and the test suite checks
    that against the contour's own differentiated slope rather than trusting
    the algebra.
    """
    if theta_e >= theta_n:
        raise ValueError(
            "theta_e (%.3f deg) must be less than theta_n (%.3f deg): a bell "
            "turns the flow back towards the axis"
            % (math.degrees(theta_e), math.degrees(theta_n))
        )
    if not 0.0 < theta_n < 0.5 * math.pi:
        raise ValueError("theta_n must lie in (0, pi/2) rad")
    if theta_e < 0.0:
        raise ValueError("theta_e must be >= 0 rad")
    if area_ratio <= 1.0:
        raise ValueError("area_ratio must be > 1")
    if throat_radius <= 0.0:
        raise ValueError("throat_radius [m] must be > 0")
    if percent_length <= 0.0:
        raise ValueError("percent_length must be > 0")

    r_arc = arc_ratio * throat_radius
    x_n = r_arc * math.sin(theta_n)
    y_n = throat_radius + r_arc * (1.0 - math.cos(theta_n))

    y_e = throat_radius * math.sqrt(area_ratio)
    if y_e <= y_n:
        raise ValueError(
            "area ratio %g is reached inside the throat arc at theta_n = %.2f deg"
            % (area_ratio, math.degrees(theta_n))
        )
    x_e = percent_length * conical_length(
        throat_radius, area_ratio, REFERENCE_CONE_HALF_ANGLE, arc_ratio=arc_ratio
    )
    if x_e <= x_n:
        raise ValueError(
            "percent_length %g puts the exit at x = %g m, upstream of where the "
            "throat arc ends (%g m)" % (percent_length, x_e, x_n)
        )

    # control point: intersection of the tangent at N with the tangent at E
    m_n = math.tan(theta_n)
    m_e = math.tan(theta_e)
    if abs(m_n - m_e) < 1e-12:
        raise ValueError("theta_n and theta_e are too close to define a parabola")
    x_q = (y_e - y_n + m_n * x_n - m_e * x_e) / (m_n - m_e)
    y_q = y_n + m_n * (x_q - x_n)
    if not (x_n < x_q < x_e):
        raise ValueError(
            "the wall tangents cross at x = %g m, outside the parabola's span "
            "(%g to %g m): this theta_n / theta_e / percent_length combination "
            "does not describe a bell" % (x_q, x_n, x_e)
        )

    n_arc, n_bell = _split_points(n_points, theta_n)

    phi = np.linspace(0.0, theta_n, n_arc)
    x_arc = r_arc * np.sin(phi)
    y_arc = throat_radius + r_arc * (1.0 - np.cos(phi))

    t = np.linspace(0.0, 1.0, n_bell + 1)[1:]
    x_bell = (1 - t) ** 2 * x_n + 2 * t * (1 - t) * x_q + t**2 * x_e
    y_bell = (1 - t) ** 2 * y_n + 2 * t * (1 - t) * y_q + t**2 * y_e

    return Contour(
        x=np.concatenate([x_arc, x_bell]),
        y=np.concatenate([y_arc, y_bell]),
        throat_radius=throat_radius,
        gamma=gamma,
        name=name
        or "rao-%.0fpc-eps%.0f" % (percent_length * 100.0, area_ratio),
        mach=None,
        metadata={
            "family": "rao",
            "theta_n_deg": math.degrees(theta_n),
            "theta_e_deg": math.degrees(theta_e),
            "percent_length": percent_length,
            "area_ratio": area_ratio,
            "arc_ratio": arc_ratio,
            "control_point": (x_q, y_q),
            "length": x_e,
        },
    )
