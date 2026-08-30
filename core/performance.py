"""Thrust coefficient, Isp, altitude sweeps, and delivered impulse.

The headline plot of the whole project lives here: Isp and thrust against
altitude for every contour family on one axis, with the dual bell's transition
shown as a band across the separation criteria rather than a single kink.  And
the headline *number*: integrate that against a real trajectory and "the bell
has a nicer curve" becomes "the bell delivers X% more impulse on this flight",
which is the only form of the statement a programme manager can act on.

The relations
-------------
    c*  = sqrt(R T_c) / Gamma(gamma)                       [core.gasdynamics]
    C_F = sqrt( 2 g^2/(g-1) (2/(g+1))^((g+1)/(g-1))
                [1 - (p_e/p_c)^((g-1)/g)] ) + (p_e - p_a) eps / p_c
    Isp = C_F c* / g0

The first term of C_F is momentum thrust, the second pressure thrust.  Both are
closed form; nothing here is empirical.

Losses
------
Three multiply the ideal:

* **Divergence** comes from the contour's own exit angle, not from a nominal
  half-angle -- that is the entire reason for having generated the geometry.
  :meth:`core.contours.base.Contour.divergence_loss` computes it.
* **Boundary layer** and **kinetic** losses are real and are *not* modelled
  here.  They are supplied as explicit efficiency factors defaulting to 1.0,
  because every correlation for them is empirical and rule 3 applies.  A
  reported Isp with both at 1.0 is an inviscid, equilibrium number and
  :class:`PerformancePoint` says so in ``losses_applied``.

Separated flow
--------------
Below the separation point the nozzle does not flow full, and the closed-form
C_F above is then wrong -- it would predict a large negative pressure thrust
that a separated nozzle never actually suffers, because the flow leaves the
wall instead.  :func:`thrust_coefficient` therefore takes a separation
criterion and, when the exit pressure has fallen below it, reports the nozzle
as separated and truncates the integration at the separation area ratio.  That
is what makes a dual-bell altitude sweep meaningful at sea level at all.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

from core import atmosphere
from core import gasdynamics as gd
from core.contours.base import Contour
from core.separation import CriterionResult, summerfield

__all__ = [
    "PerformancePoint",
    "AltitudeSweep",
    "Trajectory",
    "thrust_coefficient",
    "performance_at",
    "altitude_sweep",
    "dual_bell_sweep",
    "delivered_impulse",
    "compare_impulse",
]


@dataclass(frozen=True)
class PerformancePoint:
    """Performance at one altitude for one nozzle.  SI throughout."""

    altitude: float           # [m]
    ambient_pressure: float   # [Pa]
    area_ratio: float         # the *effective* area ratio, after separation [-]
    exit_pressure: float      # [Pa]
    thrust_coefficient: float  # [-]
    characteristic_velocity: float  # [m/s]
    specific_impulse: float   # [s]
    thrust: float             # [N]
    separated: bool
    losses_applied: tuple[str, ...] = ()

    def as_row(self) -> dict[str, Any]:
        return {
            "altitude_km": self.altitude / 1000.0,
            "ambient_pressure": self.ambient_pressure,
            "area_ratio": self.area_ratio,
            "cf": self.thrust_coefficient,
            "isp": self.specific_impulse,
            "thrust": self.thrust,
            "separated": self.separated,
        }


def _ideal_cf_momentum(gamma: float, pressure_ratio: float) -> float:
    """The momentum term of C_F [-].  pressure_ratio is p_e/p_c."""
    g = gamma
    inner = (2.0 * g * g / (g - 1.0)) * (2.0 / (g + 1.0)) ** (
        (g + 1.0) / (g - 1.0)
    ) * (1.0 - pressure_ratio ** ((g - 1.0) / g))
    return math.sqrt(max(inner, 0.0))


def thrust_coefficient(
    *,
    gamma: float,
    area_ratio: float,
    chamber_pressure: float,
    ambient_pressure: float,
    separation: CriterionResult | None = None,
) -> dict[str, float]:
    """C_F for a nozzle of ``area_ratio``, allowing for flow separation.

    Parameters
    ----------
    separation : CriterionResult, optional
        If given and the flow would separate, the nozzle is treated as flowing
        only to the area ratio where the wall pressure meets the criterion, and
        the returned ``separated`` flag is set.  Passing ``None`` computes the
        full-flowing value even where that is unphysical, which is occasionally
        what you want for comparison -- but it is never the default.

    Returns
    -------
    dict
        ``cf``, ``area_ratio`` actually used, ``exit_pressure``, ``separated``.

    Notes
    -----
    The separated branch solves for the area ratio at which
    ``p_wall / p_ambient`` equals the criterion, which is a 1-D isentropic
    inversion -- so it assumes the wall pressure follows the 1-D distribution.
    For a bell that is good to a few percent; for the *dual* bell the wall
    pressure is a design output and :func:`dual_bell_sweep` uses that instead.
    """
    if area_ratio <= 1.0:
        raise ValueError("area_ratio must be > 1")
    if chamber_pressure <= 0.0 or ambient_pressure < 0.0:
        raise ValueError("pressures [Pa] must be positive")

    effective_eps = float(area_ratio)
    separated = False

    exit_mach = gd.mach_from_area_ratio(effective_eps, gamma, "supersonic").value
    p_ratio = float(gd.pressure_ratio(exit_mach, gamma))
    exit_pressure = p_ratio * chamber_pressure

    if separation is not None and ambient_pressure > 0.0:
        if exit_pressure < separation.pressure_ratio * ambient_pressure:
            separated = True
            # the flow leaves the wall where p_wall = k * p_ambient
            target = separation.pressure_ratio * ambient_pressure / chamber_pressure
            target = min(max(target, 1e-12), 0.99)
            sep_mach = float(gd.mach_from_pressure_ratio(target, gamma))
            effective_eps = max(float(gd.area_ratio(sep_mach, gamma)), 1.0000001)
            p_ratio = target
            exit_pressure = target * chamber_pressure

    cf = _ideal_cf_momentum(gamma, p_ratio) + (
        (exit_pressure - ambient_pressure) * effective_eps / chamber_pressure
    )
    return {
        "cf": cf,
        "area_ratio": effective_eps,
        "exit_pressure": exit_pressure,
        "separated": separated,
    }


def performance_at(
    *,
    altitude: float,
    contour: Contour | None = None,
    area_ratio: float | None = None,
    gamma: float | None = None,
    chamber_pressure: float,
    chamber_temperature: float,
    specific_gas_constant: float,
    throat_area: float | None = None,
    separation: CriterionResult | None = None,
    divergence_loss: float | None = None,
    boundary_layer_efficiency: float = 1.0,
    kinetic_efficiency: float = 1.0,
) -> PerformancePoint:
    """Performance of one nozzle at one altitude.

    Give it a :class:`~core.contours.base.Contour` and the area ratio, gamma
    and divergence loss are taken from the geometry -- which is the point of
    having generated it.  Give it a bare ``area_ratio`` instead for a
    one-dimensional comparison.

    ``boundary_layer_efficiency`` and ``kinetic_efficiency`` default to 1 and
    are recorded in the result when they are not, so a number can never quietly
    include a loss factor a reader did not know about.
    """
    if contour is not None:
        area_ratio = contour.area_ratio
        gamma = contour.gamma
        if divergence_loss is None:
            divergence_loss = contour.divergence_loss()
        if throat_area is None:
            throat_area = math.pi * contour.throat_radius**2
    if area_ratio is None or gamma is None:
        raise ValueError("need either a contour or both area_ratio and gamma")
    if divergence_loss is None:
        divergence_loss = 1.0
    if throat_area is None:
        raise ValueError("need a throat area, directly or from a contour")
    for name, value in (
        ("divergence_loss", divergence_loss),
        ("boundary_layer_efficiency", boundary_layer_efficiency),
        ("kinetic_efficiency", kinetic_efficiency),
    ):
        if not 0.0 < value <= 1.0:
            raise ValueError("%s must lie in (0, 1], got %r" % (name, value))

    ambient = atmosphere.pressure_at(altitude)
    cf_result = thrust_coefficient(
        gamma=gamma,
        area_ratio=area_ratio,
        chamber_pressure=chamber_pressure,
        ambient_pressure=ambient,
        separation=separation,
    )
    if cf_result["separated"] and contour is not None:
        # the flow left the wall upstream of the exit, so it keeps the momentum
        # the wall angle *there* implies -- see Contour.divergence_loss
        divergence_loss = contour.divergence_loss(cf_result["area_ratio"])
    efficiency = divergence_loss * boundary_layer_efficiency * kinetic_efficiency
    cf = cf_result["cf"] * efficiency
    c_star = gd.characteristic_velocity(
        gamma, chamber_temperature, specific_gas_constant
    )

    applied = ["divergence"]
    if boundary_layer_efficiency != 1.0:
        applied.append("boundary_layer")
    if kinetic_efficiency != 1.0:
        applied.append("kinetic")

    return PerformancePoint(
        altitude=float(altitude),
        ambient_pressure=ambient,
        area_ratio=cf_result["area_ratio"],
        exit_pressure=cf_result["exit_pressure"],
        thrust_coefficient=cf,
        characteristic_velocity=c_star,
        specific_impulse=cf * c_star / gd.G0,
        thrust=cf * chamber_pressure * throat_area,
        separated=cf_result["separated"],
        losses_applied=tuple(applied),
    )


@dataclass(frozen=True)
class AltitudeSweep:
    """Performance against altitude for one nozzle."""

    name: str
    altitudes: np.ndarray
    points: tuple[PerformancePoint, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def isp(self) -> np.ndarray:
        return np.array([p.specific_impulse for p in self.points])

    @property
    def thrust(self) -> np.ndarray:
        return np.array([p.thrust for p in self.points])

    @property
    def separated(self) -> np.ndarray:
        return np.array([p.separated for p in self.points])

    def isp_at(self, altitude: float) -> float:
        return float(np.interp(altitude, self.altitudes, self.isp))

    def thrust_at(self, altitude: float) -> float:
        return float(np.interp(altitude, self.altitudes, self.thrust))


def altitude_sweep(
    *,
    name: str,
    altitudes: Sequence[float] | np.ndarray,
    **kwargs,
) -> AltitudeSweep:
    """Sweep :func:`performance_at` over altitude."""
    altitudes = np.asarray(altitudes, dtype=float)
    points = tuple(
        performance_at(altitude=float(a), **kwargs) for a in altitudes
    )
    return AltitudeSweep(name=name, altitudes=altitudes, points=points)


def dual_bell_sweep(
    *,
    design,
    altitudes: Sequence[float] | np.ndarray,
    chamber_pressure: float,
    chamber_temperature: float,
    specific_gas_constant: float,
    criterion: CriterionResult | None = None,
    **kwargs,
) -> AltitudeSweep:
    """Altitude sweep of a dual bell, switching mode at its transition.

    Below the transition the nozzle flows only to the inflection and performs
    as the base bell; above it, as the full nozzle.  The switch is set by the
    criterion, so a sweep computed with one criterion is one member of the band
    -- run it per criterion and plot the envelope, which is what
    :func:`core.ui.plots.plot_altitude_sweep` does.
    """
    criterion = criterion or summerfield()
    altitudes = np.asarray(altitudes, dtype=float)
    gamma = design.contour.gamma
    throat_area = math.pi * design.contour.throat_radius**2

    p_inflection = float(design.wall_pressure_ratio()[0]) * chamber_pressure
    base_eps = design.inflection_area_ratio
    full_eps = design.exit_area_ratio
    base_divergence = design.base.divergence_loss()
    full_divergence = design.contour.divergence_loss()

    points = []
    for altitude in altitudes:
        ambient = atmosphere.pressure_at(float(altitude))
        attached = p_inflection >= criterion.pressure_ratio * ambient
        points.append(
            performance_at(
                altitude=float(altitude),
                area_ratio=full_eps if attached else base_eps,
                gamma=gamma,
                chamber_pressure=chamber_pressure,
                chamber_temperature=chamber_temperature,
                specific_gas_constant=specific_gas_constant,
                throat_area=throat_area,
                divergence_loss=full_divergence if attached else base_divergence,
                contour=None,
                separation=criterion,
                **kwargs,
            )
        )
    return AltitudeSweep(
        name=design.contour.name,
        altitudes=altitudes,
        points=tuple(points),
        metadata={
            "criterion": criterion.criterion,
            "reference": criterion.reference,
            "eps_1": base_eps,
            "eps_2": full_eps,
        },
    )


# ---------------------------------------------------------------------------
# trajectories
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Trajectory:
    """Altitude against time for a vehicle [s, m].

    Deliberately minimal: the workbench does not model a vehicle, it consumes
    one.  Supply a trajectory from wherever you actually have one.
    """

    time: np.ndarray
    altitude: np.ndarray
    name: str = "trajectory"

    def __post_init__(self) -> None:
        if self.time.shape != self.altitude.shape:
            raise ValueError("time and altitude must have the same shape")
        if self.time.size < 2:
            raise ValueError("a trajectory needs at least two samples")
        if not np.all(np.diff(self.time) > 0):
            raise ValueError("trajectory time must increase monotonically")

    @property
    def burn_time(self) -> float:
        return float(self.time[-1] - self.time[0])

    @classmethod
    def linear_climb(
        cls, *, burn_time: float, final_altitude: float, samples: int = 200
    ) -> "Trajectory":
        """A straight climb -- a placeholder for scoping, not a real flight.

        Named so that nobody mistakes it for one: a real first stage is nothing
        like linear in altitude, and the impulse gain a dual bell shows depends
        on how long the vehicle spends near the transition altitude.
        """
        return cls(
            time=np.linspace(0.0, burn_time, samples),
            altitude=np.linspace(0.0, final_altitude, samples),
            name="linear-climb (placeholder)",
        )


def delivered_impulse(sweep: AltitudeSweep, trajectory: Trajectory) -> float:
    """Integral of thrust over the trajectory [N s].

    Trapezoidal in time, with thrust interpolated from the altitude sweep, so
    the answer is only as good as the sweep's altitude resolution near the
    transition -- which is exactly where a dual bell's thrust changes fastest.
    Use a sweep with fine spacing there.
    """
    thrust = np.array(
        [sweep.thrust_at(float(a)) for a in trajectory.altitude]
    )
    return float(np.trapezoid(thrust, trajectory.time))


def compare_impulse(
    sweeps: Iterable[AltitudeSweep],
    trajectory: Trajectory,
    *,
    baseline: str | None = None,
) -> list[dict[str, Any]]:
    """Delivered impulse for several nozzles, as a percentage of a baseline.

    This is the headline number the project exists to produce.  ``baseline``
    names the sweep to compare against; it defaults to the first, and the
    convention worth keeping is that the baseline is the conical nozzle,
    because that is what the literature quotes everything against.
    """
    sweeps = list(sweeps)
    if not sweeps:
        raise ValueError("nothing to compare")
    reference_name = baseline or sweeps[0].name
    by_name = {s.name: s for s in sweeps}
    if reference_name not in by_name:
        raise KeyError(
            "baseline %r is not among the sweeps: %s"
            % (reference_name, ", ".join(by_name))
        )
    reference = delivered_impulse(by_name[reference_name], trajectory)
    if reference <= 0.0:
        raise ValueError("the baseline delivered no impulse; check the sweep")

    rows = []
    for sweep in sweeps:
        impulse = delivered_impulse(sweep, trajectory)
        rows.append(
            {
                "nozzle": sweep.name,
                "impulse": impulse,
                "impulse_vs_baseline_pct": 100.0 * (impulse / reference - 1.0),
                "baseline": reference_name,
                "trajectory": trajectory.name,
            }
        )
    return rows
