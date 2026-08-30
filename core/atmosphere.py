"""US Standard Atmosphere 1976, to 86 km.

Needed twice over: phase 5 turns a transition NPR into a transition altitude,
and phase 6 sweeps performance against altitude.  Both want the same model, so
it lives here rather than in either.

This is a *defined* model, not an empirical correlation -- the layer table
below is the standard's own definition of the atmosphere, not a fit to
measurements -- so the constants are transcribed rather than derived, and the
tests check them against the standard's published tabulation.

References
----------
"U.S. Standard Atmosphere, 1976", NOAA-S/T 76-1562, NASA-TM-X-74335, U.S.
Government Printing Office, 1976.  Layer base altitudes and lapse rates are
Table 4; the base pressures are the values the standard tabulates at those
altitudes.

Caveats worth stating before anyone reads a transition altitude off it
----------------------------------------------------------------------
The standard is a *mean* atmosphere.  Real ambient pressure at a given
altitude varies with latitude, season and weather by several percent near the
ground, and a transition altitude computed from it inherits that.  For a
launch-day prediction, use the measured sounding; :func:`altitude_for_pressure`
takes any pressure, so a measured profile substitutes directly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "AtmosphereState",
    "R_AIR",
    "GAMMA_AIR",
    "EARTH_RADIUS",
    "MAX_ALTITUDE",
    "state_at",
    "pressure_at",
    "temperature_at",
    "density_at",
    "altitude_for_pressure",
]

#: Specific gas constant for the standard's mean molecular weight [J/(kg*K)]:
#: R* / M0 = 8.31432 / 0.0289644.
R_AIR = 287.05287

#: Ratio of specific heats for air in the standard [-].
GAMMA_AIR = 1.400

#: Standard gravity [m/s^2].
G0 = 9.80665

#: The standard's effective Earth radius for the geometric-to-geopotential
#: conversion [m].  Not the mean radius: it is defined to make g vary correctly.
EARTH_RADIUS = 6_356_766.0

#: The model is defined to 86 km geometric; above that it needs the upper
#: atmosphere tables, which nothing in this project reaches.
MAX_ALTITUDE = 86_000.0

# Layer base geopotential altitude [m], lapse rate [K/m], base temperature [K],
# base pressure [Pa].
_LAYERS = (
    (0.0, -0.0065, 288.15, 101325.0),
    (11_000.0, 0.0, 216.65, 22_632.06),
    (20_000.0, 0.001, 216.65, 5_474.889),
    (32_000.0, 0.0028, 228.65, 868.0187),
    (47_000.0, 0.0, 270.65, 110.9063),
    (51_000.0, -0.0028, 270.65, 66.93887),
    (71_000.0, -0.002, 214.65, 3.956420),
)

_TOP_GEOPOTENTIAL = 84_852.0  # geopotential altitude of the 86 km ceiling


@dataclass(frozen=True)
class AtmosphereState:
    """Ambient conditions at one altitude.  SI throughout."""

    altitude: float       # geometric altitude [m]
    pressure: float       # [Pa]
    temperature: float    # [K]
    density: float        # [kg/m^3]
    speed_of_sound: float  # [m/s]


def _geopotential(altitude: float) -> float:
    """Geometric altitude [m] -> geopotential altitude [m]."""
    return EARTH_RADIUS * altitude / (EARTH_RADIUS + altitude)


def _layer(geopotential: float):
    for base in reversed(_LAYERS):
        if geopotential >= base[0]:
            return base
    return _LAYERS[0]


def _check(altitude: float) -> float:
    altitude = float(altitude)
    if not math.isfinite(altitude):
        raise ValueError("altitude [m] must be finite")
    if altitude < -5_000.0:
        raise ValueError(
            "altitude %g m is below the model's -5 km floor" % altitude
        )
    if altitude > MAX_ALTITUDE:
        raise ValueError(
            "altitude %g m is above the model's 86 km ceiling; above that the "
            "1976 standard needs its upper-atmosphere tables, which are not "
            "implemented because nothing in this project reaches them"
            % altitude
        )
    return altitude


def temperature_at(altitude: float) -> float:
    """Ambient temperature [K] at geometric altitude [m]."""
    h = _geopotential(_check(altitude))
    h_b, lapse, t_b, _ = _layer(h)
    return t_b + lapse * (h - h_b)


def pressure_at(altitude: float) -> float:
    """Ambient pressure [Pa] at geometric altitude [m]."""
    h = _geopotential(_check(altitude))
    h_b, lapse, t_b, p_b = _layer(h)
    if lapse == 0.0:
        return p_b * math.exp(-G0 * (h - h_b) / (R_AIR * t_b))
    t = t_b + lapse * (h - h_b)
    return p_b * (t / t_b) ** (-G0 / (lapse * R_AIR))


def density_at(altitude: float) -> float:
    """Ambient density [kg/m^3] at geometric altitude [m]."""
    return pressure_at(altitude) / (R_AIR * temperature_at(altitude))


def state_at(altitude: float) -> AtmosphereState:
    """Everything at once, which is what a performance sweep wants."""
    t = temperature_at(altitude)
    p = pressure_at(altitude)
    return AtmosphereState(
        altitude=float(altitude),
        pressure=p,
        temperature=t,
        density=p / (R_AIR * t),
        speed_of_sound=math.sqrt(GAMMA_AIR * R_AIR * t),
    )


def altitude_for_pressure(pressure: float) -> float:
    """Invert the model: geometric altitude [m] at an ambient pressure [Pa].

    This is the function that turns a transition NPR into a transition
    altitude, so it is worth being explicit that it inverts *this* model.  Feed
    it a measured sounding's pressure and it will still answer, but the answer
    is then only as good as the standard atmosphere is on the day.

    Solved by bisection on a monotonic function -- pressure falls strictly with
    altitude everywhere in the model, isothermal layers included.
    """
    pressure = float(pressure)
    if not math.isfinite(pressure) or pressure <= 0.0:
        raise ValueError("pressure [Pa] must be finite and > 0")
    top = pressure_at(MAX_ALTITUDE)
    bottom = pressure_at(-5_000.0)
    if pressure < top:
        raise ValueError(
            "pressure %g Pa is below the model's 86 km ceiling value of %g Pa; "
            "a nozzle that transitions here is effectively a vacuum nozzle"
            % (pressure, top)
        )
    if pressure > bottom:
        raise ValueError(
            "pressure %g Pa is above the model's -5 km floor value of %g Pa"
            % (pressure, bottom)
        )
    lo, hi = -5_000.0, MAX_ALTITUDE
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if pressure_at(mid) > pressure:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def pressure_profile(altitudes) -> np.ndarray:
    """Vectorised ambient pressure [Pa] over an array of altitudes [m]."""
    return np.array([pressure_at(float(a)) for a in np.asarray(altitudes)])
