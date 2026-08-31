"""The GUI's computation layer, with no widgets in it.

Kept separate from :mod:`ui.app` for two reasons.  It is testable without a
display, which is most of why it exists; and it makes the boundary obvious --
this module may call into ``core`` and may not import tkinter, and the app
module is the other way round.  Nothing here reimplements any geometry: the
viewer regenerates by calling the same tested library the CLI does.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from core.contours.base import Contour
from core.contours.conical import conical_contour
from core.contours.dualbell import EXTENSION_FAMILIES, dual_bell
from core.contours.rao import rao_contour
from core.performance import (
    Trajectory,
    altitude_sweep,
    compare_impulse,
    dual_bell_sweep,
)
from core.separation import TransitionPredictor, summerfield

__all__ = ["DesignInputs", "DesignResult", "compute", "FAMILIES"]

FAMILIES = tuple(f for f in EXTENSION_FAMILIES if f != "CM")


@dataclass(frozen=True)
class DesignInputs:
    """Everything the viewer lets you change.  SI except where named otherwise."""

    gamma: float = 1.2
    throat_radius: float = 0.05          # [m]
    chamber_pressure: float = 5.0e6      # [Pa]
    chamber_temperature: float = 3400.0  # [K]
    gas_constant: float = 355.0          # [J/(kg K)]

    eps_1: float = 20.0                  # inflection area ratio [-]
    eps_2: float = 45.0                  # exit area ratio [-]
    angle_jump_deg: float = 6.0          # inflection corner [deg]
    family: str = "CP"
    pressure_ratio_end: float = 1.0      # PPG/NPG only

    theta_n_deg: float = 33.0            # base bell initial angle [deg]
    theta_e_deg: float = 7.0             # base bell exit angle [deg]
    percent_length: float = 0.8

    n_points: int = 40                   # mesh resolution for the extension
    max_altitude: float = 45_000.0       # [m]
    burn_time: float = 160.0             # [s]

    def replace(self, **kwargs) -> "DesignInputs":
        return replace(self, **kwargs)

    def validate(self) -> str | None:
        """A human-readable reason this cannot be built, or None."""
        if self.eps_2 <= self.eps_1:
            return "exit area ratio must exceed the inflection area ratio"
        if self.angle_jump_deg <= 0.0:
            return "the inflection is a corner: the angle jump must be > 0"
        if self.theta_e_deg >= self.theta_n_deg:
            return "the base bell's exit angle must be below its initial angle"
        if self.family == "PPG" and self.pressure_ratio_end <= 1.0:
            return "a positive pressure gradient needs p_end/p_1 > 1"
        if self.family == "NPG" and self.pressure_ratio_end >= 1.0:
            return "a negative pressure gradient needs p_end/p_1 < 1"
        return None


@dataclass
class DesignResult:
    """What the viewer draws, or why it cannot.

    ``error`` is not an exception escaping: the library refuses impossible
    designs with a reason, and a design tool's job is to show that reason
    rather than to crash or, worse, to draw the last good geometry as though
    it were the current one.
    """

    inputs: DesignInputs
    ok: bool
    error: str = ""
    contours: list[Contour] = field(default_factory=list)
    sweeps: list[Any] = field(default_factory=list)
    predictions: tuple = ()
    readout: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    design: Any = None
    elapsed: float = 0.0


def compute(inputs: DesignInputs) -> DesignResult:
    """Build every geometry and sweep the viewer shows, or explain the failure."""
    started = time.time()
    problem = inputs.validate()
    if problem:
        return DesignResult(inputs=inputs, ok=False, error=problem)

    try:
        base = rao_contour(
            throat_radius=inputs.throat_radius,
            area_ratio=max(inputs.eps_2 * 1.6, inputs.eps_1 * 2.0),
            theta_n=math.radians(inputs.theta_n_deg),
            theta_e=math.radians(inputs.theta_e_deg),
            gamma=inputs.gamma,
            percent_length=inputs.percent_length,
            n_points=300,
        )
        design = dual_bell(
            base=base,
            inflection_area_ratio=inputs.eps_1,
            exit_area_ratio=inputs.eps_2,
            inflection_angle_jump=math.radians(inputs.angle_jump_deg),
            family=inputs.family,
            pressure_ratio_end=inputs.pressure_ratio_end,
            n_points=inputs.n_points,
        )
        reference_bell = rao_contour(
            throat_radius=inputs.throat_radius,
            area_ratio=inputs.eps_2,
            theta_n=math.radians(inputs.theta_n_deg),
            theta_e=math.radians(inputs.theta_e_deg),
            gamma=inputs.gamma,
            percent_length=inputs.percent_length,
            n_points=300,
        )
        cone = conical_contour(
            throat_radius=inputs.throat_radius,
            area_ratio=inputs.eps_2,
            half_angle=math.radians(15.0),
            gamma=inputs.gamma,
            n_points=300,
        )
    except Exception as exc:  # noqa: BLE001 - the message is the product
        return DesignResult(
            inputs=inputs, ok=False, error="%s" % exc,
            elapsed=time.time() - started,
        )

    chamber = dict(
        chamber_pressure=inputs.chamber_pressure,
        chamber_temperature=inputs.chamber_temperature,
        specific_gas_constant=inputs.gas_constant,
    )
    altitudes = np.linspace(0.0, inputs.max_altitude, 320)
    sweeps = [
        altitude_sweep(
            name="conical 15 deg", altitudes=altitudes, contour=cone,
            separation=summerfield(), **chamber,
        ),
        altitude_sweep(
            name="fixed eps_1 base", altitudes=altitudes, contour=design.base,
            separation=summerfield(), **chamber,
        ),
        altitude_sweep(
            name="Rao bell at eps_2", altitudes=altitudes, contour=reference_bell,
            separation=summerfield(), **chamber,
        ),
    ]
    duo_sweep = dual_bell_sweep(design=design, altitudes=altitudes, **chamber)
    duo_sweep = type(duo_sweep)(
        name="dual bell, %s" % inputs.family,
        altitudes=duo_sweep.altitudes,
        points=duo_sweep.points,
        metadata=duo_sweep.metadata,
    )
    sweeps.append(duo_sweep)

    predictions = TransitionPredictor(
        chamber_pressure=inputs.chamber_pressure
    ).predict(design)

    trajectory = Trajectory.linear_climb(
        burn_time=inputs.burn_time, final_altitude=inputs.max_altitude
    )
    impulse = compare_impulse(sweeps, trajectory, baseline="conical 15 deg")
    by_name = {row["nozzle"]: row for row in impulse}

    readout = [
        ("length / R_t", "%.3f" % (design.contour.length / inputs.throat_radius)),
        ("extension / R_t", "%.3f" % (design.extension.length / inputs.throat_radius)),
        ("exit angle", "%.2f deg" % math.degrees(design.contour.exit_angle)),
        ("divergence loss", "%.4f" % design.contour.divergence_loss()),
        ("wall p spread", "%.6f" % design.extension_pressure_spread()),
        ("dod margin", "%+.3f" % design.domain_of_dependence_margin()),
        ("mesh residual", "%.1e" % design.metadata["worst_residual"]),
    ]
    for prediction in predictions:
        readout.append(
            (
                "transition (%s)" % prediction.criterion,
                "%.2f km  NPR %.0f"
                % (prediction.transition_altitude / 1000.0, prediction.transition_npr),
            )
        )
        readout.append(
            ("hysteresis", "%.2f NPR" % prediction.hysteresis_width)
        )
        readout.append(("sneak risk", "yes" if prediction.sneak_risk else "no"))
    readout.append(
        (
            "impulse vs cone",
            "%+.2f %%" % by_name[duo_sweep.name]["impulse_vs_baseline_pct"],
        )
    )
    readout.append(
        (
            "impulse vs eps_1",
            "%+.2f %%"
            % (
                100.0
                * (
                    by_name[duo_sweep.name]["impulse"]
                    / by_name["fixed eps_1 base"]["impulse"]
                    - 1.0
                )
            ),
        )
    )

    warnings: list[str] = []
    if len(predictions) == 1:
        warnings.append(
            "Only one separation criterion is implemented, so the transition "
            "figure is one criterion's answer, not a consensus. Three more are "
            "stubbed awaiting their sources -- see core/separation.py."
        )
    if design.domain_of_dependence_margin() < 0.15:
        warnings.append(
            "Domain-of-dependence margin is thin (%.3f). The prescribed "
            "boundary at the bottom of the extension mesh is close to being "
            "able to influence the wall; raise the node count or shorten the "
            "extension." % design.domain_of_dependence_margin()
        )
    assumption = design.start_line_assumption()
    if assumption["relative_difference"] > 0.25:
        warnings.append(
            "The source-flow inflection state differs from the 1-D value by "
            "%.0f%%, so the extension was generated for a flow the real base "
            "nozzle may not have."
            % (100.0 * assumption["relative_difference"])
        )

    return DesignResult(
        inputs=inputs,
        ok=True,
        contours=[cone, reference_bell, design.contour],
        sweeps=sweeps,
        predictions=predictions,
        readout=readout,
        warnings=warnings,
        design=design,
        elapsed=time.time() - started,
    )
