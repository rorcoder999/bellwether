"""The headline figures: altitude sweep with the transition band, design space.

Run: ``python dev_plots/plot_performance.py``.  Uses the publication style from
``ui.plots``, so what comes out is what would go in the paper.
"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from core.contours.conical import conical_contour  # noqa: E402
from core.contours.dualbell import dual_bell  # noqa: E402
from core.contours.rao import rao_contour  # noqa: E402
from core.performance import (  # noqa: E402
    Trajectory,
    altitude_sweep,
    compare_impulse,
    dual_bell_sweep,
)
from core.separation import TransitionPredictor, summerfield  # noqa: E402
from ui.plots import PlotStyle, plot_altitude_sweep, plot_contours, save  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
R_T, GAMMA, EPS = 0.05, 1.2, 45.0
CHAMBER = dict(
    chamber_pressure=5.0e6, chamber_temperature=3400.0, specific_gas_constant=355.0
)


def main() -> None:
    cone = conical_contour(
        throat_radius=R_T, area_ratio=EPS, half_angle=math.radians(15.0),
        gamma=GAMMA, n_points=300,
    )
    bell = rao_contour(
        throat_radius=R_T, area_ratio=EPS, theta_n=math.radians(33.0),
        theta_e=math.radians(7.0), gamma=GAMMA, percent_length=0.8, n_points=300,
    )
    base = rao_contour(
        throat_radius=R_T, area_ratio=80.0, theta_n=math.radians(33.0),
        theta_e=math.radians(7.0), gamma=GAMMA, percent_length=0.8, n_points=400,
    )
    duo = dual_bell(
        base=base, inflection_area_ratio=20.0, exit_area_ratio=EPS,
        inflection_angle_jump=math.radians(6.0), family="CP", n_points=60,
    )

    style = PlotStyle(base_font=8.5, width=6.2, height=4.0)
    altitudes = np.linspace(0.0, 45_000.0, 600)

    sweeps = [
        altitude_sweep(
            name="conical 15 deg", altitudes=altitudes, contour=cone,
            separation=summerfield(), **CHAMBER,
        ),
        altitude_sweep(
            name="fixed eps = 20 (base)", altitudes=altitudes, contour=duo.base,
            separation=summerfield(), **CHAMBER,
        ),
        altitude_sweep(
            name="Rao 80% bell", altitudes=altitudes, contour=bell,
            separation=summerfield(), **CHAMBER,
        ),
        dual_bell_sweep(design=duo, altitudes=altitudes, **CHAMBER),
    ]
    sweeps[-1] = type(sweeps[-1])(
        name="dual bell, CP", altitudes=sweeps[-1].altitudes,
        points=sweeps[-1].points, metadata=sweeps[-1].metadata,
    )

    predictions = TransitionPredictor(
        chamber_pressure=CHAMBER["chamber_pressure"]
    ).predict(duo)

    fig = plot_altitude_sweep(
        sweeps,
        transition_predictions=predictions,
        style=style,
        title="Specific impulse against altitude",
    )
    save(fig, HERE / "performance_altitude_sweep")

    fig = plot_contours(
        [cone, bell, duo.contour],
        style=style,
        highlight=duo.contour.name,
        title="Contour families, eps = %g" % EPS,
    )
    save(fig, HERE / "performance_contours")

    trajectory = Trajectory.linear_climb(burn_time=160.0, final_altitude=45_000.0)
    rows = compare_impulse(sweeps, trajectory, baseline="conical 15 deg")

    print()
    print("%-22s %14s %12s" % ("nozzle", "impulse [MN s]", "vs baseline"))
    print("-" * 52)
    for row in rows:
        print(
            "%-22s %14.4f %11.2f%%"
            % (row["nozzle"], row["impulse"] / 1e6, row["impulse_vs_baseline_pct"])
        )
    print()
    print("  trajectory: %s, %.0f s" % (trajectory.name, trajectory.burn_time))
    print()
    print("  Read that table with two caveats, both of which matter:")
    print("   1. The separation model gives every FIXED nozzle a clean,")
    print("      symmetric, optimally-truncated separation. Real uncontrolled")
    print("      separation is asymmetric and unsteady and recovers less --")
    print("      so this comparison flatters the fixed nozzles, which is")
    print("      exactly the advantage a dual bell exists to provide and")
    print("      exactly what a 1-D thrust model cannot see.")
    print("   2. Exit divergence angle dominates the result. The CP extension")
    print("      here ends at %.1f deg against the Rao bell's %.1f deg, and"
          % (math.degrees(duo.contour.exit_angle), math.degrees(bell.exit_angle)))
    print("      that costs more than altitude compensation returns on a")
    print("      trajectory spending most of its burn above transition.")
    for p in predictions:
        print(
            "  transition (%s): NPR %.1f, %.2f km"
            % (p.criterion, p.transition_npr, p.transition_altitude / 1000.0)
        )
    print()
    print("wrote: performance_altitude_sweep.{pdf,svg,png}, "
          "performance_contours.{pdf,svg,png}")


if __name__ == "__main__":
    main()
