"""End-to-end demonstration: contours in, CFD cases out.

Builds one nozzle of each family that currently works, prints them side by
side, and writes every export format for each into ``runs/``.  It is the
fastest way to confirm that a fresh checkout is wired up correctly, and it is
what ``bellwether.bat demo`` runs.

Nothing here is a fixed expectation -- the numbers printed are computed, so if
a change moves them the demo shows it rather than hiding it behind a pass.
"""

from __future__ import annotations

import math
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from core.contours.conical import conical_contour  # noqa: E402
from core.contours.dualbell import dual_bell  # noqa: E402
from core.contours.rao import rao_contour  # noqa: E402
from core.export import write_csv, write_spline, write_su2_case  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "runs"

# A representative upper-stage-ish design point.
R_T = 0.05        # throat radius [m]
GAMMA = 1.2       # ratio of specific heats [-]
EPS = 45.0        # exit area ratio [-]
EPS_1 = 20.0      # dual-bell inflection area ratio [-]


def build():
    """One contour of each family that is currently implemented."""
    cone = conical_contour(
        throat_radius=R_T,
        area_ratio=EPS,
        half_angle=math.radians(15.0),
        gamma=GAMMA,
        n_points=300,
    )
    bell = rao_contour(
        throat_radius=R_T,
        area_ratio=EPS,
        theta_n=math.radians(33.0),
        theta_e=math.radians(7.0),
        gamma=GAMMA,
        percent_length=0.8,
        n_points=300,
    )
    # the dual bell's base has to reach past the inflection, so it is a longer
    # bell truncated at eps_1 and continued by a designed extension
    base = rao_contour(
        throat_radius=R_T,
        area_ratio=80.0,
        theta_n=math.radians(33.0),
        theta_e=math.radians(7.0),
        gamma=GAMMA,
        percent_length=0.8,
        n_points=400,
    )
    duo = dual_bell(
        base=base,
        inflection_area_ratio=EPS_1,
        exit_area_ratio=EPS,
        inflection_angle_jump=math.radians(6.0),
        family="CP",
        n_points=60,
    )
    return cone, bell, duo


def main() -> int:
    started = time.time()
    print()
    print("BELLWETHER demo -- R_t = %g m, gamma = %g, eps = %g" % (R_T, GAMMA, EPS))
    print()

    cone, bell, duo = build()
    contours = [cone, bell, duo.contour]

    print(
        "%-26s %8s %9s %10s %9s"
        % ("contour", "eps", "L / R_t", "exit ang", "lambda")
    )
    print("-" * 66)
    for contour in contours:
        s = contour.summary()
        print(
            "%-26s %8.2f %9.2f %9.2f d %9.4f"
            % (
                s["name"],
                s["area_ratio"],
                s["length_over_rt"],
                s["exit_angle_deg"],
                s["divergence_loss"],
            )
        )
    print()
    print(
        "  bell vs cone: %.1f%% shorter, %.2f%% less divergence loss"
        % (
            100.0 * (1.0 - bell.length / cone.length),
            100.0 * (bell.divergence_loss() / cone.divergence_loss() - 1.0),
        )
    )
    print(
        "  dual bell:    eps_1 = %g -> eps_2 = %g, %s extension, "
        "wall pressure spread %.6f"
        % (
            duo.inflection_area_ratio,
            duo.exit_area_ratio,
            duo.family,
            duo.extension_pressure_spread(),
        )
    )
    print(
        "                domain-of-dependence margin %+.3f (must be > 0)"
        % duo.domain_of_dependence_margin()
    )

    OUT.mkdir(parents=True, exist_ok=True)
    print()
    print("writing exports to %s" % OUT)
    written = 0
    for contour in contours:
        stem = "".join(
            c if (c.isalnum() or c in "-_") else "_" for c in contour.name
        )
        write_csv(contour, OUT / (stem + ".csv"))
        write_spline(contour, OUT / (stem + ".json"))
        case = write_su2_case(contour, OUT, name=stem)
        written += 4
        print("  %-30s -> csv, spline, geo, cfg" % stem)

    print()
    print("  mesh one with:  %s" % case.mesh_command)
    print("  then edit the TODO fields in the .cfg before running SU2.")
    print()
    print("%d files in %.1fs" % (written, time.time() - started))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
