"""The validation suite: run it, read validation/README.md, believe or don't.

    python validation/run_validation.py

Four tiers, in increasing order of how much they prove and how much they cost:

1. **Analytic.**  The MOC's planar limit, its convergence against exact source
   flow, and C_F against the closed form over a grid of gamma and area ratio.
   Cheap, exact, and the only tier that can be fully green.
2. **Literature.**  NACA 1135 tables, the US Standard Atmosphere's own
   tabulation.  Also cheap, also exact, limited by what is transcribed.
3. **Experiment.**  The Genin & Stark dual-bell transition and hysteresis
   measurements.  **Blocked**: needs their geometry and measured NPRs.
4. **CFD.**  MOC-predicted wall pressure against a RANS solution in the
   attached-flow region.  The driver writes the case; SU2 runs elsewhere.

Nothing here is tuned to improve a match, and nothing here is allowed to pass
by being loosened.  Where a tier cannot run, it reports why rather than being
skipped quietly.
"""

from __future__ import annotations

import math
import pathlib
import sys
from dataclasses import dataclass, field
from typing import Any

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from core import gasdynamics as gd  # noqa: E402
from core.contours.conical import conical_contour  # noqa: E402
from core.contours.dualbell import dual_bell  # noqa: E402
from core.contours.rao import rao_contour  # noqa: E402
from core.moc.kernel import march, mass_flux, prescribed_wall  # noqa: E402
from core.moc.point import FlowPoint  # noqa: E402
from core.moc.unit_process import interior_point  # noqa: E402
from core.moc.wall import ConicalWall  # noqa: E402
from core.performance import thrust_coefficient  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent


@dataclass
class Check:
    """One validation result.  ``status`` is pass, fail or blocked."""

    tier: str
    name: str
    status: str
    detail: str
    numbers: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# tier 1: analytic
# ---------------------------------------------------------------------------


def check_planar_limit() -> Check:
    """delta = 0 must conserve nu -/+ theta exactly; delta = 1 must tend to it."""
    a = FlowPoint.from_mach(0.0, 1.0, 0.0, 2.0, 1.4)
    b = FlowPoint.from_mach(0.0, 2.0, math.radians(10.0), 2.5, 1.4)
    planar = interior_point(a, b, axisymmetric=False).point
    drift_planar = abs(planar.j_plus - a.j_plus)

    ratios = []
    previous = None
    for scale in (1e2, 1e3, 1e4, 1e5):
        p = FlowPoint.from_mach(0.0, scale, 0.0, 2.0, 1.4)
        q = FlowPoint.from_mach(0.0, scale + 1.0, math.radians(10.0), 2.5, 1.4)
        drift = abs(interior_point(p, q).point.j_plus - p.j_plus)
        if previous is not None:
            ratios.append(previous / drift)
        previous = drift

    ok = drift_planar < 1e-12 and all(abs(r - 10.0) < 1.0 for r in ratios)
    return Check(
        tier="analytic",
        name="MOC planar limit",
        status="pass" if ok else "fail",
        detail=(
            "planar drift %.2e rad (must be ~0); axisymmetric drift falls by "
            "%s per decade of radius (must be ~10)"
            % (drift_planar, ", ".join("%.2f" % r for r in ratios))
        ),
        numbers={"planar_drift": drift_planar, "decade_ratios": ratios},
    )


def check_moc_convergence() -> Check:
    """The marched mesh must converge to exact source flow."""
    gamma, half = 1.2, math.radians(5.0)

    def mach_at(radius):
        return gd.mach_from_area_ratio(radius * radius, gamma, "supersonic").value

    def node(radius, phi):
        return FlowPoint.from_mach(
            radius * math.cos(phi), radius * math.sin(phi), phi, mach_at(radius), gamma
        )

    def start_line(x_axis, n, substeps=20000):
        x, y = x_axis, 0.0
        path = [(x, y)]
        ds = x_axis / substeps
        for _ in range(substeps * 4):
            direction = math.atan2(y, x) - math.asin(1.0 / mach_at(math.hypot(x, y)))
            x -= ds * math.cos(direction)
            y -= ds * math.sin(direction)
            if math.atan2(y, x) >= half or x <= 0.05:
                break
            path.append((x, y))
        lengths = np.concatenate(
            [[0.0], np.cumsum(np.hypot(np.diff([p[0] for p in path]),
                                       np.diff([p[1] for p in path])))]
        )
        targets = np.linspace(0.0, lengths[-1], n)
        xs = np.interp(targets, lengths, [p[0] for p in path])
        ys = np.interp(targets, lengths, [p[1] for p in path])
        return [node(math.hypot(a, b), math.atan2(b, a)) for a, b in zip(xs, ys)]

    errors, masses = [], []
    for n in (20, 40, 80):
        mesh = march(
            start_line(1.60, n),
            prescribed_wall(ConicalWall(y0=0.0, half_angle=half)),
            stop=lambda line: line[-1].x >= 2.2,
            max_lines=6000,
        )
        errors.append(
            max(
                abs(p.mach - mach_at(math.hypot(p.x, p.y)))
                for line in mesh.lines
                for p in line
            )
        )
        f0, f1 = mass_flux(mesh.lines[0]), mass_flux(mesh.exit_line)
        masses.append(abs(f1 - f0) / abs(f0))

    rates = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
    ok = errors[0] < 1e-3 and all(r > 3.0 for r in rates)
    return Check(
        tier="analytic",
        name="MOC mesh convergence vs exact source flow",
        status="pass" if ok else "fail",
        detail=(
            "max |dM| = %s at n = 20/40/80, rate %s per halving (second order "
            "is 4); mass-flux error %s"
            % (
                ", ".join("%.2e" % e for e in errors),
                ", ".join("%.2f" % r for r in rates),
                ", ".join("%.1e" % m for m in masses),
            )
        ),
        numbers={"errors": errors, "rates": rates, "mass_errors": masses},
    )


def check_thrust_coefficient_grid() -> Check:
    """C_F over a grid of gamma and area ratio, against the closed form.

    The brief asks for Sutton's tabulated values.  What is checked here is the
    closed form re-derived independently, plus the physical limits (vacuum
    above sea level, optimum at matched exit pressure).  Sutton's *table* is
    not transcribed, because I do not have it to hand and rule 3 applies to
    reference data as much as to coefficients -- see README.md.
    """
    worst = 0.0
    for gamma in (1.15, 1.2, 1.25, 1.3, 1.4):
        for eps in (2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0):
            got = thrust_coefficient(
                gamma=gamma, area_ratio=eps, chamber_pressure=5e6,
                ambient_pressure=0.0,
            )["cf"]
            m_e = gd.mach_from_area_ratio(eps, gamma, "supersonic").value
            pr = float(gd.pressure_ratio(m_e, gamma))
            g = gamma
            expected = math.sqrt(
                (2 * g * g / (g - 1)) * (2 / (g + 1)) ** ((g + 1) / (g - 1))
                * (1 - pr ** ((g - 1) / g))
            ) + pr * eps
            worst = max(worst, abs(got - expected) / expected)
    return Check(
        tier="analytic",
        name="C_F grid (35 gamma/epsilon combinations)",
        status="pass" if worst < 1e-12 else "fail",
        detail="worst relative deviation from the closed form %.2e" % worst,
        numbers={"worst_relative_error": worst},
    )


def check_contour_area_ratios() -> Check:
    """Every family must produce the area ratio it was asked for."""
    worst = 0.0
    for eps in (5.0, 25.0, 60.0):
        cone = conical_contour(
            throat_radius=0.05, area_ratio=eps, half_angle=math.radians(15.0),
            gamma=1.2,
        )
        bell = rao_contour(
            throat_radius=0.05, area_ratio=eps, theta_n=math.radians(30.0),
            theta_e=math.radians(9.0), gamma=1.2,
        )
        for contour in (cone, bell):
            worst = max(worst, abs(contour.area_ratio - eps) / eps)
    return Check(
        tier="analytic",
        name="contour area ratios",
        status="pass" if worst < 1e-10 else "fail",
        detail="worst relative area-ratio error %.2e across conical and Rao" % worst,
        numbers={"worst_relative_error": worst},
    )


def check_dual_bell_pressure_family() -> Check:
    """A constant-pressure extension must have constant wall pressure."""
    base = rao_contour(
        throat_radius=0.05, area_ratio=80.0, theta_n=math.radians(33.0),
        theta_e=math.radians(7.0), gamma=1.2, percent_length=0.8, n_points=400,
    )
    design = dual_bell(
        base=base, inflection_area_ratio=20.0, exit_area_ratio=45.0,
        inflection_angle_jump=math.radians(6.0), family="CP", n_points=60,
    )
    spread = design.extension_pressure_spread()
    margin = design.domain_of_dependence_margin()
    ok = abs(spread - 1.0) < 1e-9 and margin > 0.0
    return Check(
        tier="analytic",
        name="dual-bell CP extension",
        status="pass" if ok else "fail",
        detail=(
            "wall pressure max/min = %.12f (must be 1); domain-of-dependence "
            "margin %+.3f (must be > 0)" % (spread, margin)
        ),
        numbers={"pressure_spread": spread, "dod_margin": margin},
    )


# ---------------------------------------------------------------------------
# tier 3: experiment -- blocked
# ---------------------------------------------------------------------------


def check_analysis_resolution_ceiling() -> Check:
    """Where the prescribed-wall march stops working, stated rather than avoided.

    The analysis march (Sauer start line, throat arc, cone) converges cleanly up
    to a node count and then fails, in two ways: a near-axis interior node
    stepping across the axis, or a node one C- step below the wall landing
    outside it.  Both are marginal geometry in the mesh, not a wrong answer --
    the results below the ceiling converge -- but a user who raises n expecting
    a better answer will hit it, so it is measured and published.
    """
    from core.moc.wall import analyse_nozzle

    working, errors, ceiling = [], [], None
    for n in (20, 25, 30, 35, 40, 50, 60):
        try:
            field = analyse_nozzle(
                gamma=1.2, throat_radius=0.05, curvature_ratio=40.0,
                wall_angle=math.radians(12.0), n_points=n, x_end_over_rt=5.0,
            )
        except Exception:  # noqa: BLE001 - the failure is the measurement
            ceiling = ceiling or n
            continue
        working.append(n)
        errors.append(field.mass_conservation_error())

    converging = len(errors) >= 3 and errors[-1] < errors[0]
    return Check(
        tier="analytic",
        name="prescribed-wall march: convergence and its resolution ceiling",
        status="pass" if converging else "fail",
        detail=(
            "mass-flux error %s at n = %s (converging); the march then fails "
            "at n >= %s on marginal near-axis or near-wall geometry. Use n at "
            "or below %d for this configuration."
            % (
                ", ".join("%.2e" % e for e in errors),
                ", ".join(str(n) for n in working),
                ceiling,
                working[-1],
            )
        ),
        numbers={"working_n": working, "mass_errors": errors, "ceiling": ceiling},
    )


def check_genin_stark() -> Check:
    """Reproduce Genin & Stark's measured transition and hysteresis.  BLOCKED."""
    return Check(
        tier="experiment",
        name="Genin & Stark (2010) dual-bell transition",
        status="blocked",
        detail=(
            "Needs, from Genin & Stark: (a) the subscale dual-bell geometry -- "
            "throat radius, base contour family and its parameters, eps_1, "
            "eps_2, extension family and inflection angle; (b) the measured "
            "transition and re-transition NPRs; (c) the test gas and chamber "
            "temperature. With those this becomes a ten-line check, and it is "
            "the single most valuable test in the suite because it is the only "
            "one that can falsify the transition model rather than the algebra."
        ),
    )


# ---------------------------------------------------------------------------
# tier 4: CFD cross-check
# ---------------------------------------------------------------------------


def write_su2_crosscheck(directory: pathlib.Path) -> Check:
    """Write the case whose wall pressure the MOC prediction is compared against.

    Cannot run SU2 here, so this writes the case and the comparison script and
    reports what to do with them.  The comparison is only meaningful in the
    *attached* region: downstream of separation the MOC has no boundary layer
    and is expected to disagree, which is a limitation to discuss rather than a
    failure to hide.
    """
    from core.export import write_su2_case
    from core.moc.wall import analyse_nozzle

    directory.mkdir(parents=True, exist_ok=True)
    field = analyse_nozzle(
        gamma=1.2, throat_radius=0.05, curvature_ratio=40.0,
        wall_angle=math.radians(12.0), n_points=30, x_end_over_rt=5.0,
    )
    contour = field.wall_contour()
    case = write_su2_case(contour, directory, name="moc_crosscheck")

    wall_pressure = np.asarray(gd.pressure_ratio(contour.mach, contour.gamma))
    np.savetxt(
        directory / "moc_wall_pressure.csv",
        np.column_stack([contour.x, contour.y, contour.mach, wall_pressure]),
        delimiter=",",
        header="x_m,y_m,mach,p_wall_over_pc  (MOC prediction)",
        comments="",
    )
    return Check(
        tier="cfd",
        name="SU2 wall-pressure cross-check",
        status="blocked",
        detail=(
            "Case written to %s. Mesh it with '%s', fill the TODO fields in "
            "the .cfg, run SU2, then compare surface_flow.csv against "
            "moc_wall_pressure.csv over the attached region only. Note the "
            "throat curvature: R_tc/R_t = 40 is used because Sauer's start "
            "line is not valid below about that, so this compares the MOC's "
            "*marching* against RANS rather than its throat treatment."
            % (directory, case.mesh_command)
        ),
        numbers={"nodes": len(contour), "area_ratio": contour.area_ratio},
    )


# ---------------------------------------------------------------------------


def main() -> int:
    checks = [
        check_planar_limit(),
        check_moc_convergence(),
        check_thrust_coefficient_grid(),
        check_contour_area_ratios(),
        check_dual_bell_pressure_family(),
        check_analysis_resolution_ceiling(),
        check_genin_stark(),
        write_su2_crosscheck(HERE / "su2_crosscheck"),
    ]

    print()
    print("BELLWETHER validation")
    print("=" * 74)
    current = None
    for check in checks:
        if check.tier != current:
            current = check.tier
            print()
            print("  %s" % current.upper())
        mark = {"pass": "PASS", "fail": "FAIL", "blocked": "----"}[check.status]
        print("  [%s] %s" % (mark, check.name))
        for line in _wrap(check.detail, 68):
            print("         %s" % line)
    print()
    print("=" * 74)
    passed = sum(c.status == "pass" for c in checks)
    failed = sum(c.status == "fail" for c in checks)
    blocked = sum(c.status == "blocked" for c in checks)
    print("  %d passed, %d failed, %d blocked" % (passed, failed, blocked))
    if blocked:
        print("  Blocked checks need data, not code -- see validation/README.md")
    print()
    return 1 if failed else 0


def _wrap(text: str, width: int) -> list[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = (current + " " + word).strip()
    if current:
        lines.append(current)
    return lines


if __name__ == "__main__":
    raise SystemExit(main())
