"""Phase-2 evidence: planar-limit residuals, unit-process order, mesh convergence.

Run: ``python dev_plots/plot_moc.py``.  Prints the planar-limit residual table
and writes three PNGs next to this file.

Everything here uses spherical source flow as the reference, because it is an
exact solution of the axisymmetric equations -- so "the answer" is known, not
estimated from the finest mesh.
"""

from __future__ import annotations

import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from core import gasdynamics as gd  # noqa: E402
from core.moc.kernel import march, mass_flux, prescribed_wall  # noqa: E402
from core.moc.point import FlowPoint  # noqa: E402
from core.moc.unit_process import (  # noqa: E402
    axis_point,
    interior_point,
    wall_point,
)
from core.moc.wall import ConicalWall  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
G = 1.2
GAMMA_PLANAR = 1.4
HALF = math.radians(5.0)


def mach_at(radius: float) -> float:
    return gd.mach_from_area_ratio(radius * radius, G, "supersonic").value


def source_node(radius: float, phi: float) -> FlowPoint:
    return FlowPoint.from_mach(
        radius * math.cos(phi), radius * math.sin(phi), phi, mach_at(radius), G
    )


# ---------------------------------------------------------------------------
# 1. planar limit
# ---------------------------------------------------------------------------


def planar_limit_table():
    """Print the residual table and return it for plotting.

    Two columns matter.  ``delta = 0`` is the exact planar limit: the invariant
    drift must be at solver round-off, full stop.  ``delta = 1`` at increasing
    radius is the approach to that limit: the drift must fall like 1/y, which
    is what proves the axisymmetric term is present and correctly scaled rather
    than merely absent.
    """
    def pair(y):
        a = FlowPoint.from_mach(0.0, y, 0.0, 2.0, GAMMA_PLANAR)
        b = FlowPoint.from_mach(0.0, y + 1.0, math.radians(10.0), 2.5, GAMMA_PLANAR)
        return a, b

    print()
    print("PLANAR-LIMIT RESIDUALS  (gamma = 1.4, nodes 1 m apart, M = 2.0 / 2.5)")
    print("  drift = |(nu - theta)_new - (nu - theta)_parent| along C+, in rad")
    print()
    print(f"  {'y [m]':>10}  {'delta = 0':>12}  {'delta = 1':>12}  {'ratio/decade':>13}")
    ys = [1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6]
    planar, axi = [], []
    for y in ys:
        a, b = pair(y)
        p = interior_point(a, b, axisymmetric=False).point
        q = interior_point(a, b, axisymmetric=True).point
        planar.append(abs(p.j_plus - a.j_plus))
        axi.append(abs(q.j_plus - a.j_plus))
        ratio = f"{axi[-2] / axi[-1]:>13.2f}" if len(axi) > 1 else f"{'-':>13}"
        print(f"  {y:>10.0e}  {planar[-1]:>12.3e}  {axi[-1]:>12.3e}  {ratio}")
    print()
    print(f"  worst planar drift: {max(planar):.3e} rad  (solver tolerance 1e-11)")
    print()
    return ys, planar, axi


def plot_planar_limit(ys, planar, axi):
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.loglog(ys, np.maximum(axi, 1e-20), "o-", lw=1.2, label="axisymmetric (delta = 1)")
    ax.loglog(
        ys, np.maximum(planar, 1e-20), "s-", lw=1.2, label="planar (delta = 0)"
    )
    ax.loglog(ys, [axi[0] * ys[0] / y for y in ys], "k:", lw=0.9, label="1/y reference")
    ax.axhline(1e-11, color="0.6", lw=0.8, ls="--")
    ax.text(ys[1], 1.4e-11, "solver tolerance", fontsize=7, color="0.4")
    ax.set_xlabel("distance of the nodes from the axis, y [m]")
    ax.set_ylabel("drift of nu - theta along C+  [rad]")
    ax.set_title("Planar limit: the axisymmetric term vanishes as 1/y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "moc_planar_limit.png", dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. unit-process order against exact source flow
# ---------------------------------------------------------------------------


def plot_unit_process_order():
    hs = [0.16, 0.08, 0.04, 0.02, 0.01, 0.005]
    curves = {"interior": [], "axis": [], "wall": []}
    for h in hs:
        node = interior_point(source_node(2.0, 0.40), source_node(2.0, 0.40 + h)).point
        curves["interior"].append(_error(node))
        node = axis_point(source_node(2.0, h)).point
        curves["axis"].append(_error(node))
        node = wall_point(
            source_node(2.0, 0.40 - h), ConicalWall(y0=0.0, half_angle=0.40)
        ).point
        curves["wall"].append(_error(node))

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for name, errs in curves.items():
        ax.loglog(hs, errs, "o-", lw=1.2, label=name)
    ref = [curves["axis"][0] * (h / hs[0]) ** 2 for h in hs]
    ax.loglog(hs, ref, "k:", lw=0.9, label="second order")
    ax.set_xlabel("nodal spacing h [rad of source-flow ray angle]")
    ax.set_ylabel("|error| in nu and theta vs exact source flow [rad]")
    ax.set_title("Unit processes against an exact axisymmetric solution")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "moc_unit_process_order.png", dpi=140)
    plt.close(fig)


def _error(node) -> float:
    radius = math.hypot(node.x, node.y)
    nu_exact = float(gd.prandtl_meyer(mach_at(radius), G))
    theta_exact = math.atan2(node.y, node.x)
    return abs(node.nu - nu_exact) + abs(node.theta - theta_exact)


# ---------------------------------------------------------------------------
# 3. mesh convergence, and why the start line decides it
# ---------------------------------------------------------------------------


def spherical_cap(radius, n):
    return [source_node(radius, HALF * i / (n - 1)) for i in range(n)]


def cminus_start_line(x_axis, n, substeps=20000):
    x, y = x_axis, 0.0
    path = [(x, y)]
    ds = x_axis / substeps
    for _ in range(substeps * 4):
        r = math.hypot(x, y)
        direction = math.atan2(y, x) - math.asin(1.0 / mach_at(r))
        x -= ds * math.cos(direction)
        y -= ds * math.sin(direction)
        if math.atan2(y, x) >= HALF or x <= 0.05:
            break
        path.append((x, y))
    lengths = np.concatenate(
        [[0.0], np.cumsum(np.hypot(np.diff([p[0] for p in path]), np.diff([p[1] for p in path])))]
    )
    targets = np.linspace(0.0, lengths[-1], n)
    xs = np.interp(targets, lengths, [p[0] for p in path])
    ys = np.interp(targets, lengths, [p[1] for p in path])
    return [
        source_node(math.hypot(px, py), math.atan2(py, px)) for px, py in zip(xs, ys)
    ]


def marched(start, x_end=2.2):
    return march(
        start,
        prescribed_wall(ConicalWall(y0=0.0, half_angle=HALF)),
        stop=lambda line: line[-1].x >= x_end,
        max_lines=6000,
    )


def plot_mesh_convergence():
    ns = [20, 40, 80, 160]
    results = {"C- characteristic start line": [], "constant-radius start line": []}
    mass = {k: [] for k in results}
    for n in ns:
        for label, start in (
            ("C- characteristic start line", cminus_start_line(1.60, n)),
            ("constant-radius start line", spherical_cap(1.373, n)),
        ):
            mesh = marched(start)
            results[label].append(
                max(
                    abs(p.mach - mach_at(math.hypot(p.x, p.y)))
                    for line in mesh.lines
                    for p in line
                )
            )
            f0, f1 = mass_flux(mesh.lines[0]), mass_flux(mesh.exit_line)
            mass[label].append(abs(f1 - f0) / abs(f0))

    fig, (ax_err, ax_mesh) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for label, errs in results.items():
        ax_err.loglog(ns, errs, "o-", lw=1.3, label=label)
    ref = [results["C- characteristic start line"][0] * (ns[0] / n) ** 2 for n in ns]
    ax_err.loglog(ns, ref, "k:", lw=0.9, label="second order")
    ax_err.set_xlabel("nodes per characteristic line")
    ax_err.set_ylabel("max |M - M_exact| over the mesh")
    ax_err.set_title("Mesh convergence against exact source flow")
    ax_err.legend(fontsize=8)

    mesh = marched(cminus_start_line(1.60, 22))
    for line in mesh.lines[::2]:
        ax_mesh.plot([p.x for p in line], [p.y for p in line], "-", lw=0.4, color="0.35")
    ax_mesh.plot(
        [p.x for p in mesh.wall_nodes], [p.y for p in mesh.wall_nodes], "-", lw=1.6,
        color="crimson", label="wall",
    )
    ax_mesh.plot(
        [p.x for p in mesh.lines[0]], [p.y for p in mesh.lines[0]], "-", lw=1.6,
        color="steelblue", label="start line (C-)",
    )
    ax_mesh.set_xlabel("x [m]")
    ax_mesh.set_ylabel("y [m]")
    ax_mesh.set_title("Characteristic mesh, every 2nd C- line (n = 22)")
    ax_mesh.legend(fontsize=8)
    ax_mesh.set_aspect("equal")

    fig.tight_layout()
    fig.savefig(HERE / "moc_mesh_convergence.png", dpi=140)
    plt.close(fig)

    print("MESH CONVERGENCE  (conical source flow, exact solution known)")
    print()
    print(f"  {'n':>5}  {'C- start: max|dM|':>18}  {'rate':>6}  "
          f"{'const-x start':>15}  {'rate':>6}")
    for i, n in enumerate(ns):
        a = results["C- characteristic start line"][i]
        b = results["constant-radius start line"][i]
        ra = (
            f"{results['C- characteristic start line'][i - 1] / a:>6.2f}"
            if i else f"{'-':>6}"
        )
        rb = (
            f"{results['constant-radius start line'][i - 1] / b:>6.2f}"
            if i else f"{'-':>6}"
        )
        print(f"  {n:>5}  {a:>18.3e}  {ra}  {b:>15.3e}  {rb}")
    print()
    print("  mass-flux error, start line to exit:")
    for label in results:
        vals = "  ".join(f"{v:.2e}" for v in mass[label])
        print(f"    {label:<30} {vals}")
    print()


if __name__ == "__main__":
    ys, planar, axi = planar_limit_table()
    plot_planar_limit(ys, planar, axi)
    plot_unit_process_order()
    plot_mesh_convergence()
    print("wrote:", ", ".join(sorted(p.name for p in HERE.glob("moc_*.png"))))
