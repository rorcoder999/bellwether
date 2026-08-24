"""Eyeball checks for core.gasdynamics.  Not tests -- tests assert, these look.

Run: ``python dev_plots/plot_gasdynamics.py`` (or ``make plots``).  Output PNGs
land next to this file and are gitignored; the point is to catch the class of
error a numeric assertion misses -- a branch that quietly crosses over, a curve
with a kink where it should be smooth, a solver that works but grinds.

The panels are deliberately plain.  Publication styling arrives in phase 7.
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from core import gasdynamics as gd  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
GAMMAS = (1.15, 1.2, 1.3, 1.4)


def plot_area_mach() -> None:
    """A/A* over both branches, with the inverse's answers overplotted.

    If the branch selection were broken, the markers would jump across the
    sonic point instead of tracking their own side of the curve.
    """
    fig, (ax_curve, ax_iter) = plt.subplots(1, 2, figsize=(11, 4.2))

    for gamma in GAMMAS:
        M_sub = np.linspace(0.05, 1.0, 400)
        M_sup = np.linspace(1.0, 6.0, 400)
        line, = ax_curve.plot(M_sub, gd.area_ratio(M_sub, gamma), lw=1.0)
        ax_curve.plot(
            M_sup,
            gd.area_ratio(M_sup, gamma),
            lw=1.0,
            color=line.get_color(),
            label=f"gamma = {gamma}",
        )

    targets = np.geomspace(1.001, 100.0, 40)
    for branch, marker in (("subsonic", "v"), ("supersonic", "^")):
        machs = [gd.mach_from_area_ratio(a, 1.2, branch).value for a in targets]
        ax_curve.plot(
            machs, targets, marker, ms=3.5, mfc="none", label=f"inverse, {branch}"
        )
        iters = [gd.mach_from_area_ratio(a, 1.2, branch).iterations for a in targets]
        ax_iter.semilogx(targets, iters, marker + "-", ms=3.5, label=branch)

    ax_curve.axvline(1.0, color="0.7", lw=0.8, ls="--")
    ax_curve.set_yscale("log")
    ax_curve.set_xlabel("Mach number")
    ax_curve.set_ylabel("A / A*")
    ax_curve.set_title("Area-Mach relation and its inverse (markers: gamma = 1.2)")
    ax_curve.legend(fontsize=7)

    ax_iter.set_xlabel("A / A*")
    ax_iter.set_ylabel("solver iterations")
    ax_iter.set_title("Cost of the inverse (gamma = 1.2)")
    ax_iter.set_ylim(bottom=0)
    ax_iter.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(HERE / "area_mach.png", dpi=140)
    plt.close(fig)


def plot_prandtl_meyer() -> None:
    """nu(M) against its asymptote, and the round-trip error of the inverse."""
    fig, (ax_nu, ax_err) = plt.subplots(1, 2, figsize=(11, 4.2))

    M = np.linspace(1.0, 12.0, 600)
    for gamma in GAMMAS:
        line, = ax_nu.plot(M, np.degrees(gd.prandtl_meyer(M, gamma)), lw=1.2,
                           label=f"gamma = {gamma}")
        ax_nu.axhline(
            np.degrees(gd.prandtl_meyer_max(gamma)),
            color=line.get_color(),
            lw=0.7,
            ls=":",
        )

    ax_nu.set_xlabel("Mach number")
    ax_nu.set_ylabel("nu [deg]")
    ax_nu.set_title("Prandtl-Meyer function (dotted: limiting turn angle)")
    ax_nu.legend(fontsize=7)

    for gamma in GAMMAS:
        M_probe = np.geomspace(1.000_01, 20.0, 120)
        err = [
            abs(gd.mach_from_prandtl_meyer(float(gd.prandtl_meyer(m, gamma)), gamma).value - m)
            / m
            for m in M_probe
        ]
        ax_err.loglog(M_probe, np.maximum(err, 1e-17), lw=1.0, label=f"gamma = {gamma}")

    ax_err.set_xlabel("Mach number")
    ax_err.set_ylabel("relative round-trip error")
    ax_err.set_title("M -> nu -> M")
    ax_err.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(HERE / "prandtl_meyer.png", dpi=140)
    plt.close(fig)


def plot_normal_shock() -> None:
    """Normal-shock jumps, including the density ratio's finite strong limit."""
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    M1 = np.linspace(1.0, 5.0, 400)
    for gamma in (1.2, 1.4):
        ax.plot(M1, gd.normal_shock_pressure_ratio(M1, gamma), lw=1.2,
                label=f"p2/p1, gamma = {gamma}")
        ax.plot(M1, gd.normal_shock_density_ratio(M1, gamma), lw=1.2, ls="--",
                label=f"rho2/rho1, gamma = {gamma}")
        ax.axhline((gamma + 1.0) / (gamma - 1.0), color="0.8", lw=0.7, ls=":")
        ax.plot(M1, gd.normal_shock_stagnation_pressure_ratio(M1, gamma), lw=1.2,
                ls="-.", label=f"p02/p01, gamma = {gamma}")

    ax.set_yscale("log")
    ax.set_xlabel("upstream Mach number")
    ax.set_ylabel("ratio")
    ax.set_title("Normal shock (dotted: strong-shock density limit)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE / "normal_shock.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    plot_area_mach()
    plot_prandtl_meyer()
    plot_normal_shock()
    print("wrote:", ", ".join(sorted(p.name for p in HERE.glob("*.png"))))
