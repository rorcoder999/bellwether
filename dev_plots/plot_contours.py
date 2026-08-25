"""Eyeball check for the closed-form contour families.

Run: ``python dev_plots/plot_contours.py``.

The comparison overlay this produces is a rough draft of the one the phase-7
viewer will own; here it exists so that a contour with a kink, a bell that
turns the wrong way, or an area ratio that silently misses its target is
visible at a glance rather than only through an assertion.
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

from core.contours.conical import conical_contour  # noqa: E402
from core.contours.rao import rao_contour  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
R_T = 0.05
GAMMA = 1.2
EPS = 25.0


def families():
    cone = conical_contour(
        throat_radius=R_T,
        area_ratio=EPS,
        half_angle=math.radians(15.0),
        gamma=GAMMA,
        n_points=400,
    )
    bells = [
        rao_contour(
            throat_radius=R_T,
            area_ratio=EPS,
            theta_n=math.radians(theta_n),
            theta_e=math.radians(theta_e),
            gamma=GAMMA,
            percent_length=pct,
            n_points=400,
            name=f"rao-{int(pct * 100)}pc",
        )
        for pct, theta_n, theta_e in (
            (0.6, 33.0, 14.0),
            (0.8, 30.0, 9.0),
            (1.0, 27.0, 6.0),
        )
    ]
    return cone, bells


def main() -> None:
    cone, bells = families()
    tic = cone.truncate(0.8)

    fig, (ax_geom, ax_angle) = plt.subplots(
        2, 1, figsize=(9.5, 7.0), height_ratios=[2, 1], sharex=True
    )

    for contour, style in [(cone, "-"), (tic, "--")] + [(b, "-") for b in bells]:
        ax_geom.plot(
            contour.x / R_T, contour.y / R_T, style, lw=1.4, label=contour.name
        )
        ax_angle.plot(
            contour.x / R_T, np.degrees(contour.wall_angle), style, lw=1.2
        )

    ax_geom.axhline(math.sqrt(EPS), color="0.7", lw=0.8, ls=":")
    ax_geom.text(
        0.3, math.sqrt(EPS) + 0.12, f"exit radius for eps = {EPS:g}",
        fontsize=7, color="0.4",
    )
    ax_geom.set_ylabel("y / R_t")
    ax_geom.set_title(
        f"Contour families at eps = {EPS:g}, gamma = {GAMMA:g} "
        "(dashed: the cone truncated to 80%)"
    )
    ax_geom.legend(fontsize=8, loc="lower right")
    ax_geom.set_aspect("equal")

    ax_angle.axhline(0.0, color="0.7", lw=0.8)
    ax_angle.set_xlabel("x / R_t")
    ax_angle.set_ylabel("wall angle [deg]")
    ax_angle.set_title(
        "Wall angle, differentiated from the exported curve", fontsize=10
    )

    fig.tight_layout()
    fig.savefig(HERE / "contour_families.png", dpi=140)
    plt.close(fig)

    print(f"{'contour':<16} {'eps':>6} {'L/R_t':>8} {'theta_e':>9} {'lambda':>8}")
    for contour in [cone, tic, *bells]:
        s = contour.summary()
        print(
            f"{s['name']:<16} {s['area_ratio']:>6.2f} {s['length_over_rt']:>8.2f} "
            f"{s['exit_angle_deg']:>8.2f}d {s['divergence_loss']:>8.4f}"
        )
    print()
    print(
        "80%% bell vs 15 deg cone: %.1f%% shorter, %.2f%% less divergence loss"
        % (
            100.0 * (1.0 - bells[1].length / cone.length),
            100.0 * (bells[1].divergence_loss() / cone.divergence_loss() - 1.0),
        )
    )
    print("wrote:", (HERE / "contour_families.png").name)


if __name__ == "__main__":
    main()
