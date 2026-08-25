"""Eyeball check for dual-bell geometry and the extension families.

Run: ``python dev_plots/plot_dualbell.py``.

Three things this catches that an assertion does not: an inflection corner that
has gone the wrong way, an extension that crosses its own base, and a pressure
family whose wall pressure is visibly not doing what the family name says.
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

from core.contours.dualbell import dual_bell  # noqa: E402
from core.contours.rao import rao_contour  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
R_T = 0.05
GAMMA = 1.2
EPS_1 = 20.0
EPS_2 = 45.0


def main() -> None:
    base = rao_contour(
        throat_radius=R_T,
        area_ratio=80.0,
        theta_n=math.radians(33.0),
        theta_e=math.radians(7.0),
        gamma=GAMMA,
        percent_length=0.8,
        n_points=400,
    )

    designs = []
    for family, ratio, label in (
        ("CP", 1.0, "CP  (constant pressure)"),
        ("PPG", 1.2, "PPG (p_end/p_1 = 1.2)"),
        ("NPG", 0.85, "NPG (p_end/p_1 = 0.85)"),
    ):
        designs.append(
            (
                label,
                dual_bell(
                    base=base,
                    inflection_area_ratio=EPS_1,
                    exit_area_ratio=EPS_2,
                    inflection_angle_jump=math.radians(6.0),
                    family=family,
                    pressure_ratio_end=ratio,
                    n_points=80,
                ),
            )
        )

    fig, (ax_geom, ax_p) = plt.subplots(
        2, 1, figsize=(9.5, 7.4), height_ratios=[3, 2]
    )

    first = designs[0][1]
    ax_geom.plot(
        first.base.x / R_T, first.base.y / R_T, "k-", lw=2.0,
        label="base bell (to eps_1 = %g)" % EPS_1,
    )
    for label, db in designs:
        ax_geom.plot(
            db.extension.x / R_T, db.extension.y / R_T, "-", lw=1.5, label=label
        )
        p = db.wall_pressure_ratio()
        ax_p.plot(db.extension.x / R_T, p / p[0], "-", lw=1.5, label=label)

    ax_geom.plot(
        [first.inflection_x / R_T], [first.inflection_radius / R_T],
        "o", ms=6, mfc="none", mec="crimson", mew=1.6,
    )
    ax_geom.annotate(
        "inflection: 6 deg corner",
        xy=(first.inflection_x / R_T, first.inflection_radius / R_T),
        xytext=(first.inflection_x / R_T - 4.5, first.inflection_radius / R_T + 1.4),
        fontsize=8,
        color="crimson",
        arrowprops=dict(arrowstyle="->", color="crimson", lw=0.8),
    )
    ax_geom.axhline(math.sqrt(EPS_2), color="0.8", lw=0.8, ls=":")
    ax_geom.set_ylabel("y / R_t")
    ax_geom.set_xlabel("x / R_t")
    ax_geom.set_title(
        "Dual-bell extensions, eps_1 = %g -> eps_2 = %g, gamma = %g"
        % (EPS_1, EPS_2, GAMMA)
    )
    ax_geom.legend(fontsize=8, loc="lower right")
    ax_geom.set_aspect("equal")

    ax_p.axhline(1.0, color="0.8", lw=0.8)
    ax_p.set_xlabel("x / R_t")
    ax_p.set_ylabel("wall pressure / its value at the inflection")
    ax_p.set_title("The property each family is named for", fontsize=10)
    ax_p.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(HERE / "dualbell_families.png", dpi=140)
    plt.close(fig)

    header = (
        f"{'family':<6}{'L_ext/R_t':>11}{'exit ang':>10}"
        f"{'p spread':>12}{'dod margin':>12}"
    )
    print(header)
    for label, db in designs:
        s = db.summary()
        print(
            f"{s['family']:<6}{s['extension_length_over_rt']:>11.4f}"
            f"{s['exit_angle_deg']:>9.3f}d{s['extension_pressure_spread']:>12.6f}"
            f"{s['dod_margin']:>12.3f}"
        )
    print()
    print("wrote:", (HERE / "dualbell_families.png").name)


if __name__ == "__main__":
    main()
