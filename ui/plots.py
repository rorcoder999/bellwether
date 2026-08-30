"""Publication-ready figures.

Every figure here is built to go into a paper without being redrawn: vector
output (PDF and SVG), a font size you set once and everything obeys, and no
chart junk -- no gridlines competing with the data, no boxes around legends, no
3-D anything, no colour used decoratively.

The visual language is the test-stand one the brief asks for: schlieren greys
for the families being compared, monospace for every number, and exactly one
saturated accent reserved for the transition. Reserved literally -- the accent
is not in the ordinary colour cycle, so nothing else can accidentally take it.

The *interactive* viewer is not here.  The brief asks to see palette, type
pairing and a layout wireframe before any of it is written; ``ui/VIEWER.md``
is that proposal.
"""

from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import matplotlib
import numpy as np

__all__ = [
    "PlotStyle",
    "SCHLIEREN",
    "ACCENT",
    "plot_contours",
    "plot_altitude_sweep",
    "plot_design_space",
    "save",
]

#: Greys for the families being compared: dark to light, all readable in print
#: and distinguishable in greyscale, which is how half of any paper gets read.
SCHLIEREN = ("#1a1a1a", "#4d4d4d", "#7a7a7a", "#a3a3a3", "#c4c4c4")

#: The one saturated colour in the whole library, reserved for the transition
#: and for nothing else.  Kept out of the cycle so it cannot be spent by
#: accident on a fourth data series.
ACCENT = "#c8102e"

#: A cooler accent for the criteria band, so the band and the transition line
#: it brackets are distinguishable without adding a third saturated colour.
BAND = "#2b5c8a"


@dataclass
class PlotStyle:
    """Type and size, set once.

    Attributes
    ----------
    base_font : float
        Point size for tick labels; everything else is derived from it, so one
        number resizes a whole figure for a two-column paper.
    width, height : float
        Figure size [inches].  Defaults suit a single-column figure.
    mono : str
        Family for numeric readouts -- axis ticks, annotations, tables.  The
        instrument-panel convention: digits line up.
    sans : str
        Family for prose -- titles, axis names, legends.
    """

    base_font: float = 8.0
    width: float = 6.0
    height: float = 4.0
    mono: str = "DejaVu Sans Mono"
    sans: str = "DejaVu Sans"
    line_width: float = 1.3
    dpi: int = 200

    def apply(self) -> dict[str, Any]:
        """Return an rcParams dict; use with ``matplotlib.rc_context``."""
        f = self.base_font
        return {
            "figure.figsize": (self.width, self.height),
            "figure.dpi": self.dpi,
            "savefig.dpi": self.dpi,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "font.family": self.sans,
            "font.size": f,
            "axes.titlesize": f * 1.15,
            "axes.labelsize": f,
            "xtick.labelsize": f * 0.9,
            "ytick.labelsize": f * 0.9,
            "legend.fontsize": f * 0.9,
            "xtick.labelcolor": "#333333",
            "ytick.labelcolor": "#333333",
            # no chart junk
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.6,
            "legend.frameon": False,
            "lines.linewidth": self.line_width,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "axes.prop_cycle": matplotlib.cycler(color=list(SCHLIEREN)),
        }


def _mono(ax, style: PlotStyle) -> None:
    """Numbers in monospace; prose stays in the sans face."""
    for label in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        label.set_fontfamily(style.mono)


def save(fig, path: str | pathlib.Path, *, formats: Sequence[str] = ("pdf", "svg", "png")):
    """Write a figure in every format a paper and a slide deck between them need.

    Vector first.  A PNG is written too because reviewers paste figures into
    documents that cannot take vector, but the PDF is the one to submit.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        target = path.with_suffix("." + fmt)
        fig.savefig(target, format=fmt)
        written.append(target)
    return written


# ---------------------------------------------------------------------------


def plot_contours(
    contours: Iterable,
    *,
    style: PlotStyle | None = None,
    show_wall_angle: bool = True,
    highlight: str | None = None,
    title: str | None = None,
):
    """Contour comparison overlay, optionally with the wall-angle panel.

    ``highlight`` names one contour to draw in the accent colour -- the one
    case where the accent is spent on something other than a transition, and
    only on request.
    """
    import matplotlib.pyplot as plt

    style = style or PlotStyle()
    contours = list(contours)
    with matplotlib.rc_context(style.apply()):
        if show_wall_angle:
            fig, (ax, ax_angle) = plt.subplots(
                2, 1, sharex=True, height_ratios=[2.4, 1],
                figsize=(style.width, style.height * 1.5),
            )
        else:
            fig, ax = plt.subplots()
            ax_angle = None

        for contour in contours:
            r_t = contour.throat_radius
            colour = ACCENT if contour.name == highlight else None
            line, = ax.plot(
                contour.x / r_t, contour.y / r_t, label=contour.name, color=colour
            )
            if ax_angle is not None:
                ax_angle.plot(
                    contour.x / r_t,
                    np.degrees(contour.wall_angle),
                    color=line.get_color(),
                )

        ax.set_ylabel(r"$y / R_t$")
        ax.set_aspect("equal")
        ax.legend(loc="lower right")
        if title:
            ax.set_title(title, loc="left")
        _mono(ax, style)

        target = ax_angle if ax_angle is not None else ax
        if ax_angle is not None:
            ax_angle.set_ylabel("wall angle [deg]")
            ax_angle.axhline(0.0, color="#c4c4c4", lw=0.5)
            _mono(ax_angle, style)
        target.set_xlabel(r"$x / R_t$")

        fig.tight_layout()
    return fig


def plot_altitude_sweep(
    sweeps: Iterable,
    *,
    transition_predictions: Sequence | None = None,
    style: PlotStyle | None = None,
    quantity: str = "isp",
    title: str | None = None,
):
    """Isp or thrust against altitude, with the transition drawn as a band.

    ``transition_predictions`` is the tuple from
    :meth:`core.separation.TransitionPredictor.predict` -- *all* of it.  The
    band spans the criteria and each criterion's own altitude is marked, so the
    figure shows the disagreement rather than hiding it behind a single line.
    A single-criterion band is drawn as a line and labelled as one criterion,
    because a band of width zero would imply a confidence nobody has.
    """
    import matplotlib.pyplot as plt

    style = style or PlotStyle()
    sweeps = list(sweeps)
    if quantity not in ("isp", "thrust"):
        raise ValueError("quantity must be 'isp' or 'thrust'")

    with matplotlib.rc_context(style.apply()):
        fig, ax = plt.subplots()

        if transition_predictions:
            altitudes = [p.transition_altitude for p in transition_predictions]
            lo, hi = min(altitudes), max(altitudes)
            if hi > lo:
                ax.axvspan(
                    lo / 1000.0, hi / 1000.0, color=BAND, alpha=0.14, lw=0,
                    label="transition, criteria spread",
                )
            for prediction in transition_predictions:
                ax.axvline(
                    prediction.transition_altitude / 1000.0,
                    color=ACCENT,
                    lw=0.9,
                    ls="--",
                )
            label = (
                "transition (%s)" % transition_predictions[0].criterion
                if len(transition_predictions) == 1
                else "transition, per criterion"
            )
            ax.plot([], [], color=ACCENT, lw=0.9, ls="--", label=label)

        for sweep in sweeps:
            values = sweep.isp if quantity == "isp" else sweep.thrust
            ax.plot(sweep.altitudes / 1000.0, values, label=sweep.name)

        ax.set_xlabel("altitude [km]")
        ax.set_ylabel(
            r"$I_{sp}$ [s]" if quantity == "isp" else "thrust [N]"
        )
        ax.legend(loc="lower right")
        if title:
            ax.set_title(title, loc="left")
        _mono(ax, style)
        fig.tight_layout()
    return fig


def plot_design_space(
    rows: Sequence[dict],
    *,
    x: str = "eps_1",
    y: str = "eps_2",
    colour: str = "transition_altitude_km",
    style: PlotStyle | None = None,
    title: str | None = None,
):
    """The sweep as a scatter, coloured by whatever the decision turns on.

    Defaults to transition altitude on colour, which is the axis the dual-bell
    design decision is actually made on.  A sequential map is used rather than a
    rainbow: rainbow maps invent structure that is not in the data and are
    unreadable in greyscale.
    """
    import matplotlib.pyplot as plt

    style = style or PlotStyle()
    if not rows:
        raise ValueError("nothing to plot")
    for key in (x, y, colour):
        if key not in rows[0]:
            raise KeyError(
                "rows have no %r; available: %s" % (key, ", ".join(sorted(rows[0])))
            )

    with matplotlib.rc_context(style.apply()):
        fig, ax = plt.subplots()
        xs = [r[x] for r in rows]
        ys = [r[y] for r in rows]
        cs = [r[colour] for r in rows]
        points = ax.scatter(
            xs, ys, c=cs, cmap="cividis", s=28, edgecolor="#1a1a1a", linewidth=0.3
        )
        bar = fig.colorbar(points, ax=ax, pad=0.02)
        bar.set_label(colour.replace("_", " "))
        bar.outline.set_visible(False)
        for label in bar.ax.get_yticklabels():
            label.set_fontfamily(style.mono)

        ax.set_xlabel(x.replace("_", " "))
        ax.set_ylabel(y.replace("_", " "))
        if title:
            ax.set_title(title, loc="left")
        _mono(ax, style)
        fig.tight_layout()
    return fig
