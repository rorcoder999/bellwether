"""The BELLWETHER viewer: a local window, built to the ui/VIEWER.md direction.

    bellwether gui        (or: python ui/app.py)

Tkinter with matplotlib embedded, rather than a web page.  The reasoning is in
VIEWER.md's open questions and comes down to this: the workbench lives on the
same machine as SU2, and a local window can call ``core`` directly.  That keeps
the promise that matters -- there is exactly one implementation of the MOC and
it is the tested one -- where a browser build would have tempted a second one
in JavaScript.

Design language, from VIEWER.md
-------------------------------
Schlieren greys carry the data; one saturated accent, reserved for the
transition and spent on nothing else; every number in monospace; hairlines and
whitespace instead of cards and shadows.  It should read as an instrument, not
a dashboard.

Regeneration
------------
A dual-bell design takes a few hundred milliseconds, which is too slow to
recompute on every pixel of slider travel and fast enough to feel instant on
release.  So sliders update their label live and schedule the solve for when
they settle, and the solve runs on a worker thread so the window never blocks.
The status line says which of the three states it is in, because a viewer that
silently shows stale geometry is worse than one that says it is thinking.
"""

from __future__ import annotations

import math
import pathlib
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
import numpy as np

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from ui.model import FAMILIES, DesignInputs, compute  # noqa: E402
from ui.plots import ACCENT, BAND, SCHLIEREN  # noqa: E402

PAPER = "#fbfbf9"
INK = "#1a1a1a"
RULE = "#c4c4c4"
WARN = "#8a6d2b"
MUTED = "#6b6b6b"

MONO = ("Consolas", 9)
MONO_SMALL = ("Consolas", 8)
SANS = ("Segoe UI", 9)
SANS_BOLD = ("Segoe UI", 9, "bold")
TITLE = ("Segoe UI", 11)

#: How long after the last slider movement before recomputing [ms].
SETTLE_MS = 260


class Viewer(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("BELLWETHER — nozzle design workbench")
        self.configure(bg=PAPER)
        self.geometry("1280x860")
        self.minsize(1060, 720)

        self.inputs = DesignInputs()
        self.result = None
        self._pending: str | None = None
        self._queue: queue.Queue = queue.Queue()
        self._job = 0

        self._build_style()
        self._build_header()
        self._build_body()
        self._build_status()

        self.after(50, self._drain_queue)
        self.request_solve()

    # -- chrome -------------------------------------------------------------

    def _build_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:  # pragma: no cover - platform dependent
            pass
        style.configure(".", background=PAPER, foreground=INK, font=SANS)
        style.configure("TFrame", background=PAPER)
        style.configure("TLabel", background=PAPER, foreground=INK)
        style.configure("Title.TLabel", font=TITLE)
        style.configure("Panel.TLabel", font=SANS_BOLD, foreground=MUTED)
        style.configure("Mono.TLabel", font=MONO)
        style.configure("Warn.TLabel", font=SANS, foreground=WARN, wraplength=330)
        style.configure("Err.TLabel", font=SANS, foreground=ACCENT, wraplength=330)
        style.configure("TButton", font=SANS, padding=4)
        style.configure(
            "Horizontal.TScale", background=PAPER, troughcolor="#e8e8e4",
        )
        style.configure("TCombobox", fieldbackground="white", font=MONO_SMALL)

    def _rule(self, parent) -> tk.Frame:
        line = tk.Frame(parent, height=1, bg=RULE)
        line.pack(fill="x", pady=(6, 8))
        return line

    def _build_header(self) -> None:
        head = ttk.Frame(self, padding=(14, 10, 14, 0))
        head.pack(fill="x")
        ttk.Label(head, text="BELLWETHER", style="Title.TLabel").pack(side="left")
        self.header_state = ttk.Label(head, text="", style="Mono.TLabel")
        self.header_state.pack(side="right")
        tk.Frame(self, height=1, bg=RULE).pack(fill="x", padx=14, pady=(8, 0))

    def _build_body(self) -> None:
        body = ttk.Frame(self, padding=(14, 10, 14, 6))
        body.pack(fill="both", expand=True)

        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(body, width=360)
        right.pack(side="right", fill="y", padx=(14, 0))
        right.pack_propagate(False)

        self.figure = Figure(figsize=(7.6, 7.4), dpi=100, facecolor=PAPER)
        self.ax_contour = self.figure.add_subplot(2, 1, 1)
        self.ax_sweep = self.figure.add_subplot(2, 1, 2)
        self.figure.subplots_adjust(
            left=0.10, right=0.98, top=0.95, bottom=0.08, hspace=0.32
        )
        self.canvas = FigureCanvasTkAgg(self.figure, master=left)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        self._build_parameters(right)
        self._build_readout(right)

    def _build_parameters(self, parent) -> None:
        ttk.Label(parent, text="PARAMETERS", style="Panel.TLabel").pack(anchor="w")
        self._rule(parent)

        self.sliders: dict[str, tk.DoubleVar] = {}
        specs = [
            ("eps_1", "inflection area ratio", 5.0, 60.0, "%.1f"),
            ("eps_2", "exit area ratio", 10.0, 120.0, "%.1f"),
            ("angle_jump_deg", "inflection corner [deg]", 1.0, 14.0, "%.1f"),
            ("theta_n_deg", "base theta_n [deg]", 20.0, 42.0, "%.1f"),
            ("theta_e_deg", "base theta_e [deg]", 2.0, 18.0, "%.1f"),
            ("gamma", "gamma", 1.10, 1.45, "%.3f"),
            ("chamber_pressure", "chamber pressure [bar]", 5.0, 200.0, "%.0f"),
        ]
        for key, label, low, high, fmt in specs:
            self._add_slider(parent, key, label, low, high, fmt)

        family_row = ttk.Frame(parent)
        family_row.pack(fill="x", pady=(8, 2))
        ttk.Label(family_row, text="extension family").pack(side="left")
        self.family_var = tk.StringVar(value=self.inputs.family)
        box = ttk.Combobox(
            family_row, textvariable=self.family_var, values=list(FAMILIES),
            state="readonly", width=6,
        )
        box.pack(side="right")
        box.bind("<<ComboboxSelected>>", lambda _e: self.request_solve())

        self._add_slider(
            parent, "pressure_ratio_end", "p_end / p_1  (PPG/NPG)", 0.70, 1.35, "%.2f"
        )
        self._add_slider(parent, "n_points", "mesh nodes", 20.0, 90.0, "%.0f")

        buttons = ttk.Frame(parent)
        buttons.pack(fill="x", pady=(10, 4))
        ttk.Button(buttons, text="Export SU2 case", command=self.export).pack(
            side="left"
        )
        ttk.Button(buttons, text="Reset", command=self.reset).pack(side="right")

    def _add_slider(self, parent, key, label, low, high, fmt) -> None:
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=1)
        ttk.Label(row, text=label).pack(side="left")
        value_label = ttk.Label(row, text="", style="Mono.TLabel")
        value_label.pack(side="right")

        initial = getattr(self.inputs, key)
        if key == "chamber_pressure":
            initial = initial / 1e5
        var = tk.DoubleVar(value=float(initial))
        self.sliders[key] = var

        def on_move(_value, key=key, fmt=fmt, value_label=value_label, var=var):
            value_label.configure(text=fmt % var.get())
            self.schedule_solve()

        scale = ttk.Scale(
            parent, from_=low, to=high, variable=var, orient="horizontal",
            command=on_move,
        )
        scale.pack(fill="x", pady=(0, 4))
        value_label.configure(text=fmt % var.get())

    def _build_readout(self, parent) -> None:
        ttk.Label(parent, text="READOUT", style="Panel.TLabel").pack(
            anchor="w", pady=(14, 0)
        )
        self._rule(parent)
        self.readout_frame = ttk.Frame(parent)
        self.readout_frame.pack(fill="x")

        self.error_label = ttk.Label(parent, text="", style="Err.TLabel")
        self.error_label.pack(anchor="w", pady=(10, 0))
        self.warning_label = ttk.Label(parent, text="", style="Warn.TLabel")
        self.warning_label.pack(anchor="w", pady=(8, 0))

    def _build_status(self) -> None:
        tk.Frame(self, height=1, bg=RULE).pack(fill="x", padx=14)
        bar = ttk.Frame(self, padding=(14, 4, 14, 8))
        bar.pack(fill="x")
        self.status = ttk.Label(bar, text="starting", style="Mono.TLabel")
        self.status.pack(side="left")
        ttk.Label(
            bar,
            text="inviscid, constant gamma - see validation/README.md",
            style="Mono.TLabel",
            foreground=MUTED,
        ).pack(side="right")

    # -- solving ------------------------------------------------------------

    def current_inputs(self) -> DesignInputs:
        values = {key: var.get() for key, var in self.sliders.items()}
        values["chamber_pressure"] = values["chamber_pressure"] * 1e5
        values["n_points"] = int(round(values["n_points"]))
        values["family"] = self.family_var.get()
        return self.inputs.replace(**values)

    def schedule_solve(self) -> None:
        """Coalesce slider movement into one solve once it settles."""
        if self._pending is not None:
            self.after_cancel(self._pending)
        self._pending = self.after(SETTLE_MS, self.request_solve)

    def request_solve(self) -> None:
        self._pending = None
        self.inputs = self.current_inputs()
        self._job += 1
        job = self._job
        self.status.configure(text="solving...")
        threading.Thread(
            target=self._solve_worker, args=(self.inputs, job), daemon=True
        ).start()

    def _solve_worker(self, inputs: DesignInputs, job: int) -> None:
        try:
            result = compute(inputs)
        except Exception as exc:  # noqa: BLE001 - never kill the window
            from ui.model import DesignResult

            result = DesignResult(
                inputs=inputs, ok=False, error="unexpected: %s" % exc
            )
        self._queue.put((job, result))

    def _drain_queue(self) -> None:
        latest = None
        while True:
            try:
                job, result = self._queue.get_nowait()
            except queue.Empty:
                break
            if job == self._job:  # discard superseded solves
                latest = result
        if latest is not None:
            self.result = latest
            self.render(latest)
        self.after(60, self._drain_queue)

    # -- rendering ----------------------------------------------------------

    def render(self, result) -> None:
        for child in self.readout_frame.winfo_children():
            child.destroy()

        if not result.ok:
            self.error_label.configure(
                text="Cannot build this design.\n\n%s" % result.error
            )
            self.warning_label.configure(text="")
            self.status.configure(text="refused — geometry is unchanged above")
            self.header_state.configure(text="")
            return

        self.error_label.configure(text="")
        for name, value in result.readout:
            row = ttk.Frame(self.readout_frame)
            row.pack(fill="x")
            ttk.Label(row, text=name, font=MONO_SMALL, foreground=MUTED).pack(
                side="left"
            )
            ttk.Label(row, text=value, style="Mono.TLabel").pack(side="right")

        self.warning_label.configure(text="\n\n".join(result.warnings))
        self.header_state.configure(
            text="gamma %.3f   R_t %.0f mm   p_c %.0f bar"
            % (
                result.inputs.gamma,
                result.inputs.throat_radius * 1000.0,
                result.inputs.chamber_pressure / 1e5,
            )
        )
        self.status.configure(
            text="solved in %.0f ms  |  %d mesh nodes"
            % (result.elapsed * 1000.0, result.inputs.n_points)
        )
        self._draw(result)

    def _draw(self, result) -> None:
        r_t = result.inputs.throat_radius

        self.ax_contour.clear()
        for index, contour in enumerate(result.contours):
            accent = index == len(result.contours) - 1
            self.ax_contour.plot(
                contour.x / r_t,
                contour.y / r_t,
                color=ACCENT if accent else SCHLIEREN[index % len(SCHLIEREN)],
                lw=1.6 if accent else 1.1,
                label=contour.name,
            )
        design = result.design
        self.ax_contour.plot(
            [design.inflection_x / r_t], [design.inflection_radius / r_t],
            "o", ms=5, mfc="none", mec=ACCENT, mew=1.4,
        )
        self.ax_contour.set_ylabel("y / R_t")
        self.ax_contour.set_xlabel("x / R_t")
        self.ax_contour.set_aspect("equal")
        self.ax_contour.legend(fontsize=7, frameon=False, loc="lower right")
        _clean(self.ax_contour)

        self.ax_sweep.clear()
        for index, sweep in enumerate(result.sweeps):
            accent = index == len(result.sweeps) - 1
            self.ax_sweep.plot(
                sweep.altitudes / 1000.0,
                sweep.isp,
                color=ACCENT if accent else SCHLIEREN[index % len(SCHLIEREN)],
                lw=1.6 if accent else 1.1,
                label=sweep.name,
            )
        altitudes = [p.transition_altitude for p in result.predictions]
        if altitudes:
            lo, hi = min(altitudes), max(altitudes)
            if hi > lo:
                self.ax_sweep.axvspan(
                    lo / 1000.0, hi / 1000.0, color=BAND, alpha=0.14, lw=0
                )
            for altitude in altitudes:
                self.ax_sweep.axvline(
                    altitude / 1000.0, color=ACCENT, lw=0.9, ls="--"
                )
        self.ax_sweep.set_xlabel("altitude [km]")
        self.ax_sweep.set_ylabel("Isp [s]")
        self.ax_sweep.legend(fontsize=7, frameon=False, loc="lower right")
        _clean(self.ax_sweep)

        self.canvas.draw_idle()

    # -- actions ------------------------------------------------------------

    def export(self) -> None:
        if self.result is None or not self.result.ok:
            messagebox.showinfo(
                "Nothing to export", "Fix the design first — see the message above."
            )
            return
        directory = filedialog.askdirectory(title="Write the SU2 case into...")
        if not directory:
            return
        from core.export import write_csv, write_spline, write_su2_case

        contour = self.result.design.contour
        stem = "".join(
            c if (c.isalnum() or c in "-_") else "_" for c in contour.name
        )
        write_csv(contour, pathlib.Path(directory) / (stem + ".csv"))
        write_spline(contour, pathlib.Path(directory) / (stem + ".json"))
        case = write_su2_case(contour, directory, name=stem)
        messagebox.showinfo(
            "Written",
            "%s.csv, .json, .geo and .cfg written.\n\nMesh it with:\n  %s\n\n"
            "The .cfg has TODO fields for chamber and ambient conditions — it "
            "will not run until you set them, which is deliberate."
            % (stem, case.mesh_command),
        )

    def reset(self) -> None:
        defaults = DesignInputs()
        for key, var in self.sliders.items():
            value = getattr(defaults, key)
            if key == "chamber_pressure":
                value = value / 1e5
            var.set(float(value))
        self.family_var.set(defaults.family)
        self.request_solve()


def _clean(ax) -> None:
    """The no-chart-junk treatment from ui/plots.py, applied to a live axis."""
    ax.set_facecolor(PAPER)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#333333")
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(labelsize=7, colors="#333333", width=0.6)
    for label in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        label.set_fontfamily("monospace")
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)


def main() -> int:
    Viewer().mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
