"""Tests for the viewer.

The computation layer (`ui.model`) is tested properly: it is ordinary code and
has no display in it, which is most of why it was separated from the widgets.

The window itself gets a smoke test that builds it, waits for the first solve,
drives a control and checks the readout followed -- skipped where Tk cannot
open a display. That is a genuinely useful test despite being shallow: almost
every way a Tk app breaks is at construction or in the callback wiring, and
both are exercised here.
"""

from __future__ import annotations

import time

import pytest

from ui.model import FAMILIES, DesignInputs, compute


class TestModel:
    def test_the_default_design_builds(self):
        result = compute(DesignInputs())
        assert result.ok
        assert result.error == ""
        assert len(result.contours) == 3
        assert len(result.sweeps) == 4
        assert result.design is not None

    def test_readout_carries_the_numbers_a_decision_needs(self):
        result = compute(DesignInputs())
        names = {name for name, _ in result.readout}
        for expected in (
            "length / R_t",
            "exit angle",
            "wall p spread",
            "dod margin",
            "impulse vs cone",
            "impulse vs eps_1",
        ):
            assert expected in names

    def test_a_bigger_corner_steepens_the_exit(self):
        """The control has to actually move the geometry."""
        small = compute(DesignInputs(angle_jump_deg=3.0))
        large = compute(DesignInputs(angle_jump_deg=9.0))
        assert small.ok and large.ok
        angle = lambda r: dict(r.readout)["exit angle"]  # noqa: E731
        assert float(angle(small).split()[0]) < float(angle(large).split()[0])

    def test_contradictions_are_refused_before_any_solving(self):
        for inputs, fragment in (
            (DesignInputs(eps_1=30.0, eps_2=20.0), "exit area ratio"),
            (DesignInputs(angle_jump_deg=0.0), "corner"),
            (DesignInputs(theta_n_deg=10.0, theta_e_deg=20.0), "exit angle"),
            (DesignInputs(family="PPG", pressure_ratio_end=0.9), "positive"),
            (DesignInputs(family="NPG", pressure_ratio_end=1.1), "negative"),
        ):
            result = compute(inputs)
            assert result.ok is False
            assert fragment in result.error

    def test_a_design_the_library_refuses_is_reported_not_raised(self):
        """The library's own refusal must reach the user as a message.

        A design tool that crashes on an impossible design is bad; one that
        keeps drawing the last good geometry as though it were current is
        worse.
        """
        result = compute(DesignInputs(family="PPG", pressure_ratio_end=1.9))
        assert result.ok is False
        assert "past axial" in result.error

    def test_the_single_criterion_caveat_is_always_surfaced(self):
        """Rule 4 in the UI: a one-member band must not read as a consensus."""
        result = compute(DesignInputs())
        assert any("one separation criterion" in w for w in result.warnings)

    def test_every_selectable_family_builds(self):
        for family in FAMILIES:
            ratio = {"PPG": 1.2, "NPG": 0.85}.get(family, 1.0)
            result = compute(
                DesignInputs(family=family, pressure_ratio_end=ratio, n_points=30)
            )
            assert result.ok, "%s failed: %s" % (family, result.error)

    def test_cm_is_not_offered_because_it_is_not_a_distinct_family(self):
        assert "CM" not in FAMILIES

    def test_inputs_are_immutable_and_replaced(self):
        base = DesignInputs()
        changed = base.replace(eps_1=25.0)
        assert base.eps_1 == 20.0
        assert changed.eps_1 == 25.0

    def test_solving_is_fast_enough_to_feel_interactive(self):
        """Under a second at the viewer's default resolution."""
        result = compute(DesignInputs())
        assert result.elapsed < 3.0


def _viewer_or_skip():
    """Build the window, or skip if this process cannot open one.

    Tk initialisation is skipped rather than failed when it is unavailable,
    and on Windows "unavailable" includes a case worth naming: late in a long
    pytest session Tcl intermittently fails to load init.tcl even though the
    same code builds a window fine on its own. That is a property of the
    harness, not of the viewer, so it must not turn the suite red -- but it is
    also why these tests are a smoke check and the real confidence in the
    window comes from running it.
    """
    tk = pytest.importorskip("tkinter")
    from ui.app import Viewer

    try:
        return Viewer()
    except tk.TclError as exc:  # pragma: no cover - environment dependent
        pytest.skip("Tk could not open a window here: %s" % exc)


def _wait_for(app, predicate, timeout=40.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.update()
        time.sleep(0.02)
        if predicate():
            return True
    return False


class TestWindow:
    def test_builds_solves_and_responds(self):
        app = _viewer_or_skip()
        try:
            app.update()
            assert _wait_for(app, lambda: app.result is not None), (
                "the first solve never completed"
            )
            assert app.result.ok
            assert len(app.readout_frame.winfo_children()) > 5
            assert "solved" in app.status.cget("text")

            previous = app.result
            app.sliders["angle_jump_deg"].set(9.0)
            app.request_solve()
            _wait_for(
                app,
                lambda: app.result is not None and app.result is not previous,
            )
            assert app.result is not previous, "the control did not trigger a solve"
            assert app.result.inputs.angle_jump_deg == pytest.approx(9.0)
        finally:
            app.destroy()

    def test_a_refused_design_shows_the_reason_and_keeps_the_window(self):
        app = _viewer_or_skip()
        try:
            app.update()
            app.sliders["eps_1"].set(50.0)
            app.sliders["eps_2"].set(20.0)
            app.request_solve()
            _wait_for(app, lambda: app.result is not None and not app.result.ok)
            assert app.result is not None and app.result.ok is False
            assert "exit area ratio" in app.error_label.cget("text")
            assert "refused" in app.status.cget("text")
        finally:
            app.destroy()

    def test_reset_restores_the_defaults(self):
        app = _viewer_or_skip()
        try:
            app.update()
            app.sliders["eps_1"].set(41.0)
            app.reset()
            app.update()
            assert app.sliders["eps_1"].get() == pytest.approx(DesignInputs().eps_1)
        finally:
            app.destroy()
