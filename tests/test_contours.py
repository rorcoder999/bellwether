"""Tests for the closed-form contour families and the shared Contour type.

Conical and Rao are geometry, so nearly everything here is exact: the area
ratio a contour claims must be the area ratio its coordinates have, and the end
angles a Rao bell was asked for must be the end angles of the curve that comes
out.  Both are checked against the *differentiated exported curve* rather than
against the construction's own algebra, because the exported curve is what a
mesher and the CFD will see.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from core.contours.base import Contour
from core.contours.conical import (
    MAX_ARC_ANGLE_STEP,
    conical_contour,
    conical_length,
    divergence_loss,
)
from core.contours.ideal import ideal_contour, truncated_ideal_contour
from core.contours.rao import (
    RAO_THROAT_ARC_RATIO,
    percent_length_of,
    rao_angles,
    rao_contour,
)

GAMMA = 1.2
R_T = 0.05


class TestConical:
    @pytest.mark.parametrize("area_ratio", [4.0, 10.0, 25.0, 77.5])
    @pytest.mark.parametrize("half_angle_deg", [10.0, 15.0, 20.0])
    def test_area_ratio_is_exact(self, area_ratio, half_angle_deg):
        """ANALYTIC: the contour's own coordinates must give epsilon back."""
        c = conical_contour(
            throat_radius=R_T,
            area_ratio=area_ratio,
            half_angle=math.radians(half_angle_deg),
            gamma=GAMMA,
        )
        assert c.area_ratio == pytest.approx(area_ratio, rel=1e-12)
        assert c.y[0] == pytest.approx(R_T, rel=1e-12)
        assert c.x[0] == pytest.approx(0.0, abs=1e-15)

    @pytest.mark.parametrize("half_angle_deg", [10.0, 15.0, 20.0])
    def test_length_matches_the_closed_form(self, half_angle_deg):
        alpha = math.radians(half_angle_deg)
        c = conical_contour(
            throat_radius=R_T, area_ratio=25.0, half_angle=alpha, gamma=GAMMA
        )
        assert c.length == pytest.approx(
            conical_length(R_T, 25.0, alpha), rel=1e-12
        )

    def test_length_is_derivable_by_hand(self):
        """Hand check: 15 deg cone, eps = 25, R_t = 0.05 m, 1.5 R_t arc.

        arc:   x_arc = 1.5(0.05) sin15 = 0.075(0.258819) = 0.01941 m
               y_arc = 0.05 + 0.075(1 - cos15) = 0.05 + 0.075(0.034074)
                     = 0.052556 m
        exit:  y_e = 0.05 sqrt(25) = 0.25 m
        cone:  (0.25 - 0.052556)/tan15 = 0.197444/0.267949 = 0.736875 m
        total: 0.756285 m
        """
        assert conical_length(0.05, 25.0, math.radians(15.0)) == pytest.approx(
            0.756285, rel=1e-5
        )

    @pytest.mark.parametrize("half_angle_deg", [10.0, 15.0, 20.0])
    def test_wall_angle_matches_the_cone(self, half_angle_deg):
        """The differentiated curve must have the half-angle it was given."""
        alpha = math.radians(half_angle_deg)
        c = conical_contour(
            throat_radius=R_T,
            area_ratio=25.0,
            half_angle=alpha,
            gamma=GAMMA,
            n_points=400,
        )
        assert c.exit_angle == pytest.approx(alpha, rel=1e-6)
        assert c.max_wall_angle == pytest.approx(alpha, rel=1e-6)

    def test_divergence_loss(self):
        """LITERATURE: lambda = 0.9830 at 15 deg (Sutton & Biblarz Table 3-3)."""
        assert divergence_loss(math.radians(15.0)) == pytest.approx(0.9830, abs=5e-5)
        assert divergence_loss(0.0) == 1.0
        assert divergence_loss(math.radians(20.0)) == pytest.approx(0.9698, abs=5e-5)

    def test_contour_divergence_loss_agrees_for_a_cone(self):
        """The geometric loss computed from the contour must match the formula."""
        alpha = math.radians(18.0)
        c = conical_contour(
            throat_radius=R_T,
            area_ratio=30.0,
            half_angle=alpha,
            gamma=GAMMA,
            n_points=600,
        )
        assert c.divergence_loss() == pytest.approx(divergence_loss(alpha), rel=1e-5)

    def test_throat_arc_is_tangent_to_the_throat_plane(self):
        c = conical_contour(
            throat_radius=R_T, area_ratio=25.0, half_angle=math.radians(15.0),
            gamma=GAMMA, n_points=400,
        )
        # np.gradient uses a one-sided difference at the first point, so it
        # reads back half of the first arc step (0.25 deg by construction)
        assert c.wall_angle[0] == pytest.approx(0.0, abs=5e-3)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"area_ratio": 0.5},
            {"area_ratio": 1.0},
            {"throat_radius": 0.0},
            {"half_angle": 0.0},
            {"half_angle": math.pi},
            {"arc_ratio": 0.0},
        ],
    )
    def test_rejects_unphysical_input(self, kwargs):
        base = dict(
            throat_radius=R_T,
            area_ratio=25.0,
            half_angle=math.radians(15.0),
            gamma=GAMMA,
        )
        with pytest.raises(ValueError):
            conical_contour(**{**base, **kwargs})

    def test_rejects_an_area_ratio_the_arc_already_exceeds(self):
        with pytest.raises(ValueError, match="throat arc"):
            conical_contour(
                throat_radius=R_T,
                area_ratio=1.02,
                half_angle=math.radians(40.0),
                gamma=GAMMA,
                arc_ratio=3.0,
            )


class TestRao:
    def _bell(self, **kwargs):
        base = dict(
            throat_radius=R_T,
            area_ratio=25.0,
            theta_n=math.radians(30.0),
            theta_e=math.radians(9.0),
            gamma=GAMMA,
            percent_length=0.8,
            n_points=400,
        )
        return rao_contour(**{**base, **kwargs})

    def test_area_ratio_is_exact(self):
        for eps in (10.0, 25.0, 60.0):
            assert self._bell(area_ratio=eps).area_ratio == pytest.approx(
                eps, rel=1e-12
            )

    def test_end_angles_come_out_as_asked(self):
        """The parabola's construction must reproduce both end slopes.

        Checked against the differentiated curve, not against the Bezier
        algebra -- a control point placed correctly and a curve sampled wrongly
        would still fail this.
        """
        for theta_n_deg, theta_e_deg in ((30.0, 9.0), (25.0, 12.0), (37.0, 5.0)):
            c = self._bell(
                theta_n=math.radians(theta_n_deg), theta_e=math.radians(theta_e_deg)
            )
            assert math.degrees(c.exit_angle) == pytest.approx(theta_e_deg, abs=0.05)
            # theta_n occurs exactly at the arc-to-parabola join, where the
            # curvature jumps, so a central difference straddling it reads
            # slightly low -- a property of differentiating a C1 curve, not of
            # the construction
            assert math.degrees(c.max_wall_angle) == pytest.approx(
                theta_n_deg, abs=0.15
            )

    def test_percent_length_convention(self):
        """80% bell is 80% of a 15 deg cone of the same area ratio."""
        c = self._bell(percent_length=0.8)
        assert percent_length_of(c.length, R_T, 25.0) == pytest.approx(0.8, rel=1e-9)

    def test_a_bell_is_shorter_than_the_cone_it_replaces(self):
        bell = self._bell()
        cone = conical_length(R_T, 25.0, math.radians(15.0), arc_ratio=RAO_THROAT_ARC_RATIO)
        assert bell.length < cone

    def test_a_bell_beats_a_cone_on_divergence_loss(self):
        """The point of the family: exit angle down, momentum recovered."""
        bell = self._bell()
        cone = conical_contour(
            throat_radius=R_T,
            area_ratio=25.0,
            half_angle=math.radians(15.0),
            gamma=GAMMA,
        )
        assert bell.divergence_loss() > cone.divergence_loss()

    def test_wall_turns_back_towards_the_axis(self):
        c = self._bell()
        angles = c.wall_angle
        peak = int(np.argmax(angles))
        assert 0 < peak < len(c) - 1
        assert angles[-1] < angles[peak]

    def test_contour_is_smooth_at_the_arc_to_parabola_join(self):
        """No kink: the arc ends at theta_n and the parabola starts there.

        The bound is the arc's own sampling step, so this says the join is no
        rougher than the deliberate discretisation of the arc -- a genuine kink
        would show as a single jump far larger than its neighbours.
        """
        c = self._bell(n_points=800)
        jumps = np.abs(np.diff(c.wall_angle))
        assert np.max(jumps) < 1.5 * MAX_ARC_ANGLE_STEP

    def test_rejects_a_bell_that_does_not_turn_inwards(self):
        with pytest.raises(ValueError, match="must be less than"):
            self._bell(theta_e=math.radians(35.0))

    def test_rejects_an_impossible_length(self):
        with pytest.raises(ValueError):
            self._bell(percent_length=0.02)


class TestRaoChartIsAnHonestStub:
    def test_raises_and_says_exactly_what_is_needed(self):
        with pytest.raises(NotImplementedError) as excinfo:
            rao_angles(25.0, 0.8)
        message = str(excinfo.value)
        assert "digitised" in message
        assert "Fig. 3-14" in message
        # the docstring lists the ten curves to digitise
        assert "theta_n" in rao_angles.__doc__
        assert "60%" in rao_angles.__doc__


class TestIdealIsAnHonestStub:
    def test_raises_with_both_blockers_named(self):
        for fn in (ideal_contour, truncated_ideal_contour):
            with pytest.raises(NotImplementedError) as excinfo:
                fn(throat_radius=R_T, area_ratio=25.0, gamma=GAMMA)
            assert "Kliegel-Levine" in str(excinfo.value)


class TestContourType:
    def _c(self, n=101):
        x = np.linspace(0.0, 1.0, n)
        return Contour(
            x=x, y=R_T * (1.0 + x), throat_radius=R_T, gamma=GAMMA, name="ramp"
        )

    def test_truncation_makes_a_tic(self):
        full = conical_contour(
            throat_radius=R_T,
            area_ratio=25.0,
            half_angle=math.radians(15.0),
            gamma=GAMMA,
            n_points=400,
        )
        tic = full.truncate(0.8)
        assert tic.length == pytest.approx(0.8 * full.length, rel=1e-9)
        assert tic.area_ratio < full.area_ratio
        assert tic.metadata["length_fraction"] == 0.8
        assert "tic80" in tic.name

    def test_truncation_to_full_length_is_a_no_op(self):
        c = self._c()
        assert c.truncate(1.0) is c

    @pytest.mark.parametrize("fraction", [0.0, -0.1, 1.5])
    def test_truncation_range(self, fraction):
        with pytest.raises(ValueError):
            self._c().truncate(fraction)

    def test_resample_preserves_geometry(self):
        c = conical_contour(
            throat_radius=R_T,
            area_ratio=25.0,
            half_angle=math.radians(15.0),
            gamma=GAMMA,
            n_points=500,
        )
        r = c.resample(120)
        assert len(r) == 120
        assert r.area_ratio == pytest.approx(c.area_ratio, rel=1e-6)
        assert r.length == pytest.approx(c.length, rel=1e-9)

    def test_rejects_malformed_contours(self):
        x = np.linspace(0.0, 1.0, 10)
        good = dict(x=x, y=np.ones_like(x), throat_radius=R_T, gamma=GAMMA)
        with pytest.raises(ValueError, match="same shape"):
            Contour(**{**good, "y": np.ones(9)})
        with pytest.raises(ValueError, match="increase monotonically"):
            Contour(**{**good, "x": x[::-1]})
        with pytest.raises(ValueError, match="positive"):
            Contour(**{**good, "y": np.zeros_like(x)})
        with pytest.raises(ValueError, match="at least two"):
            Contour(x=x[:1], y=np.ones(1), throat_radius=R_T, gamma=GAMMA)
        with pytest.raises(ValueError, match="throat_radius"):
            Contour(**{**good, "throat_radius": 0.0})

    def test_summary_reports_the_headline_numbers(self):
        c = conical_contour(
            throat_radius=R_T,
            area_ratio=25.0,
            half_angle=math.radians(15.0),
            gamma=GAMMA,
        )
        s = c.summary()
        assert s["area_ratio"] == pytest.approx(25.0, rel=1e-12)
        assert s["exit_angle_deg"] == pytest.approx(15.0, rel=1e-4)
        assert 0.9 < s["divergence_loss"] < 1.0
