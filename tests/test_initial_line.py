"""Tests for the Sauer transonic start line.

Tags as in test_gasdynamics: LITERATURE for published values, ANALYTIC for
quantities re-derived here by an independent route.  Sauer's solution is
analytic, so everything here is ANALYTIC -- but note the distinction between
testing that the *series solves its own governing equation* (which is a real
check of the algebra) and testing that it matches reality (which it only does
to small-disturbance order, and which the discharge-coefficient trend probes).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from core import gasdynamics as gd
from core.moc.initial_line import (
    KliegelLevineTransonic,
    SauerTransonic,
)

GAMMA = 1.2


def sauer(curvature_ratio=2.0, gamma=GAMMA, y_t=0.05, axisymmetric=True):
    return SauerTransonic(
        gamma=gamma,
        throat_radius=y_t,
        curvature_ratio=curvature_ratio,
        axisymmetric=axisymmetric,
    )


class TestGoverningEquation:
    """ANALYTIC: the series must satisfy the equations it was derived from."""

    @pytest.mark.parametrize("axisymmetric", [True, False])
    @pytest.mark.parametrize("x", [-0.004, 0.0, 0.003])
    @pytest.mark.parametrize("y", [0.005, 0.02, 0.045])
    def test_transonic_small_disturbance_equation(self, axisymmetric, x, y):
        """(g+1) u' du'/dx = dv'/dy + delta v'/y, to the order of the series.

        The truncated series satisfies this exactly at orders y^0 and y^2 and
        leaves an O(y^4) remainder, so the residual is compared against the
        size of the terms rather than against zero.
        """
        s = sauer(axisymmetric=axisymmetric)
        h = 1e-7
        u = lambda xx, yy: s.perturbations(xx, yy)[0]  # noqa: E731
        v = lambda xx, yy: s.perturbations(xx, yy)[1]  # noqa: E731

        du_dx = (u(x + h, y) - u(x - h, y)) / (2 * h)
        dv_dy = (v(x, y + h) - v(x, y - h)) / (2 * h)
        lhs = (s.gamma + 1.0) * u(x, y) * du_dx
        rhs = dv_dy + s.delta * v(x, y) / y
        scale = max(abs(lhs), abs(rhs))
        # residual must be small compared with the terms themselves
        assert abs(lhs - rhs) < 0.02 * scale

    @pytest.mark.parametrize("axisymmetric", [True, False])
    def test_irrotationality(self, axisymmetric):
        """ANALYTIC: du'/dy = dv'/dx must hold identically for this series."""
        s = sauer(axisymmetric=axisymmetric)
        h = 1e-7
        x, y = 0.002, 0.03
        du_dy = (
            s.perturbations(x, y + h)[0] - s.perturbations(x, y - h)[0]
        ) / (2 * h)
        dv_dx = (
            s.perturbations(x + h, y)[1] - s.perturbations(x - h, y)[1]
        ) / (2 * h)
        assert du_dy == pytest.approx(dv_dx, rel=1e-6)


class TestScaleAndGeometry:
    @pytest.mark.parametrize("curvature_ratio", [0.5, 1.0, 2.0, 5.0, 100.0])
    def test_alpha_matches_its_closed_form(self, curvature_ratio):
        """ANALYTIC: alpha = sqrt((1+delta)/((g+1) R_c y_t)), units 1/m."""
        s = sauer(curvature_ratio)
        expected = math.sqrt(2.0 / ((GAMMA + 1.0) * s.radius_of_curvature * s.throat_radius))
        assert s.alpha == pytest.approx(expected, rel=1e-14)

    def test_planar_and_axisymmetric_alpha_differ_by_root_two(self):
        """ANALYTIC: the (1+delta) factor is the only difference in alpha."""
        axi = sauer(axisymmetric=True)
        pla = sauer(axisymmetric=False)
        assert axi.alpha / pla.alpha == pytest.approx(math.sqrt(2.0), rel=1e-14)

    def test_flow_is_sonic_at_the_geometric_throat_on_the_axis(self):
        """ANALYTIC: u' = alpha x and v' = 0 on the axis, so M(0,0) = 1."""
        s = sauer()
        mach, theta = s.flow(0.0, 0.0)
        assert mach == pytest.approx(1.0, abs=1e-12)
        assert theta == pytest.approx(0.0, abs=1e-14)

    @pytest.mark.parametrize("curvature_ratio", [0.5, 1.0, 2.0, 5.0])
    def test_sonic_line_is_curved_and_reaches_the_wall_upstream(self, curvature_ratio):
        """ANALYTIC: rule 2's whole point -- the sonic surface is not straight.

        x_s(y) = -(g+1) alpha y^2 / (2(1+delta)) is negative off the axis, so
        the wall goes sonic upstream of the geometric throat.  The offset grows
        as the throat is tightened, which is why R_tc/R_t is a user parameter
        and not a constant buried in the code.
        """
        s = sauer(curvature_ratio)
        assert s.sonic_line_x(0.0) == 0.0
        x_wall = s.sonic_line_x(s.throat_radius)
        assert x_wall < 0.0
        # u' vanishes on that line, by construction
        u, _ = s.perturbations(x_wall, s.throat_radius)
        assert u == pytest.approx(0.0, abs=1e-15)

    def test_tighter_throat_curves_the_sonic_line_more(self):
        """ANALYTIC: |x_s| at the wall scales as 1/sqrt(R_tc)."""
        loose = sauer(20.0)
        tight = sauer(0.8)
        assert abs(tight.sonic_line_x(tight.throat_radius)) > abs(
            loose.sonic_line_x(loose.throat_radius)
        )

    def test_wall_arc_geometry(self):
        """ANALYTIC: the throat arc is a circle of radius R_tc tangent at x=0."""
        s = sauer(2.0)
        assert s.wall_y(0.0) == pytest.approx(s.throat_radius, rel=1e-14)
        assert s.wall_angle(0.0) == pytest.approx(0.0, abs=1e-15)
        x = 0.3 * s.radius_of_curvature
        # circle: y = y_t + R - sqrt(R^2 - x^2), slope angle = asin(x/R)
        r = s.radius_of_curvature
        assert s.wall_y(x) == pytest.approx(
            s.throat_radius + r - math.sqrt(r * r - x * x), rel=1e-14
        )
        assert math.tan(s.wall_angle(x)) == pytest.approx(
            x / math.sqrt(r * r - x * x), rel=1e-12
        )

    @pytest.mark.parametrize("curvature_ratio", [1.0, 4.0, 20.0])
    def test_wall_matching_condition(self, curvature_ratio):
        """ANALYTIC: alpha was fixed by matching dv'/dx at the wall to 1/R_c.

        This is the step that determines the scale of the entire solution, and
        a lost factor of (1+delta) here would shift every start line by tens of
        percent while leaving the shape of the field looking perfectly sane.
        The test differentiates the *implemented* series rather than re-using
        the alpha formula, so it checks the matching and not just the algebra.

        Note what is NOT asserted: that the flow slope equals the arc slope.
        It does not, and it should not -- Sauer matched only the term linear in
        x, leaving the cubic-in-y term as a finite flow angle at x = 0.  The
        start line is therefore not exactly tangent to the throat arc, which is
        a known limitation of the small-disturbance solution rather than a bug.
        """
        s = sauer(curvature_ratio)
        h = 1e-8
        y_t = s.throat_radius
        dv_dx = (
            s.perturbations(h, y_t)[1] - s.perturbations(-h, y_t)[1]
        ) / (2 * h)
        assert dv_dx == pytest.approx(1.0 / s.radius_of_curvature, rel=1e-6)


class TestInitialLine:
    def test_station_is_closed_form_on_the_axis(self):
        """ANALYTIC: M* = 1 + alpha x on the axis, so the station is exact."""
        s = sauer(3.0)
        for m in (1.02, 1.05, 1.1):
            x = s.station_for_axis_mach(m)
            mach, theta = s.flow(x, 0.0)
            assert mach == pytest.approx(m, rel=1e-12)
            assert theta == pytest.approx(0.0, abs=1e-15)

    def test_line_runs_from_axis_to_wall(self):
        s = sauer(3.0)
        line = s.initial_line(15, axis_mach=1.05)
        assert len(line) == 15
        assert line[0].y == 0.0
        assert line[0].theta == pytest.approx(0.0, abs=1e-15)
        assert line[0].mach == pytest.approx(1.05, rel=1e-12)
        assert line[-1].y == pytest.approx(s.wall_y(line.x_station), rel=1e-14)
        ys = [p.y for p in line]
        assert ys == sorted(ys)

    def test_line_is_supersonic_everywhere(self):
        """A start line with a subsonic node is not a valid MOC start line."""
        for cr in (0.7, 2.0, 10.0):
            line = sauer(cr).initial_line(21, axis_mach=1.02)
            assert min(p.mach for p in line) > 1.0

    def test_mach_and_angle_increase_outward(self):
        """ANALYTIC: u' grows as y^2 and v' as y, so both rise off the axis."""
        line = sauer(2.0).initial_line(21, axis_mach=1.05)
        machs = [p.mach for p in line]
        thetas = [p.theta for p in line]
        assert machs == sorted(machs)
        assert thetas == sorted(thetas)
        assert thetas[-1] > 0.0

    def test_line_flattens_as_the_throat_is_opened_out(self):
        """ANALYTIC: R_tc/R_t -> inf is the one-dimensional limit.

        The start line must then become a straight, uniform, parallel-flow line
        -- which is the *only* circumstance in which the straight sonic line
        rule 2 forbids would have been acceptable.
        """
        spreads = []
        angles = []
        for cr in (2.0, 20.0, 200.0, 2000.0):
            line = sauer(cr).initial_line(31, axis_mach=1.05)
            spreads.append(max(p.mach for p in line) - min(p.mach for p in line))
            angles.append(max(abs(p.theta) for p in line))
        assert spreads == sorted(spreads, reverse=True)
        assert angles == sorted(angles, reverse=True)
        assert spreads[-1] < 1e-3
        # theta at the wall scales as (M*-1) sqrt(y_t / R_tc), so opening the
        # throat by 1000x buys a factor of ~32 in flow angle, not more.
        assert angles[-1] < 2e-3

    def test_needs_at_least_three_points(self):
        with pytest.raises(ValueError):
            sauer().initial_line(2)

    def test_rejects_subsonic_station(self):
        with pytest.raises(ValueError):
            sauer().station_for_axis_mach(1.0)


class TestDischargeCoefficient:
    """ANALYTIC: mass flow across the start line, against the 1-D ideal."""

    def test_tends_to_one_for_a_gentle_throat(self):
        s = sauer(500.0)
        cd = s.initial_line(201, axis_mach=1.02).discharge_coefficient(s.throat_radius)
        assert cd == pytest.approx(1.0, abs=2e-3)

    def test_falls_below_one_as_the_throat_tightens(self):
        """A curved sonic surface passes less mass than a flat one."""
        cds = []
        for cr in (0.5, 1.0, 2.0, 5.0, 50.0):
            s = sauer(cr)
            cds.append(
                s.initial_line(201, axis_mach=1.02).discharge_coefficient(s.throat_radius)
            )
        assert cds == sorted(cds)
        assert cds[0] < cds[-1]
        assert cds[-1] == pytest.approx(1.0, abs=1e-2)

    def test_is_physically_plausible(self):
        """C_d in the 0.9-1.0 band for throats anyone would actually build."""
        for cr in (1.0, 2.0, 5.0):
            s = sauer(cr)
            cd = s.initial_line(201, axis_mach=1.02).discharge_coefficient(
                s.throat_radius
            )
            assert 0.9 < cd <= 1.005


class TestValidityReporting:
    def test_validity_reports_the_perturbation_size(self):
        """Rule 6 in spirit: the solution says how far it has been stretched."""
        gentle = sauer(20.0).validity()
        tight = sauer(0.4).validity()
        assert tight["max_u_perturbation"] > gentle["max_u_perturbation"]
        assert gentle["max_u_perturbation"] < 0.1

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"throat_radius": 0.0},
            {"throat_radius": -0.05},
            {"curvature_ratio": 0.0},
            {"gamma": 1.0},
        ],
    )
    def test_rejects_unphysical_geometry(self, kwargs):
        base = {"gamma": GAMMA, "throat_radius": 0.05, "curvature_ratio": 2.0}
        with pytest.raises(ValueError):
            SauerTransonic(**{**base, **kwargs})


class TestKliegelLevineIsAnHonestStub:
    """Rule 3: no invented coefficients, and the stub says what is needed."""

    def test_raises_with_the_citation(self):
        kl = KliegelLevineTransonic(
            gamma=GAMMA, throat_radius=0.05, curvature_ratio=0.5
        )
        with pytest.raises(NotImplementedError, match="Kliegel"):
            kl.perturbations(0.0, 0.0)
        with pytest.raises(NotImplementedError) as excinfo:
            kl.initial_line(11)
        assert "Kliegel-Levine" in str(excinfo.value)


class TestCharacteristicMachHelpers:
    """ANALYTIC: the M <-> M* pair added to gasdynamics for this module."""

    @pytest.mark.parametrize("gamma", [1.2, 1.4, 5.0 / 3.0])
    @pytest.mark.parametrize("M", [0.0, 0.5, 1.0, 2.0, 5.0, 20.0])
    def test_roundtrip(self, gamma, M):
        ms = float(gd.characteristic_mach(M, gamma))
        assert gd.mach_from_characteristic_mach(ms, gamma) == pytest.approx(M, abs=1e-9)

    @pytest.mark.parametrize("gamma", [1.2, 1.4])
    def test_sonic_and_limit(self, gamma):
        assert gd.characteristic_mach(1.0, gamma) == pytest.approx(1.0, rel=1e-14)
        limit = math.sqrt((gamma + 1.0) / (gamma - 1.0))
        assert float(gd.characteristic_mach(1e8, gamma)) == pytest.approx(
            limit, rel=1e-8
        )
        with pytest.raises(ValueError):
            gd.mach_from_characteristic_mach(limit, gamma)

    def test_is_vectorised(self):
        M = np.array([0.5, 1.0, 3.0])
        assert gd.characteristic_mach(M, 1.4).shape == M.shape
