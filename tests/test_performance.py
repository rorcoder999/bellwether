"""Tests for thrust coefficient, altitude sweeps and delivered impulse.

C_F is checked against values computed independently from the closed form and
against limits that have to hold (vacuum C_F above sea-level C_F, the optimum
at matched exit pressure, monotonic Isp with altitude for a fixed nozzle).
The dual-bell sweep is checked for the behaviour that makes it worth building:
a step at transition, base performance below it, full performance above.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from core import atmosphere
from core import gasdynamics as gd
from core.contours.conical import conical_contour
from core.contours.dualbell import dual_bell
from core.contours.rao import rao_contour
from core.performance import (
    Trajectory,
    altitude_sweep,
    compare_impulse,
    delivered_impulse,
    dual_bell_sweep,
    performance_at,
    thrust_coefficient,
)
from core.separation import summerfield

GAMMA = 1.2
R_T = 0.05
P_C = 5.0e6
T_C = 3400.0
R_GAS = 355.0
CHAMBER = dict(
    chamber_pressure=P_C,
    chamber_temperature=T_C,
    specific_gas_constant=R_GAS,
)


@pytest.fixture(scope="module")
def cone():
    return conical_contour(
        throat_radius=R_T,
        area_ratio=45.0,
        half_angle=math.radians(15.0),
        gamma=GAMMA,
        n_points=300,
    )


@pytest.fixture(scope="module")
def bell():
    return rao_contour(
        throat_radius=R_T,
        area_ratio=45.0,
        theta_n=math.radians(33.0),
        theta_e=math.radians(7.0),
        gamma=GAMMA,
        percent_length=0.8,
        n_points=300,
    )


@pytest.fixture(scope="module")
def design():
    base = rao_contour(
        throat_radius=R_T,
        area_ratio=80.0,
        theta_n=math.radians(33.0),
        theta_e=math.radians(7.0),
        gamma=GAMMA,
        percent_length=0.8,
        n_points=400,
    )
    return dual_bell(
        base=base,
        inflection_area_ratio=20.0,
        exit_area_ratio=45.0,
        inflection_angle_jump=math.radians(6.0),
        family="CP",
        n_points=60,
    )


class TestThrustCoefficient:
    @pytest.mark.parametrize("gamma", [1.2, 1.3, 1.4])
    @pytest.mark.parametrize("eps", [5.0, 25.0, 100.0])
    def test_matches_the_closed_form(self, gamma, eps):
        """ANALYTIC: re-derived here rather than taken from the module.

        Momentum term plus pressure term, written out independently, which
        catches a mis-grouped exponent that a self-consistency check would not.
        """
        got = thrust_coefficient(
            gamma=gamma,
            area_ratio=eps,
            chamber_pressure=P_C,
            ambient_pressure=0.0,
        )
        m_e = gd.mach_from_area_ratio(eps, gamma, "supersonic").value
        pr = float(gd.pressure_ratio(m_e, gamma))
        g = gamma
        momentum = math.sqrt(
            (2 * g * g / (g - 1))
            * (2 / (g + 1)) ** ((g + 1) / (g - 1))
            * (1 - pr ** ((g - 1) / g))
        )
        expected = momentum + pr * eps
        assert got["cf"] == pytest.approx(expected, rel=1e-12)

    def test_vacuum_beats_sea_level(self):
        vacuum = thrust_coefficient(
            gamma=GAMMA, area_ratio=45.0, chamber_pressure=P_C, ambient_pressure=0.0
        )
        sea = thrust_coefficient(
            gamma=GAMMA,
            area_ratio=45.0,
            chamber_pressure=P_C,
            ambient_pressure=101325.0,
        )
        assert vacuum["cf"] > sea["cf"]

    def test_is_maximised_at_matched_exit_pressure(self):
        """ANALYTIC: the optimum-expansion theorem, as a numerical check.

        For a fixed ambient, C_F peaks at the area ratio whose exit pressure
        equals ambient.  Anything else means the pressure term has the wrong
        sign or the wrong area.
        """
        ambient = 20_000.0
        matched_mach = float(gd.mach_from_pressure_ratio(ambient / P_C, GAMMA))
        matched_eps = float(gd.area_ratio(matched_mach, GAMMA))
        cfs = {}
        for eps in (0.6 * matched_eps, matched_eps, 1.6 * matched_eps):
            cfs[eps] = thrust_coefficient(
                gamma=GAMMA,
                area_ratio=eps,
                chamber_pressure=P_C,
                ambient_pressure=ambient,
            )["cf"]
        assert cfs[matched_eps] > cfs[0.6 * matched_eps]
        assert cfs[matched_eps] > cfs[1.6 * matched_eps]

    def test_sea_level_cf_is_in_the_textbook_range(self):
        """A sanity band: real engines run C_F of roughly 1.3-1.9."""
        cf = thrust_coefficient(
            gamma=GAMMA,
            area_ratio=8.0,
            chamber_pressure=P_C,
            ambient_pressure=101325.0,
        )["cf"]
        assert 1.2 < cf < 2.0

    def test_separation_truncates_the_nozzle(self):
        """An overexpanded nozzle at sea level must report itself separated."""
        result = thrust_coefficient(
            gamma=GAMMA,
            area_ratio=200.0,
            chamber_pressure=1.0e6,
            ambient_pressure=101325.0,
            separation=summerfield(),
        )
        assert result["separated"] is True
        assert result["area_ratio"] < 200.0

    def test_separation_improves_cf_over_the_full_flowing_fiction(self):
        """The reason the separated branch exists.

        Pretending a badly overexpanded nozzle flows full predicts a large
        negative pressure thrust that no real nozzle suffers, because the flow
        leaves the wall instead.
        """
        common = dict(
            gamma=GAMMA,
            area_ratio=200.0,
            chamber_pressure=1.0e6,
            ambient_pressure=101325.0,
        )
        assert (
            thrust_coefficient(**common, separation=summerfield())["cf"]
            > thrust_coefficient(**common)["cf"]
        )

    def test_a_well_expanded_nozzle_is_not_flagged_separated(self):
        result = thrust_coefficient(
            gamma=GAMMA,
            area_ratio=45.0,
            chamber_pressure=P_C,
            ambient_pressure=1000.0,
            separation=summerfield(),
        )
        assert result["separated"] is False
        assert result["area_ratio"] == pytest.approx(45.0)

    def test_rejects_impossible_input(self):
        with pytest.raises(ValueError, match="area_ratio"):
            thrust_coefficient(
                gamma=GAMMA,
                area_ratio=0.5,
                chamber_pressure=P_C,
                ambient_pressure=0.0,
            )


class TestPerformancePoint:
    def test_takes_geometry_from_a_contour(self, bell):
        point = performance_at(altitude=10_000.0, contour=bell, **CHAMBER)
        assert point.specific_impulse > 0.0
        assert point.thrust > 0.0
        assert "divergence" in point.losses_applied

    def test_uses_the_contours_own_divergence_loss(self, cone, bell):
        """The point of generating geometry: the bell keeps more momentum."""
        cone_pt = performance_at(altitude=20_000.0, contour=cone, **CHAMBER)
        bell_pt = performance_at(altitude=20_000.0, contour=bell, **CHAMBER)
        assert bell_pt.specific_impulse > cone_pt.specific_impulse

    def test_extra_loss_factors_are_recorded_not_hidden(self, bell):
        plain = performance_at(altitude=10_000.0, contour=bell, **CHAMBER)
        lossy = performance_at(
            altitude=10_000.0,
            contour=bell,
            boundary_layer_efficiency=0.98,
            kinetic_efficiency=0.99,
            **CHAMBER,
        )
        assert lossy.specific_impulse < plain.specific_impulse
        assert "boundary_layer" in lossy.losses_applied
        assert "kinetic" in lossy.losses_applied
        assert "boundary_layer" not in plain.losses_applied

    def test_loss_factors_must_be_efficiencies(self, bell):
        for bad in (0.0, -0.1, 1.2):
            with pytest.raises(ValueError, match="must lie in"):
                performance_at(
                    altitude=0.0,
                    contour=bell,
                    boundary_layer_efficiency=bad,
                    **CHAMBER,
                )

    def test_needs_geometry_from_somewhere(self):
        with pytest.raises(ValueError, match="need either a contour"):
            performance_at(altitude=0.0, **CHAMBER)

    def test_cstar_matches_gasdynamics(self, bell):
        point = performance_at(altitude=0.0, contour=bell, **CHAMBER)
        assert point.characteristic_velocity == pytest.approx(
            gd.characteristic_velocity(GAMMA, T_C, R_GAS), rel=1e-12
        )


class TestAltitudeSweep:
    def test_isp_rises_with_altitude(self, bell):
        sweep = altitude_sweep(
            name="bell",
            altitudes=np.linspace(0.0, 60_000.0, 40),
            contour=bell,
            separation=summerfield(),
            **CHAMBER,
        )
        assert np.all(np.diff(sweep.isp) > 0.0)

    def test_interpolators_agree_with_the_samples(self, bell):
        sweep = altitude_sweep(
            name="bell",
            altitudes=np.linspace(0.0, 40_000.0, 25),
            contour=bell,
            **CHAMBER,
        )
        assert sweep.isp_at(float(sweep.altitudes[7])) == pytest.approx(
            sweep.isp[7], rel=1e-12
        )
        assert sweep.thrust_at(0.0) == pytest.approx(sweep.thrust[0], rel=1e-12)


class TestDualBellSweep:
    def test_switches_mode_at_the_transition(self, design):
        sweep = dual_bell_sweep(
            design=design,
            altitudes=np.linspace(0.0, 40_000.0, 200),
            **CHAMBER,
        )
        eps = np.array([p.area_ratio for p in sweep.points])
        # low altitude: flowing to the inflection; high altitude: full nozzle
        assert eps[0] < eps[-1]
        assert eps[-1] == pytest.approx(design.exit_area_ratio, rel=1e-6)

    def test_the_step_lands_at_the_predicted_transition(self, design):
        from core.separation import TransitionPredictor

        predicted = TransitionPredictor(chamber_pressure=P_C).predict(design)[0]
        altitudes = np.linspace(0.0, 40_000.0, 400)
        sweep = dual_bell_sweep(design=design, altitudes=altitudes, **CHAMBER)
        eps = np.array([p.area_ratio for p in sweep.points])
        step_index = int(np.argmax(np.diff(eps)))
        step_altitude = altitudes[step_index]
        assert step_altitude == pytest.approx(
            predicted.transition_altitude, abs=200.0
        )

    def test_beats_both_fixed_nozzles_across_the_range(self, design):
        """The claim the concept rests on, checked at two altitudes.

        The two fixed nozzles are the dual bell's *own* base and full contours,
        so all three get identical geometric treatment -- comparing against a
        bare area ratio would give the fixed nozzles no divergence loss at all
        and quietly hand them the comparison.
        """
        altitudes = np.array([0.0, 30_000.0])
        duo = dual_bell_sweep(design=design, altitudes=altitudes, **CHAMBER)
        small = altitude_sweep(
            name="base",
            altitudes=altitudes,
            contour=design.base,
            separation=summerfield(),
            **CHAMBER,
        )
        big = altitude_sweep(
            name="full",
            altitudes=altitudes,
            contour=design.contour,
            separation=summerfield(),
            **CHAMBER,
        )
        # high altitude: performs like the big nozzle, not the small one
        assert duo.isp[1] > small.isp[1]
        assert duo.isp[1] == pytest.approx(big.isp[1], rel=0.02)
        # sea level: no worse than either fixed nozzle
        assert duo.isp[0] >= big.isp[0] * 0.999
        assert duo.isp[0] >= small.isp[0] * 0.98

    def test_records_which_criterion_produced_it(self, design):
        sweep = dual_bell_sweep(
            design=design, altitudes=np.linspace(0.0, 30_000.0, 10), **CHAMBER
        )
        assert sweep.metadata["criterion"] == "summerfield"
        assert "Summerfield" in sweep.metadata["reference"]


class TestTrajectoryImpulse:
    def test_impulse_is_thrust_times_time_for_a_constant_altitude(self, bell):
        """ANALYTIC: a trajectory that does not climb integrates trivially."""
        altitudes = np.linspace(0.0, 20_000.0, 60)
        sweep = altitude_sweep(
            name="bell", altitudes=altitudes, contour=bell, **CHAMBER
        )
        flat = Trajectory(
            time=np.linspace(0.0, 100.0, 50),
            altitude=np.full(50, 10_000.0),
            name="level",
        )
        expected = sweep.thrust_at(10_000.0) * 100.0
        assert delivered_impulse(sweep, flat) == pytest.approx(expected, rel=1e-6)

    def test_compare_reports_percentages_against_a_named_baseline(
        self, cone, bell, design
    ):
        altitudes = np.linspace(0.0, 60_000.0, 250)
        sweeps = [
            altitude_sweep(
                name="conical",
                altitudes=altitudes,
                contour=cone,
                separation=summerfield(),
                **CHAMBER,
            ),
            altitude_sweep(
                name="rao",
                altitudes=altitudes,
                contour=bell,
                separation=summerfield(),
                **CHAMBER,
            ),
            dual_bell_sweep(design=design, altitudes=altitudes, **CHAMBER),
        ]
        trajectory = Trajectory.linear_climb(
            burn_time=150.0, final_altitude=60_000.0
        )
        rows = compare_impulse(sweeps, trajectory, baseline="conical")
        assert rows[0]["impulse_vs_baseline_pct"] == pytest.approx(0.0, abs=1e-9)
        assert all(r["baseline"] == "conical" for r in rows)
        # the bell recovers divergence loss, so it must beat the cone
        assert rows[1]["impulse_vs_baseline_pct"] > 0.0

    def test_rejects_an_unknown_baseline(self, bell):
        sweep = altitude_sweep(
            name="bell", altitudes=np.linspace(0.0, 10_000.0, 5), contour=bell,
            **CHAMBER,
        )
        with pytest.raises(KeyError, match="baseline"):
            compare_impulse(
                [sweep], Trajectory.linear_climb(burn_time=10.0, final_altitude=1e4),
                baseline="nope",
            )

    def test_trajectory_validates_its_input(self):
        with pytest.raises(ValueError, match="same shape"):
            Trajectory(time=np.array([0.0, 1.0]), altitude=np.array([0.0]))
        with pytest.raises(ValueError, match="at least two"):
            Trajectory(time=np.array([0.0]), altitude=np.array([0.0]))
        with pytest.raises(ValueError, match="monotonically"):
            Trajectory(
                time=np.array([0.0, 2.0, 1.0]), altitude=np.zeros(3)
            )

    def test_the_placeholder_trajectory_says_it_is_one(self):
        traj = Trajectory.linear_climb(burn_time=100.0, final_altitude=50_000.0)
        assert "placeholder" in traj.name
        assert traj.burn_time == pytest.approx(100.0)
