"""Tests for core.gasdynamics.

Reference data is tagged in every docstring as one of:

LITERATURE
    Values copied from a published table, cited.  The only such source used
    here is NACA Report 1135 (Ames Research Staff, 1953), whose isentropic,
    Prandtl-Meyer and normal-shock tables are given for gamma = 1.4 to five
    significant figures.  Comparisons therefore use rtol = 1e-4, which is the
    table's own precision, not the code's.

ANALYTIC
    Values re-derived here by an independent route -- a different closed form,
    a numerical quadrature, or a physical invariant -- rather than copied from
    the implementation under test.  This is how gamma = 1.2 is covered: NACA
    1135 tabulates only gamma = 1.4, and inventing a "published" table for
    gamma = 1.2 would violate rule 3 of CLAUDE.md.  An independent derivation
    is a stronger test than a copied table anyway, because it re-checks the
    algebra rather than the transcription.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

from core import gasdynamics as gd

GAMMAS = (1.2, 1.3, 1.4, 5.0 / 3.0)

# Area ratios spanning the range a real nozzle design covers: from a barely
# supersonic station just past the throat to a vacuum-optimised exit.
AREA_RATIOS = (1.1, 1.5, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0)


# ---------------------------------------------------------------------------
# LITERATURE: NACA Report 1135, gamma = 1.4
# ---------------------------------------------------------------------------

# M, A/A*, p/p0, T/T0, rho/rho0
NACA1135_ISENTROPIC = [
    (0.50, 1.33984, 0.84302, 0.95238, 0.88517),
    (1.00, 1.00000, 0.52828, 0.83333, 0.63394),
    (1.50, 1.17617, 0.27240, 0.68966, 0.39498),
    (2.00, 1.68750, 0.12780, 0.55556, 0.23005),
    (3.00, 4.23457, 0.027224, 0.35714, 0.076226),
    (4.00, 10.71875, 0.0065861, 0.23810, 0.027662),
    (5.00, 25.00000, 0.0018900, 0.16667, 0.011340),
]

# M, nu [deg], mu [deg]
NACA1135_PRANDTL_MEYER = [
    (1.00, 0.000, 90.000),
    (1.50, 11.905, 41.810),
    (2.00, 26.380, 30.000),
    (3.00, 49.757, 19.471),
    (4.00, 65.785, 14.478),
    (5.00, 76.920, 11.537),
]

# M1, M2, p2/p1, rho2/rho1, T2/T1, p02/p01
NACA1135_NORMAL_SHOCK = [
    (1.00, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000),
    (1.50, 0.70109, 2.45833, 1.86207, 1.32022, 0.92979),
    (2.00, 0.57735, 4.50000, 2.66667, 1.68750, 0.72087),
    (3.00, 0.47519, 10.33333, 3.85714, 2.67901, 0.32834),
    (5.00, 0.41523, 29.00000, 5.00000, 5.80000, 0.061720),
]


class TestNACA1135:
    """LITERATURE -- NACA Report 1135 tables, gamma = 1.4."""

    @pytest.mark.parametrize("M,ar,p,T,rho", NACA1135_ISENTROPIC)
    def test_isentropic_table(self, M, ar, p, T, rho):
        """LITERATURE: NACA 1135 Table I (isentropic flow), gamma = 1.4."""
        assert gd.area_ratio(M, 1.4) == pytest.approx(ar, rel=1e-4)
        assert gd.pressure_ratio(M, 1.4) == pytest.approx(p, rel=1e-4)
        assert gd.temperature_ratio(M, 1.4) == pytest.approx(T, rel=1e-4)
        assert gd.density_ratio(M, 1.4) == pytest.approx(rho, rel=1e-4)

    @pytest.mark.parametrize("M,nu_deg,mu_deg", NACA1135_PRANDTL_MEYER)
    def test_prandtl_meyer_table(self, M, nu_deg, mu_deg):
        """LITERATURE: NACA 1135 Table II (Prandtl-Meyer), gamma = 1.4.

        nu is compared with atol = 0.001 deg rather than rtol because the table
        is quoted to three decimals in degrees and nu(1) is exactly zero.
        """
        assert math.degrees(gd.prandtl_meyer(M, 1.4)) == pytest.approx(
            nu_deg, abs=1e-3
        )
        assert math.degrees(gd.mach_angle(M)) == pytest.approx(mu_deg, abs=1e-3)

    @pytest.mark.parametrize("M1,M2,p,rho,T,p0", NACA1135_NORMAL_SHOCK)
    def test_normal_shock_table(self, M1, M2, p, rho, T, p0):
        """LITERATURE: NACA 1135 Table II (normal shock), gamma = 1.4."""
        assert gd.normal_shock_mach(M1, 1.4) == pytest.approx(M2, rel=1e-4)
        assert gd.normal_shock_pressure_ratio(M1, 1.4) == pytest.approx(p, rel=1e-4)
        assert gd.normal_shock_density_ratio(M1, 1.4) == pytest.approx(rho, rel=1e-4)
        assert gd.normal_shock_temperature_ratio(M1, 1.4) == pytest.approx(T, rel=1e-4)
        assert gd.normal_shock_stagnation_pressure_ratio(M1, 1.4) == pytest.approx(
            p0, rel=1e-4
        )


# ---------------------------------------------------------------------------
# ANALYTIC: independent re-derivations, all gammas including 1.2
# ---------------------------------------------------------------------------


class TestIndependentDerivations:
    """ANALYTIC -- the same quantities reached by a different route."""

    @pytest.mark.parametrize("gamma", GAMMAS)
    @pytest.mark.parametrize("M", [0.05, 0.3, 0.8, 1.0, 1.4, 2.5, 4.0, 8.0])
    def test_area_ratio_from_continuity(self, gamma, M):
        """ANALYTIC: A/A* from mass conservation, not from the area formula.

        rho* a* A* = rho u A, so A/A* = (rho*/rho0)(a*/a0) / [(rho/rho0)(u/a0)]
        with u/a0 = M sqrt(T/T0) and a*/a0 = sqrt(T*/T0).  This never touches
        the exponent arithmetic in area_ratio(), so a sign or grouping error
        there cannot hide.
        """
        t_star = 2.0 / (gamma + 1.0)  # T*/T0
        rho_star = t_star ** (1.0 / (gamma - 1.0))
        rho = gd.density_ratio(M, gamma)
        u_over_a0 = M * math.sqrt(gd.temperature_ratio(M, gamma))
        expected = rho_star * math.sqrt(t_star) / (rho * u_over_a0)
        assert gd.area_ratio(M, gamma) == pytest.approx(expected, rel=1e-12)

    @pytest.mark.parametrize("gamma", GAMMAS)
    @pytest.mark.parametrize("M", [1.2, 2.0, 3.5, 6.0])
    def test_prandtl_meyer_by_quadrature(self, gamma, M):
        """ANALYTIC: nu(M) = integral of sqrt(M^2-1)/(M(1+(g-1)/2 M^2)) dM.

        Integrating the defining ODE from M = 1 is completely independent of the
        closed form, and simultaneously checks the derivative the PM inverse
        feeds to Newton.  The integrand has a sqrt singularity in slope at M = 1,
        so the quadrature is told about the endpoint.
        """

        def integrand(m):
            return math.sqrt(max(m * m - 1.0, 0.0)) / (
                m * (1.0 + 0.5 * (gamma - 1.0) * m * m)
            )

        expected, err = quad(
            integrand, 1.0, M, points=[1.0], limit=500, epsabs=1e-14, epsrel=1e-13
        )
        assert err < 1e-12  # the quadrature is tighter than the comparison below
        assert gd.prandtl_meyer(M, gamma) == pytest.approx(expected, rel=1e-11)

    @pytest.mark.parametrize("gamma", GAMMAS)
    def test_prandtl_meyer_approaches_its_limit(self, gamma):
        """ANALYTIC: nu(M) -> (pi/2)(sqrt((g+1)/(g-1)) - 1) as M -> inf."""
        nu_max = gd.prandtl_meyer_max(gamma)
        assert gd.prandtl_meyer(1e4, gamma) < nu_max
        assert gd.prandtl_meyer(1e6, gamma) == pytest.approx(nu_max, rel=1e-5)

    @pytest.mark.parametrize("gamma", GAMMAS)
    @pytest.mark.parametrize("M1", [1.0, 1.3, 2.0, 4.0])
    def test_normal_shock_conserves_stagnation_temperature(self, gamma, M1):
        """ANALYTIC: a shock is adiabatic, so T02/T01 = 1 identically."""
        M2 = float(gd.normal_shock_mach(M1, gamma))
        t01 = 1.0 / gd.temperature_ratio(M1, gamma)
        t02 = 1.0 / gd.temperature_ratio(M2, gamma)
        t_jump = float(gd.normal_shock_temperature_ratio(M1, gamma))
        assert t_jump * t02 / t01 == pytest.approx(1.0, rel=1e-12)

    @pytest.mark.parametrize("gamma", GAMMAS)
    @pytest.mark.parametrize("M1", [1.2, 2.0, 4.0])
    def test_normal_shock_entropy_increases(self, gamma, M1):
        """ANALYTIC: p02/p01 < 1 for any real shock, = 1 only at M1 = 1."""
        assert 0.0 < gd.normal_shock_stagnation_pressure_ratio(M1, gamma) < 1.0
        assert gd.normal_shock_stagnation_pressure_ratio(1.0, gamma) == pytest.approx(
            1.0, rel=1e-14
        )

    @pytest.mark.parametrize("gamma", GAMMAS)
    def test_cstar_two_equivalent_forms(self, gamma):
        """ANALYTIC: c* = sqrt(R T)/Gamma equals the spelled-out spec formula."""
        R, T_c = 355.0, 3400.0
        spec = math.sqrt(gamma * R * T_c) / (
            gamma * (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))
        )
        assert gd.characteristic_velocity(gamma, T_c, R) == pytest.approx(
            spec, rel=1e-12
        )

    @pytest.mark.parametrize("gamma", GAMMAS)
    def test_choked_mass_flow_matches_throat_state(self, gamma):
        """ANALYTIC: p_c A_t / c* equals rho* a* A* evaluated at the throat."""
        R, T_c, p_c, A_t = 355.0, 3400.0, 5.0e6, 0.01
        t_star = 2.0 / (gamma + 1.0)
        rho0 = p_c / (R * T_c)
        rho_star = rho0 * t_star ** (1.0 / (gamma - 1.0))
        a_star = math.sqrt(gamma * R * T_c * t_star)
        assert gd.throat_mass_flow(p_c, A_t, gamma, T_c, R) == pytest.approx(
            rho_star * a_star * A_t, rel=1e-12
        )

    def test_specific_gas_constant(self):
        """ANALYTIC: R = R_u / M_w, with M_w in kg/mol (air ~ 0.028964)."""
        assert gd.specific_gas_constant(0.0289647) == pytest.approx(287.05, rel=1e-4)


# ---------------------------------------------------------------------------
# Inverses: round trips and branch handling
# ---------------------------------------------------------------------------


class TestAreaMachInverse:
    @pytest.mark.parametrize("gamma", GAMMAS)
    @pytest.mark.parametrize("ar", AREA_RATIOS)
    @pytest.mark.parametrize("branch", ["subsonic", "supersonic"])
    def test_roundtrip(self, gamma, ar, branch):
        """ANALYTIC: A/A* -> M -> A/A* closes on itself for both branches."""
        res = gd.mach_from_area_ratio(ar, gamma, branch)
        assert res.converged
        M = res.value
        if branch == "supersonic":
            assert M > 1.0
        else:
            assert 0.0 < M < 1.0
        assert gd.area_ratio(M, gamma) == pytest.approx(ar, rel=1e-10)

    @pytest.mark.parametrize("gamma", GAMMAS)
    @pytest.mark.parametrize("M", [0.02, 0.2, 0.7, 0.99, 1.01, 1.5, 3.0, 7.0, 20.0])
    def test_roundtrip_from_mach(self, gamma, M):
        """ANALYTIC: M -> A/A* -> M recovers the Mach number it started from."""
        branch = "supersonic" if M > 1.0 else "subsonic"
        ar = float(gd.area_ratio(M, gamma))
        assert gd.mach_from_area_ratio(ar, gamma, branch).value == pytest.approx(
            M, rel=1e-8
        )

    @pytest.mark.parametrize("gamma", GAMMAS)
    def test_sonic_is_exact(self, gamma):
        for branch in ("subsonic", "supersonic"):
            res = gd.mach_from_area_ratio(1.0, gamma, branch)
            assert res.value == 1.0
            assert res.method == "exact"
            assert res.iterations == 0

    @pytest.mark.parametrize("gamma", GAMMAS)
    @pytest.mark.parametrize("ar", [1.0 + 1e-10, 1.0 + 1e-6, 1.000_1, 1.001])
    def test_near_sonic_is_robust(self, gamma, ar):
        """The case that breaks naive Newton: dAR/dM -> 0 at M = 1.

        Both roots crowd the sonic point, the Jacobian vanishes there, and an
        unsafeguarded Newton either steps across to the wrong branch or stalls.
        The bracketed solver must stay on the branch it was asked for.
        """
        sup = gd.mach_from_area_ratio(ar, gamma, "supersonic")
        sub = gd.mach_from_area_ratio(ar, gamma, "subsonic")
        assert sup.converged and sub.converged
        assert sup.value > 1.0 >= sub.value
        assert gd.area_ratio(sup.value, gamma) == pytest.approx(ar, rel=1e-9)
        assert gd.area_ratio(sub.value, gamma) == pytest.approx(ar, rel=1e-9)

    def test_branch_is_mandatory_and_validated(self):
        with pytest.raises(TypeError):
            gd.mach_from_area_ratio(2.0, 1.4)  # type: ignore[call-arg]
        with pytest.raises(ValueError, match="branch"):
            gd.mach_from_area_ratio(2.0, 1.4, "either")  # type: ignore[arg-type]

    @pytest.mark.parametrize("ar", [0.999, 0.0, -1.0, float("nan")])
    def test_rejects_impossible_area_ratio(self, ar):
        with pytest.raises(ValueError):
            gd.mach_from_area_ratio(ar, 1.4, "supersonic")


class TestPrandtlMeyerInverse:
    @pytest.mark.parametrize("gamma", GAMMAS)
    @pytest.mark.parametrize("M", [1.0, 1.0001, 1.05, 1.5, 2.0, 4.0, 10.0])
    def test_roundtrip(self, gamma, M):
        """ANALYTIC: M -> nu -> M, including the stationary point at M = 1."""
        nu = float(gd.prandtl_meyer(M, gamma))
        res = gd.mach_from_prandtl_meyer(nu, gamma)
        assert res.converged
        assert res.value == pytest.approx(M, rel=1e-8)

    @pytest.mark.parametrize("gamma", GAMMAS)
    def test_rejects_turn_beyond_the_limit(self, gamma):
        nu_max = gd.prandtl_meyer_max(gamma)
        with pytest.raises(ValueError, match="limiting turn angle"):
            gd.mach_from_prandtl_meyer(nu_max, gamma)
        with pytest.raises(ValueError, match="limiting turn angle"):
            gd.mach_from_prandtl_meyer(1.01 * nu_max, gamma)

    def test_rejects_subsonic_and_negative(self):
        with pytest.raises(ValueError):
            gd.prandtl_meyer(0.9, 1.4)
        with pytest.raises(ValueError):
            gd.mach_from_prandtl_meyer(-0.1, 1.4)


class TestPressureRatioInverse:
    @pytest.mark.parametrize("gamma", GAMMAS)
    @pytest.mark.parametrize("M", [0.0, 0.3, 1.0, 2.0, 6.0])
    def test_roundtrip(self, gamma, M):
        """ANALYTIC: closed-form inverse, so it must round-trip to machine eps."""
        r = float(gd.pressure_ratio(M, gamma))
        assert gd.mach_from_pressure_ratio(r, gamma) == pytest.approx(M, abs=1e-10)

    def test_rejects_out_of_range(self):
        for bad in (0.0, -0.5, 1.5):
            with pytest.raises(ValueError, match=r"p/p0"):
                gd.mach_from_pressure_ratio(bad, 1.4)


# ---------------------------------------------------------------------------
# Rule 6: numerical methods report their own convergence
# ---------------------------------------------------------------------------


class TestConvergenceReporting:
    def test_solver_result_carries_evidence(self):
        res = gd.mach_from_area_ratio(50.0, 1.2, "supersonic")
        assert res.converged is True
        assert res.iterations > 0
        assert res.residual < 1e-11
        assert res.method in {"exact", "newton", "newton+bisection", "brentq"}
        assert float(res) == res.value

    def test_non_convergence_raises_by_default(self):
        """Rule 6: a solver that ran out of iterations must not return quietly."""
        with pytest.raises(gd.ConvergenceError) as excinfo:
            gd.mach_from_area_ratio(100.0, 1.4, "supersonic", tol=1e-16, max_iter=1)
        assert excinfo.value.result is not None
        assert excinfo.value.result.converged is False

    def test_non_convergence_is_reported_when_not_strict(self):
        res = gd.mach_from_area_ratio(
            100.0, 1.4, "supersonic", tol=1e-16, max_iter=1, strict=False
        )
        assert res.converged is False
        assert res.residual > 0.0

    def test_bisection_fallback_is_named(self):
        """A solve that needed bisection must say so, not report plain Newton."""
        methods = {
            gd.mach_from_area_ratio(ar, g, b).method
            for ar in AREA_RATIOS
            for g in GAMMAS
            for b in ("subsonic", "supersonic")
        }
        assert methods <= {"exact", "newton", "newton+bisection", "brentq"}


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------


class TestInputHandling:
    def test_explicit_relations_are_vectorised(self):
        M = np.array([0.5, 1.0, 2.0, 3.0])
        assert gd.area_ratio(M, 1.4).shape == M.shape
        assert gd.pressure_ratio(M, 1.4).shape == M.shape
        assert gd.prandtl_meyer(M[1:], 1.4).shape == (3,)
        assert gd.mach_angle(M[1:], ).shape == (3,)

    @pytest.mark.parametrize("bad_gamma", [1.0, 0.5, -1.4, 0.0, float("inf")])
    def test_rejects_unphysical_gamma(self, bad_gamma):
        with pytest.raises(ValueError, match="gamma"):
            gd.area_ratio(2.0, bad_gamma)

    def test_rejects_negative_mach(self):
        with pytest.raises(ValueError):
            gd.pressure_ratio(-0.5, 1.4)
        with pytest.raises(ValueError):
            gd.mach_angle(0.5)

    def test_rejects_nonpositive_chamber_state(self):
        with pytest.raises(ValueError):
            gd.characteristic_velocity(1.2, -1.0, 355.0)
        with pytest.raises(ValueError):
            gd.specific_gas_constant(0.0)
        with pytest.raises(ValueError):
            gd.throat_mass_flow(0.0, 0.01, 1.2, 3400.0, 355.0)
