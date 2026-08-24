"""Tests for the three axisymmetric MOC unit processes.

These are the tests CLAUDE.md rule 7 is about.  A wrong unit process produces a
contour that looks entirely reasonable on a plot, and nothing downstream will
ever tell you.  Three independent things are checked here:

PLANAR LIMIT
    With delta = 0 the source term vanishes identically and nu -/+ theta must be
    conserved to solver tolerance.  With delta = 1 and the nodes pushed far from
    the axis, the same invariants must drift as O(1/y).  The first proves the
    planar algebra; the second proves the axisymmetric term is present, scales
    correctly, and is not accidentally zero.

SOURCE FLOW
    Spherical source flow is an exact solution of the axisymmetric equations,
    so the unit processes must reproduce it -- and must converge to it at
    second order as the spacing is refined.  This is the test that pins the
    axisymmetric term's *coefficient and sign*, which the planar limit cannot
    see.  A planar-only implementation passes every planar test in this file
    and fails these.

HAND-WORKED CASES
    Planar cases whose answers follow from the Riemann invariants alone, with
    the arithmetic written out in the docstring so it can be checked with a
    calculator and NACA 1135.
"""

from __future__ import annotations

import math

import pytest

from core import gasdynamics as gd
from core.gasdynamics import ConvergenceError
from core.moc.point import FlowPoint
from core.moc.unit_process import (
    axis_point,
    compatibility_residual,
    interior_point,
    wall_point,
    wall_point_cancelling,
)

GAMMA = 1.4


def pt(x, y, theta_deg, mach, gamma=GAMMA):
    return FlowPoint.from_mach(x, y, math.radians(theta_deg), mach, gamma)


# ---------------------------------------------------------------------------
# exact spherical source flow, used as the axisymmetric reference solution
# ---------------------------------------------------------------------------


class SourceFlow:
    """Exact spherical source flow: radial streamlines, M a function of R only.

    Mass conservation through a spherical cap gives A/A* = (R/R*)^2, so the
    whole field follows from the area-Mach relation.  It satisfies the
    axisymmetric compatibility equations exactly -- along a C- segment,
    dtheta = -sin(mu) dxi/R and dnu = 2 sin(mu) dxi/R, so
    d(nu + theta) = sin(mu) dxi/R = sin(mu) sin(theta) dxi/y since y = R sin(theta).
    """

    def __init__(self, gamma=GAMMA, r_sonic=1.0):
        self.gamma = gamma
        self.r_sonic = r_sonic

    def mach(self, radius: float) -> float:
        ar = (radius / self.r_sonic) ** 2
        return gd.mach_from_area_ratio(ar, self.gamma, "supersonic").value

    def at(self, radius: float, phi: float) -> FlowPoint:
        return FlowPoint.from_mach(
            radius * math.cos(phi),
            radius * math.sin(phi),
            phi,
            self.mach(radius),
            self.gamma,
        )

    def exact_at_xy(self, x: float, y: float) -> tuple[float, float]:
        """(theta, nu) [rad] of the exact field at a point."""
        radius = math.hypot(x, y)
        return math.atan2(y, x), float(gd.prandtl_meyer(self.mach(radius), self.gamma))


class StraightWall:
    """A straight wall, y = y0 + x tan(angle)."""

    def __init__(self, angle: float, y0: float = 0.0):
        self.half_angle = angle
        self.y0 = y0

    def y(self, x: float) -> float:
        return self.y0 + x * math.tan(self.half_angle)

    def angle(self, x: float) -> float:
        return self.half_angle


def ConeWall(half_angle: float) -> StraightWall:
    """A cone through the origin -- exactly a streamline of source flow."""
    return StraightWall(half_angle, y0=0.0)


# ---------------------------------------------------------------------------
# 1. the planar limit -- the single most important test in the suite
# ---------------------------------------------------------------------------


class TestPlanarLimit:
    """delta = 0 must recover nu -/+ theta = const exactly."""

    @pytest.mark.parametrize(
        "a,b",
        [
            (pt(0.0, 0.0, 0.0, 2.0), pt(0.0, 1.0, 0.0, 2.0)),
            (pt(0.0, 0.0, 0.0, 2.0), pt(0.0, 1.0, 10.0, 2.5)),
            (pt(0.0, 0.2, -5.0, 1.6), pt(0.1, 1.4, 12.0, 3.0)),
            (pt(0.0, 5.0, 3.0, 4.0), pt(0.0, 6.0, 8.0, 3.5)),
        ],
    )
    def test_interior_point_conserves_both_invariants(self, a, b):
        """PLANAR LIMIT: j+ = nu - theta on C+, j- = nu + theta on C-."""
        res = interior_point(a, b, axisymmetric=False)
        assert res.converged
        assert res.point.j_plus == pytest.approx(a.j_plus, abs=1e-12)
        assert res.point.j_minus == pytest.approx(b.j_minus, abs=1e-12)
        assert compatibility_residual(
            a, res.point, "+", axisymmetric=False
        ) == pytest.approx(0.0, abs=1e-12)
        assert compatibility_residual(
            b, res.point, "-", axisymmetric=False
        ) == pytest.approx(0.0, abs=1e-12)

    def test_axis_point_conserves_the_minus_invariant(self):
        """PLANAR LIMIT: on the axis theta = 0, so nu4 = (nu + theta) upstream."""
        b = pt(0.0, 1.0, 8.0, 2.2)
        res = axis_point(b, axisymmetric=False)
        assert res.converged
        assert res.point.theta == 0.0
        assert res.point.nu == pytest.approx(b.j_minus, abs=1e-12)

    def test_wall_point_conserves_the_plus_invariant(self):
        """PLANAR LIMIT: nu4 = j+ + theta_wall."""
        a = pt(0.0, 0.5, 0.0, 2.0)
        wall = StraightWall(math.radians(12.0), y0=1.0)
        res = wall_point(a, wall, axisymmetric=False)
        assert res.converged
        assert res.point.theta == pytest.approx(math.radians(12.0), abs=1e-14)
        assert res.point.j_plus == pytest.approx(a.j_plus, abs=1e-12)

    def test_cancelling_wall_reduces_to_the_simple_wave_construction(self):
        """PLANAR LIMIT: theta4 = theta3 forces nu4 = nu3 when delta = 0.

        This is the textbook minimum-length-nozzle wall point.  That the
        axisymmetric closure collapses onto it exactly is the evidence that the
        closure is a generalisation and not a different scheme.
        """
        a = pt(1.0, 0.4, 9.0, 2.3)
        prev = pt(0.6, 0.55, 14.0, 2.1)
        res = wall_point_cancelling(a, prev, axisymmetric=False)
        assert res.converged
        assert res.point.theta == pytest.approx(a.theta, abs=1e-14)
        assert res.point.nu == pytest.approx(a.nu, abs=1e-12)
        assert res.point.mach == pytest.approx(a.mach, rel=1e-10)

    @pytest.mark.parametrize("scale", [1e2, 1e3, 1e4, 1e5])
    def test_axisymmetric_drift_vanishes_at_large_radius(self, scale):
        """PLANAR LIMIT, the other half: delta = 1 at large y must tend to it.

        Pushing the same nodes to y ~ scale leaves the geometry similar but
        divides the source term by scale, so the invariant drift must fall like
        1/scale.  A term that is present but with the wrong power of y, or that
        has been silently dropped, fails this even though it passes every
        delta = 0 test above.
        """
        a = pt(0.0, scale, 0.0, 2.0)
        b = pt(0.0, scale + 1.0, 10.0, 2.5)
        res = interior_point(a, b, axisymmetric=True)
        drift = abs(res.point.j_plus - a.j_plus)
        planar = interior_point(a, b, axisymmetric=False).point
        assert 0.0 < drift < 1.0 / scale
        # and the axisymmetric answer collapses onto the planar one
        assert res.point.nu == pytest.approx(planar.nu, abs=2.0 / scale)

    def test_axisymmetric_drift_rate_is_first_order_in_one_over_y(self):
        """The drift ratio between successive decades must be ~10."""
        drifts = []
        for scale in (1e2, 1e3, 1e4):
            a = pt(0.0, scale, 0.0, 2.0)
            b = pt(0.0, scale + 1.0, 10.0, 2.5)
            res = interior_point(a, b, axisymmetric=True)
            drifts.append(abs(res.point.j_plus - a.j_plus))
        for lo, hi in zip(drifts, drifts[1:]):
            assert lo / hi == pytest.approx(10.0, rel=0.1)

    def test_planar_and_axisymmetric_actually_differ(self):
        """Guard against delta being ignored: the two must not agree."""
        a = pt(0.0, 0.1, 0.0, 2.0)
        b = pt(0.0, 0.35, 10.0, 2.5)
        planar = interior_point(a, b, axisymmetric=False).point
        axi = interior_point(a, b, axisymmetric=True).point
        assert abs(planar.nu - axi.nu) > 1e-3
        assert abs(planar.theta - axi.theta) > 1e-3


# ---------------------------------------------------------------------------
# 2. spherical source flow -- pins the axisymmetric term
# ---------------------------------------------------------------------------


class TestSourceFlow:
    """The exact axisymmetric solution the unit processes must reproduce."""

    @pytest.mark.parametrize("family", ["+", "-"])
    def test_the_reference_solution_satisfies_the_compatibility_relations(
        self, family
    ):
        """Before testing the code against source flow, test source flow.

        This is the load-bearing test of the whole derivation.  It checks the
        *differential* statement

            d(nu -/+ theta)/dxi = sin(mu) sin(theta) / y

        on an exact axisymmetric solution, by central-differencing the exact
        field along the exact characteristic direction.  Central differencing
        matters: a one-sided difference along the direction at p also picks up
        the O(h^2) difference between the chord and the curved characteristic,
        which would swamp the quantity being tested.

        Passing this for **both** families is what pins down the three things
        the planar limit cannot see: that the source term is present, that its
        coefficient is sin(mu) sin(theta)/y and not some other grouping, and
        that j+ = nu - theta goes with C+ rather than the other way round.
        """
        sf = SourceFlow()
        p = sf.at(2.0, 0.30)
        h = 1e-4
        sign = 1.0 if family == "+" else -1.0
        alpha = p.alpha_plus if family == "+" else p.alpha_minus

        def j_at(step):
            x = p.x + step * math.cos(alpha)
            y = p.y + step * math.sin(alpha)
            theta, nu = sf.exact_at_xy(x, y)
            return nu - sign * theta

        derivative = (j_at(0.5 * h) - j_at(-0.5 * h)) / h
        expected = math.sin(p.mu) * math.sin(p.theta) / p.y
        assert derivative == pytest.approx(expected, rel=1e-6)

    @pytest.mark.parametrize("process", ["interior", "axis", "wall"])
    def test_second_order_convergence_to_the_exact_solution(self, process):
        """SOURCE FLOW: error must fall by ~4 when the spacing is halved.

        A first-order scheme, or a correctly-shaped source term with the wrong
        coefficient, gives a ratio near 2 or a plateau instead.
        """
        sf = SourceFlow()
        errors = []
        for h in (0.08, 0.04, 0.02, 0.01):
            if process == "interior":
                a = sf.at(2.0, 0.40)
                b = sf.at(2.0, 0.40 + h)
                node = interior_point(a, b).point
            elif process == "axis":
                a = sf.at(2.0, h)
                node = axis_point(a).point
            else:
                half_angle = 0.40
                a = sf.at(2.0, half_angle - h)
                node = wall_point(a, ConeWall(half_angle)).point
            theta_exact, nu_exact = sf.exact_at_xy(node.x, node.y)
            errors.append(abs(node.nu - nu_exact) + abs(node.theta - theta_exact))

        for coarse, fine in zip(errors, errors[1:]):
            if fine < 1e-14:  # already at round-off; rate is unmeasurable
                continue
            assert coarse / fine > 3.0

    def test_interior_point_reproduces_source_flow_closely(self):
        """SOURCE FLOW: absolute accuracy at a realistic mesh spacing."""
        sf = SourceFlow()
        a = sf.at(2.0, 0.40)
        b = sf.at(2.0, 0.42)
        node = interior_point(a, b).point
        theta_exact, nu_exact = sf.exact_at_xy(node.x, node.y)
        # measured truncation error at this 0.02 rad spacing is ~1.6e-6 rad
        assert node.theta == pytest.approx(theta_exact, abs=5e-6)
        assert node.nu == pytest.approx(nu_exact, abs=5e-6)

    def test_axis_point_reproduces_source_flow(self):
        """SOURCE FLOW near the axis, where the source term is 0/0.

        The mean-state evaluation has to stay finite here; averaging the
        endpoint coefficients would divide by zero on the axis node.
        """
        sf = SourceFlow()
        a = sf.at(2.0, 0.005)
        node = axis_point(a).point
        _, nu_exact = sf.exact_at_xy(node.x, 0.0)
        # the axis segment spans the whole radius down to y = 0, so it is the
        # longest step in the mesh and carries the largest truncation error of
        # the three processes: ~3.5e-5 rad here, falling as phi^2
        assert node.nu == pytest.approx(nu_exact, abs=1e-4)
        assert node.theta == 0.0

    def test_wall_point_on_a_cone_reproduces_source_flow(self):
        """SOURCE FLOW: a cone through the origin is one of its streamlines."""
        sf = SourceFlow()
        half_angle = 0.35
        a = sf.at(2.0, half_angle - 0.02)
        node = wall_point(a, ConeWall(half_angle)).point
        theta_exact, nu_exact = sf.exact_at_xy(node.x, node.y)
        assert node.theta == pytest.approx(theta_exact, abs=1e-12)
        # the C+ leg to the wall is the longest of the three processes' steps
        # at a given nodal spacing; measured error here is 1.5e-5 rad, falling
        # by a factor of ~8 per halving
        assert node.nu == pytest.approx(nu_exact, abs=5e-5)

    def test_a_planar_implementation_would_fail_this(self):
        """The discriminating test: delta = 0 cannot reproduce source flow.

        Stated as a test so that anyone who "simplifies" the unit processes to
        the planar invariants sees this fail immediately rather than shipping a
        plausible contour.
        """
        sf = SourceFlow()
        a = sf.at(2.0, 0.40)
        b = sf.at(2.0, 0.44)
        planar = interior_point(a, b, axisymmetric=False).point
        axi = interior_point(a, b, axisymmetric=True).point
        _, nu_exact = sf.exact_at_xy(axi.x, axi.y)
        assert abs(axi.nu - nu_exact) < 1e-6
        assert abs(planar.nu - nu_exact) > 1e-4


# ---------------------------------------------------------------------------
# 3. hand-worked cases
# ---------------------------------------------------------------------------


class TestHandWorked:
    """Planar cases checkable with a calculator and NACA 1135."""

    def test_interior_point_uniform_flow(self):
        """Two identical M = 2 nodes 1 m apart, both at theta = 0, planar.

        Hand working
        ------------
        nu(2.0) = 26.3798 deg, mu(2.0) = 30 deg exactly (sin mu = 1/2).
        j+ = nu - theta = 26.3798 deg from the lower node.
        j- = nu + theta = 26.3798 deg from the upper node.
        nu4 = (j+ + j-)/2 = 26.3798 deg  ->  M4 = 2 exactly.
        theta4 = (j- - j+)/2 = 0.
        The state is unchanged, so the characteristic directions are +30 and
        -30 deg; by symmetry the crossing is at y = 0.5 m and
        x = 0.5 / tan(30 deg) = 0.8660254 m.
        """
        a = pt(0.0, 0.0, 0.0, 2.0)
        b = pt(0.0, 1.0, 0.0, 2.0)
        node = interior_point(a, b, axisymmetric=False).point
        assert node.theta == pytest.approx(0.0, abs=1e-14)
        assert node.mach == pytest.approx(2.0, rel=1e-12)
        assert node.y == pytest.approx(0.5, rel=1e-12)
        assert node.x == pytest.approx(0.5 / math.tan(math.radians(30.0)), rel=1e-12)

    def test_interior_point_dissimilar_nodes(self):
        """M = 2.0 at theta = 0 below, M = 2.5 at theta = 10 deg above, planar.

        Hand working
        ------------
        nu(2.0) = 26.3798 deg,  nu(2.5) = 39.1236 deg   [NACA 1135]
        j+ = 26.3798 - 0      = 26.3798 deg
        j- = 39.1236 + 10     = 49.1236 deg
        nu4    = (49.1236 + 26.3798)/2 = 37.7517 deg
        theta4 = (49.1236 - 26.3798)/2 = 11.3719 deg

        In planar flow this is exact and independent of the geometry, which is
        what makes it hand-checkable: the invariants do not care where the
        nodes are.  M4 then follows from inverting nu, and the test checks the
        inversion round-trips rather than asserting a Mach number that cannot
        be worked out by hand.
        """
        a = pt(0.0, 0.0, 0.0, 2.0)
        b = pt(0.0, 1.0, 10.0, 2.5)
        node = interior_point(a, b, axisymmetric=False).point
        assert math.degrees(node.nu) == pytest.approx(37.7517, abs=5e-4)
        assert math.degrees(node.theta) == pytest.approx(11.3719, abs=5e-4)
        assert float(gd.prandtl_meyer(node.mach, GAMMA)) == pytest.approx(
            node.nu, abs=1e-12
        )
        # and it does lie on both rays, at the corrector's averaged directions
        alpha_p = 0.5 * (a.alpha_plus + node.alpha_plus)
        alpha_m = 0.5 * (b.alpha_minus + node.alpha_minus)
        assert node.y - a.y == pytest.approx(
            (node.x - a.x) * math.tan(alpha_p), rel=1e-9
        )
        assert node.y - b.y == pytest.approx(
            (node.x - b.x) * math.tan(alpha_m), rel=1e-9
        )

    def test_axis_point_hand_worked(self):
        """M = 2.2 at theta = 8 deg, y = 1 m, planar.

        Hand working
        ------------
        nu(2.2) = 31.7325 deg  [NACA 1135],  mu = asin(1/2.2) = 27.0357 deg
        j- = nu + theta = 39.7325 deg = nu4, since theta4 = 0 on the axis.
        The C- leaves at theta - mu = -19.0357 deg and the corrector averages
        that with the axis node's own direction, -mu4.
        """
        b = pt(0.0, 1.0, 8.0, 2.2)
        node = axis_point(b, axisymmetric=False).point
        assert math.degrees(node.nu) == pytest.approx(39.7325, abs=5e-4)
        assert node.theta == 0.0
        assert node.y == 0.0
        alpha_m = 0.5 * (b.alpha_minus + node.alpha_minus)
        assert node.x == pytest.approx(b.x - b.y / math.tan(alpha_m), rel=1e-9)

    def test_wall_point_hand_worked(self):
        """M = 2 at theta = 0 meeting a 12 deg cone, planar.

        Hand working
        ------------
        j+ = nu - theta = 26.3798 deg is carried to the wall, where the wall
        sets theta4 = 12 deg, so nu4 = 26.3798 + 12 = 38.3798 deg.
        The wall turning away from the flow expands it -- nu goes up, not down.
        Getting the C+/C- pairing backwards would compress here instead, which
        is why this case is in the suite.
        """
        a = pt(0.0, 0.5, 0.0, 2.0)
        node = wall_point(
            a, StraightWall(math.radians(12.0), y0=1.0), axisymmetric=False
        ).point
        assert math.degrees(node.nu) == pytest.approx(38.3798, abs=5e-4)
        assert node.mach > 2.0  # expansion, not compression

    def test_wall_turning_towards_the_axis_compresses(self):
        """The mirror of the case above: theta down means nu down."""
        a = pt(0.0, 0.5, 10.0, 2.0)
        node = wall_point(
            a, StraightWall(math.radians(4.0), y0=1.0), axisymmetric=False
        ).point
        assert node.mach < 2.0


# ---------------------------------------------------------------------------
# 4. convergence reporting and guards (rule 6)
# ---------------------------------------------------------------------------


class TestConvergenceReporting:
    def test_results_carry_iteration_evidence(self):
        res = interior_point(pt(0.0, 0.1, 0.0, 2.0), pt(0.0, 0.4, 10.0, 2.5))
        assert res.converged
        assert 1 <= res.iterations <= 40
        assert res.residual <= 1e-11

    def test_non_convergence_raises(self):
        with pytest.raises(ConvergenceError, match="interior_point"):
            interior_point(
                pt(0.0, 0.1, 0.0, 2.0),
                pt(0.0, 0.4, 10.0, 2.5),
                tol=1e-16,
                max_iter=1,
            )

    def test_non_convergence_can_be_inspected(self):
        res = interior_point(
            pt(0.0, 0.1, 0.0, 2.0),
            pt(0.0, 0.4, 10.0, 2.5),
            tol=1e-16,
            max_iter=1,
            strict=False,
        )
        assert res.converged is False
        assert res.residual > 0.0

    def test_axis_and_wall_processes_report_too(self):
        assert axis_point(pt(0.0, 0.3, 6.0, 2.0)).iterations >= 1
        assert (
            wall_point(
                pt(0.0, 0.3, 0.0, 2.0), StraightWall(math.radians(10.0), y0=1.0)
            ).residual
            <= 1e-11
        )


class TestGuards:
    def test_rejects_mixed_gamma(self):
        with pytest.raises(ValueError, match="gamma"):
            interior_point(pt(0.0, 0.1, 0.0, 2.0), pt(0.0, 0.4, 5.0, 2.0, gamma=1.2))

    def test_axis_process_needs_an_off_axis_parent(self):
        with pytest.raises(ValueError, match="off the axis"):
            axis_point(pt(0.0, 0.0, 0.0, 2.0))

    def test_axis_process_rejects_a_characteristic_running_outward(self):
        """theta - mu > 0 means the C- never reaches the axis.

        Needs theta > mu, so a strongly turned high-Mach node: at M = 4,
        mu = 14.48 deg, and a flow angle of 30 deg sends the C- outward.
        """
        with pytest.raises(ConvergenceError, match="runs away from the axis"):
            axis_point(pt(0.0, 1.0, 30.0, 4.0))

    def test_wall_process_rejects_a_parent_outside_the_wall(self):
        with pytest.raises(ValueError, match="outside the wall"):
            wall_point(pt(1.0, 0.9, 0.0, 2.0), StraightWall(math.radians(5.0), y0=0.2))

    def test_rejects_parallel_characteristics(self):
        """A C+ and a C- pointing the same way have no intersection.

        Constructed exactly: with equal Mach numbers, theta_b = theta_a + 2 mu
        makes theta_b - mu_b identical to theta_a + mu_a.
        """
        a = pt(0.0, 0.1, 0.0, 20.0)
        b = FlowPoint.from_mach(0.0, 0.4, a.theta + 2.0 * a.mu, a.mach, GAMMA)
        assert b.alpha_minus == pytest.approx(a.alpha_plus, abs=1e-15)
        with pytest.raises(ConvergenceError, match="parallel"):
            interior_point(a, b)

    def test_compatibility_residual_validates_family(self):
        with pytest.raises(ValueError, match="family"):
            compatibility_residual(pt(0, 0.1, 0, 2), pt(1, 0.2, 0, 2), "plus")
