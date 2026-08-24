"""Tests for marching the characteristic mesh.

The unit processes are verified against exact source flow in
``test_unit_process.py``.  These tests check the layer above: that assembling
them into a mesh preserves that accuracy.  It is entirely possible -- and was
in fact the case on the first attempt -- for every unit process to be second
order and the assembled mesh to converge to the wrong answer, because the
marching *topology* was wrong.  Hence the emphasis here on convergence rate and
on mass conservation rather than on single-node accuracy.
"""

from __future__ import annotations

import math

import pytest

from core import gasdynamics as gd
from core.gasdynamics import ConvergenceError
from core.moc.kernel import (
    advance_line,
    march,
    mass_flux,
    prescribed_wall,
)
from core.moc.point import FlowPoint
from core.moc.wall import ConicalWall

G = 1.2
HALF = math.radians(5.0)


# ---------------------------------------------------------------------------
# exact source flow again, now as whole start lines
# ---------------------------------------------------------------------------


def mach_at(radius: float) -> float:
    return gd.mach_from_area_ratio(radius * radius, G, "supersonic").value


def source_node(radius: float, phi: float) -> FlowPoint:
    return FlowPoint.from_mach(
        radius * math.cos(phi), radius * math.sin(phi), phi, mach_at(radius), G
    )


def spherical_cap(radius: float, n: int) -> list[FlowPoint]:
    """A constant-radius cut: exact source flow, but NOT a characteristic."""
    return [source_node(radius, HALF * i / (n - 1)) for i in range(n)]


def cminus_start_line(x_axis: float, n: int, substeps: int = 20000):
    """An exact C- characteristic of source flow, axis-first.

    Traced from the axis backwards (up and upstream) along theta - mu, then
    resampled to even arc length by linear interpolation.
    """
    x, y = x_axis, 0.0
    path = [(x, y)]
    ds = x_axis / substeps
    for _ in range(substeps * 4):
        r = math.hypot(x, y)
        mu = math.asin(1.0 / mach_at(r))
        direction = math.atan2(y, x) - mu
        x -= ds * math.cos(direction)
        y -= ds * math.sin(direction)
        if math.atan2(y, x) >= HALF or x <= 0.05:
            break
        path.append((x, y))

    lengths = [0.0]
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        lengths.append(lengths[-1] + math.hypot(x1 - x0, y1 - y0))
    total = lengths[-1]
    nodes = []
    for i in range(n):
        target = total * i / (n - 1)
        k = 0
        while k + 1 < len(lengths) and lengths[k + 1] < target:
            k += 1
        if k + 1 < len(lengths) and lengths[k + 1] > lengths[k]:
            f = (target - lengths[k]) / (lengths[k + 1] - lengths[k])
        else:
            f = 0.0
        px = path[k][0] + f * (path[min(k + 1, len(path) - 1)][0] - path[k][0])
        py = path[k][1] + f * (path[min(k + 1, len(path) - 1)][1] - path[k][1])
        nodes.append(source_node(math.hypot(px, py), math.atan2(py, px)))
    return nodes


def worst_mach_error(mesh) -> float:
    return max(
        abs(p.mach - mach_at(math.hypot(p.x, p.y)))
        for line in mesh.lines
        for p in line
    )


CONE = ConicalWall(y0=0.0, half_angle=HALF)


def marched(start, x_end=2.2):
    return march(
        start,
        prescribed_wall(CONE),
        stop=lambda line: line[-1].x >= x_end,
        max_lines=6000,
    )


# ---------------------------------------------------------------------------


class TestMarchingReproducesSourceFlow:
    """A cone through the origin bounds an exact source flow, so a mesh
    marched inside it must stay on that solution."""

    def test_converges_at_second_order_from_a_characteristic_start_line(self):
        """The headline mesh-convergence result.

        Errors measured when this was written: 2.5e-4 at n = 20 falling to
        6.8e-6 at n = 160, a rate of about 3.4x per halving.  The assertion is
        deliberately looser than that (3x) so it tests the order rather than
        pinning the constant.
        """
        errors = []
        for n in (20, 40, 80):
            errors.append(worst_mach_error(marched(cminus_start_line(1.60, n))))
        assert errors[0] < 1e-3
        for coarse, fine in zip(errors, errors[1:]):
            assert coarse / fine > 3.0

    def test_conserves_mass(self):
        mesh = marched(cminus_start_line(1.60, 60))
        first = mass_flux(mesh.lines[0])
        last = mass_flux(mesh.exit_line)
        assert abs(last - first) / abs(first) < 2e-3

    def test_a_non_characteristic_start_line_does_not_converge(self):
        """Regression guard on the trap documented in InitialLine.

        A constant-radius start line leaves the first C- line with one
        enormous segment near the axis whose length is a fixed fraction of the
        radius, so its error does not shrink with the node count.  This test
        exists to fail loudly if anyone points the kernel back at
        ``SauerTransonic.initial_line`` and assumes refinement will save them.
        """
        errors = [worst_mach_error(marched(spherical_cap(1.373, n))) for n in (20, 80)]
        assert errors[0] > 1e-3
        assert errors[0] / errors[1] < 1.5  # refining 4x buys essentially nothing

    def test_the_start_line_choice_is_worth_two_orders_of_magnitude(self):
        good = worst_mach_error(marched(cminus_start_line(1.60, 80)))
        bad = worst_mach_error(marched(spherical_cap(1.373, 80)))
        assert bad / good > 100.0


class TestMeshStructure:
    def test_lines_are_ordered_axis_to_wall(self):
        mesh = marched(cminus_start_line(1.60, 25))
        for line in mesh.lines:
            assert line[0].y == 0.0
            assert line[0].theta == 0.0
            ys = [p.y for p in line]
            assert ys == sorted(ys)

    def test_node_count_is_preserved(self):
        mesh = marched(cminus_start_line(1.60, 25))
        assert all(len(line) == 25 for line in mesh.lines)
        assert mesh.n_points == 25

    def test_wall_nodes_lie_on_the_wall(self):
        mesh = marched(cminus_start_line(1.60, 25))
        # skip line 0: its wall node comes from the traced start line, which is
        # only on the wall to the accuracy of that trace, not by construction
        for node in mesh.wall_nodes[1:]:
            assert node.y == pytest.approx(CONE.y(node.x), rel=1e-9)
            assert node.theta == pytest.approx(CONE.half_angle, abs=1e-12)

    def test_the_mesh_marches_downstream(self):
        mesh = marched(cminus_start_line(1.60, 25))
        wall_x = [p.x for p in mesh.wall_nodes]
        assert wall_x == sorted(wall_x)

    def test_stats_report_convergence(self):
        mesh = marched(cminus_start_line(1.60, 25))
        assert mesh.stats.worst_residual <= 1e-11
        assert mesh.stats.nodes > 0
        assert 1 <= mesh.stats.worst_iterations <= 40

    def test_short_lines_are_rejected(self):
        with pytest.raises(ValueError, match="at least 3 nodes"):
            advance_line(cminus_start_line(1.60, 25)[:2], prescribed_wall(CONE))


class TestMassFlux:
    def test_matches_the_one_dimensional_value_on_a_spherical_cap(self):
        """A cap of source flow carries the mass its area ratio implies.

        Integrating rho (V.n) dA over the cap must equal the choked flow
        through the sonic sphere of unit radius scaled by the cap's solid
        angle, which is a closed form -- so this checks the integrator itself
        rather than the mesh.
        """
        radius = 1.6
        flux = mass_flux(spherical_cap(radius, 400))
        solid_angle_fraction = (1.0 - math.cos(HALF)) / 2.0
        rho_star = float(gd.density_ratio(1.0, G))
        a_star = math.sqrt(float(gd.temperature_ratio(1.0, G)))
        expected = rho_star * a_star * 4.0 * math.pi * solid_angle_fraction
        assert flux == pytest.approx(expected, rel=2e-4)

    def test_needs_two_nodes(self):
        with pytest.raises(ValueError, match="two nodes"):
            mass_flux([source_node(1.6, 0.0)])


class TestFailuresAreLoud:
    def test_a_coarse_mesh_raises_rather_than_limping_on(self):
        """Rule 6 at the mesh level: half a mesh is not a mesh.

        Six nodes cannot resolve this expansion; the march must say so rather
        than return the lines it managed.
        """
        with pytest.raises(ConvergenceError):
            march(
                spherical_cap(1.05, 6),
                prescribed_wall(ConicalWall(y0=0.0, half_angle=math.radians(25.0))),
                stop=lambda line: line[-1].x >= 40.0,
                max_lines=4000,
            )
