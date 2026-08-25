"""Tests for wall geometries, the mesh interpolator, and streamline tracing.

The acceptance test for the tracer is that tracing the streamline which starts
*on* the wall gives the wall back.  It is a strong test: it exercises the
interpolator on the one boundary where a scattered interpolant fails, and it
compares against a curve the mesh never used as an answer, only as a boundary
condition.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from core.moc.wall import (
    CircularArcWall,
    ConicalWall,
    Contour,
    MeshField,
    analyse_nozzle,
    trace_streamline,
)
from core.moc.point import FlowPoint

GAMMA = 1.2
R_T = 0.05

# A gentle throat: R_tc/R_t = 40 keeps Sauer's perturbation at 0.09, inside
# where a small-disturbance series means anything.  Tighter throats are refused
# by initial_characteristic on purpose -- see test_initial_line.py.
NOZZLE = dict(
    gamma=GAMMA,
    throat_radius=R_T,
    curvature_ratio=40.0,
    wall_angle=math.radians(12.0),
    n_points=30,
    x_end_over_rt=5.0,
)


@pytest.fixture(scope="module")
def field():
    return analyse_nozzle(**NOZZLE)


class TestWallGeometries:
    def test_arc_is_tangent_to_the_axis_at_the_throat(self):
        wall = CircularArcWall(throat_radius=R_T, radius=2.0 * R_T)
        assert wall.y(0.0) == pytest.approx(R_T, rel=1e-14)
        assert wall.angle(0.0) == pytest.approx(0.0, abs=1e-15)

    def test_arc_matches_the_circle(self):
        wall = CircularArcWall(throat_radius=R_T, radius=0.2)
        x = 0.05
        assert wall.y(x) == pytest.approx(
            R_T + 0.2 - math.sqrt(0.2**2 - x**2), rel=1e-14
        )
        assert wall.angle(x) == pytest.approx(math.asin(x / 0.2), rel=1e-14)

    def test_to_angle_stops_turning_at_the_requested_angle(self):
        angle = math.radians(20.0)
        wall = CircularArcWall.to_angle(R_T, 0.2, angle)
        assert wall.angle(wall.x_end) == pytest.approx(angle, rel=1e-12)
        # and continues straight beyond it
        assert wall.angle(wall.x_end * 3.0) == pytest.approx(angle, rel=1e-12)
        far = wall.x_end + 0.1
        expected = wall.y(wall.x_end) + 0.1 * math.tan(angle)
        assert wall.y(far) == pytest.approx(expected, rel=1e-12)

    def test_tangent_continuation_is_smooth(self):
        """No kink where the arc hands over to the straight section."""
        wall = CircularArcWall.to_angle(R_T, 0.2, math.radians(20.0))
        h = 1e-7
        before = (wall.y(wall.x_end) - wall.y(wall.x_end - h)) / h
        after = (wall.y(wall.x_end + h) - wall.y(wall.x_end)) / h
        assert before == pytest.approx(after, rel=1e-5)

    def test_rejects_unphysical_geometry(self):
        for kwargs in (
            {"throat_radius": 0.0, "radius": 0.2},
            {"throat_radius": R_T, "radius": -0.2},
            {"throat_radius": R_T, "radius": 0.2, "x_end": 0.5},
        ):
            with pytest.raises(ValueError):
                CircularArcWall(**kwargs)
        with pytest.raises(ValueError, match="turn angle"):
            CircularArcWall.to_angle(R_T, 0.2, math.radians(95.0))

    def test_cone(self):
        wall = ConicalWall(y0=R_T, half_angle=math.radians(15.0))
        assert wall.y(0.0) == R_T
        assert wall.y(1.0) == pytest.approx(R_T + math.tan(math.radians(15.0)))
        assert wall.angle(123.0) == math.radians(15.0)


class TestContour:
    def _contour(self):
        nodes = [
            FlowPoint.from_mach(x, R_T * (1.0 + x), 0.1, 2.0, GAMMA)
            for x in np.linspace(0.0, 1.0, 11)
        ]
        return Contour.from_nodes(nodes, R_T)

    def test_area_ratio_and_length(self):
        c = self._contour()
        assert c.area_ratio == pytest.approx(4.0, rel=1e-12)
        assert c.length == pytest.approx(1.0, rel=1e-12)
        assert len(c) == 11

    def test_resample_preserves_the_endpoints(self):
        c = self._contour().resample(57)
        assert len(c) == 57
        assert c.x[0] == pytest.approx(0.0)
        assert c.x[-1] == pytest.approx(1.0)
        assert c.y[-1] == pytest.approx(2.0 * R_T)


class TestMeshField:
    def test_reproduces_the_nodes_it_was_built_from(self, field):
        """Interpolation must be exact at the nodes, boundaries included."""
        for line in field.mesh.lines[::7]:
            for node in (line[0], line[len(line) // 2], line[-1]):
                theta, mach = MeshField(field.mesh).at(node.x, node.y)
                assert theta == pytest.approx(node.theta, abs=1e-9)
                assert mach == pytest.approx(node.mach, rel=1e-9)

    def test_clamps_outside_the_mesh_instead_of_extrapolating(self, field):
        f = MeshField(field.mesh)
        wall_node = field.mesh.wall_nodes[len(field.mesh.wall_nodes) // 2]
        inside = f.at(wall_node.x, wall_node.y)
        above = f.at(wall_node.x, wall_node.y * 5.0)
        assert above == pytest.approx(inside, abs=1e-9)

    def test_is_monotone_along_the_axis(self, field):
        """The flow accelerates downstream; the interpolant must show it."""
        f = MeshField(field.mesh)
        xs = np.linspace(
            field.mesh.lines[2][0].x, field.mesh.lines[-2][0].x, 25
        )
        machs = [f.at(float(x), 0.0)[1] for x in xs]
        assert machs == sorted(machs)


class TestStreamlineTracing:
    def test_the_wall_streamline_reproduces_the_wall(self, field):
        """The acceptance test.

        The wall entered the calculation only as a boundary condition; the
        traced streamline is an independent reconstruction of it from the
        interpolated flow angles.  Agreement to ~5e-4 of the throat radius is
        the mesh's own truncation error showing through.
        """
        path = field.streamline(1.0, n_steps=400)
        drift = max(abs(y - field.wall.y(x)) for x, y in path)
        assert drift / R_T < 2e-3

    def test_interior_streamlines_stay_inside(self, field):
        for fraction in (0.25, 0.5, 0.75):
            path = field.streamline(fraction, n_steps=300)
            for x, y in path:
                assert 0.0 <= y <= field.wall.y(x) + 1e-9

    def test_streamlines_do_not_cross(self, field):
        """Two streamlines of the same field can never meet."""
        lower = field.streamline(0.4, n_steps=200)
        upper = field.streamline(0.7, n_steps=200)
        assert np.all(upper[:, 1] > lower[:, 1])

    def test_refining_the_step_changes_little(self, field):
        coarse = field.streamline(0.6, n_steps=100)
        fine = field.streamline(0.6, n_steps=800)
        assert abs(coarse[-1, 1] - fine[-1, 1]) / R_T < 1e-3

    def test_rejects_a_start_past_the_end(self, field):
        x_end = max(p.x for p in field.mesh.wall_nodes)
        with pytest.raises(ValueError, match="nothing to trace"):
            trace_streamline(field.mesh, (x_end + 1.0, 0.0))


class TestNozzleField:
    def test_conserves_mass(self, field):
        assert field.mass_conservation_error() < 1e-3

    def test_reports_how_far_the_transonic_series_was_stretched(self, field):
        validity = field.start_line_validity()
        assert validity["max_perturbation"] < 0.15
        assert validity["curvature_ratio"] == 40.0
        assert validity["axis_mach"] > 1.0

    def test_wall_contour_carries_the_flow_state(self, field):
        contour = field.wall_contour()
        assert contour.area_ratio > 1.0
        assert np.all(np.diff(contour.x) > 0)
        assert np.all(np.diff(contour.mach) > 0)  # monotone expansion
        # R_tc/R_t = 40 makes a very long arc -- it is still turning when the
        # mesh reaches its stop station, so the wall angle here is the arc's
        # angle at the last node, not the 12 deg it would eventually reach.
        # Contour.wall_angle differentiates the exported curve rather than
        # trusting the flow angle stored on the node, so it carries the
        # one-sided difference error at the last point -- which is the number a
        # mesher would see, and so the one worth checking.
        assert contour.max_wall_angle == pytest.approx(
            field.wall.angle(float(contour.x[-1])), rel=0.02
        )
        assert contour.max_wall_angle < math.radians(12.0)

    def test_the_constant_x_start_line_is_still_reachable_but_worse(self):
        """Kept only so the difference stays measurable."""
        good = analyse_nozzle(**NOZZLE)
        bad = analyse_nozzle(**NOZZLE, start_line="constant_x")
        assert bad.mass_conservation_error() > 10.0 * good.mass_conservation_error()

    def test_rejects_an_unknown_start_line(self):
        with pytest.raises(ValueError, match="start_line"):
            analyse_nozzle(**NOZZLE, start_line="sonic")
