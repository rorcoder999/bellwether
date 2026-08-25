"""Tests for the export layer.

The requirement from CLAUDE.md is that every contour leaves as a point cloud, a
spline definition, and an SU2-ready geometry with a matching .cfg.  "Leaves"
is not enough on its own -- an export that quietly drops the throat radius or
the gamma the contour was designed for produces a CFD case for a different
nozzle, and nothing downstream would notice.  So the point-cloud and spline
formats are tested by round-tripping them back into contour objects, and the
SU2 pair is tested for internal consistency: every marker the .cfg names must
be a physical group the .geo actually creates.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from core.contours.conical import conical_contour
from core.contours.rao import rao_contour
from core.export import cad
from core.export.points import (
    read_csv,
    read_spline,
    spline_of,
    write_csv,
    write_spline,
)
from core.export.su2 import (
    AXIS_MARKER,
    INLET_MARKER,
    OUTLET_MARKER,
    WALL_MARKER,
    write_su2_case,
)

GAMMA = 1.2
R_T = 0.05


@pytest.fixture
def cone():
    return conical_contour(
        throat_radius=R_T,
        area_ratio=25.0,
        half_angle=math.radians(15.0),
        gamma=GAMMA,
        n_points=200,
    )


@pytest.fixture
def bell():
    return rao_contour(
        throat_radius=R_T,
        area_ratio=25.0,
        theta_n=math.radians(30.0),
        theta_e=math.radians(9.0),
        gamma=GAMMA,
        n_points=200,
    )


class TestPointCloud:
    def test_round_trips_exactly(self, cone, tmp_path):
        """Written with repr(), so the floats must come back bit-identical."""
        path = write_csv(cone, tmp_path / "cone.csv")
        back = read_csv(path)
        assert np.array_equal(back.x, cone.x)
        assert np.array_equal(back.y, cone.y)
        assert back.throat_radius == cone.throat_radius
        assert back.gamma == cone.gamma
        assert back.name == cone.name

    def test_carries_the_design_metadata(self, bell, tmp_path):
        back = read_csv(write_csv(bell, tmp_path / "bell.csv"))
        assert back.metadata["family"] == "rao"
        assert float(back.metadata["theta_n_deg"]) == pytest.approx(30.0)

    def test_carries_the_flow_state_when_there_is_one(self, cone, tmp_path):
        from core.contours.base import Contour

        with_mach = Contour(
            x=cone.x,
            y=cone.y,
            throat_radius=cone.throat_radius,
            gamma=cone.gamma,
            name="withmach",
            mach=np.linspace(1.0, 4.0, len(cone)),
        )
        back = read_csv(write_csv(with_mach, tmp_path / "m.csv"))
        assert back.mach is not None
        assert np.array_equal(back.mach, with_mach.mach)

    def test_omits_the_mach_column_when_there_is_no_solution(self, cone, tmp_path):
        path = write_csv(cone, tmp_path / "cone.csv")
        header = [
            line
            for line in path.read_text(encoding="utf-8").splitlines()
            if not line.startswith("#")
        ][0]
        assert header == "x,y"
        assert read_csv(path).mach is None

    def test_units_are_stated_in_the_file(self, cone, tmp_path):
        text = write_csv(cone, tmp_path / "c.csv").read_text(encoding="utf-8")
        assert "units = m" in text

    def test_rejects_a_file_without_the_reference_radius(self, tmp_path):
        path = tmp_path / "bad.csv"
        path.write_text("# name = x\nx,y\n0.0,1.0\n1.0,2.0\n", encoding="utf-8")
        with pytest.raises(ValueError, match="throat_radius"):
            read_csv(path)


class TestSpline:
    def test_fit_is_tight_enough_to_be_the_geometry(self, bell, tmp_path):
        """An interpolating fit must reproduce the points it was given."""
        path = write_spline(bell, tmp_path / "bell.json")
        import json

        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["max_fit_error"] < 1e-9 * bell.throat_radius

    def test_round_trips_to_the_same_curve(self, bell, tmp_path):
        path = write_spline(bell, tmp_path / "b.json")
        back = read_spline(path, n_points=500)
        assert back.throat_radius == bell.throat_radius
        assert back.gamma == bell.gamma
        assert back.area_ratio == pytest.approx(bell.area_ratio, rel=1e-6)
        assert back.x[0] == pytest.approx(bell.x[0])
        assert back.x[-1] == pytest.approx(bell.x[-1])
        # Comparing the two curves pointwise means comparing two different
        # samplings, and the piecewise-linear reference is itself O(h^2) off
        # the curve near the throat -- so the 5e-4 R_t here is the reference's
        # error (measured: 1.2e-4 R_t), not the spline's.  The spline's own
        # fidelity is pinned by max_fit_error above, at 1e-9 R_t.
        y_ref = np.interp(back.x, bell.x, bell.y)
        assert np.max(np.abs(back.y - y_ref)) < 5e-4 * bell.throat_radius

    def test_the_spline_definition_survives_the_file(self, bell, tmp_path):
        """Exact round-trip of the definition itself, not of a sampling."""
        import json

        path = write_spline(bell, tmp_path / "b.json")
        payload = json.loads(path.read_text(encoding="utf-8"))
        knots, coeffs, degree = spline_of(bell)
        assert payload["degree"] == degree
        assert np.allclose(payload["knots"], knots, rtol=0, atol=0)
        assert np.allclose(payload["coefficients"], coeffs, rtol=0, atol=0)

    def test_records_the_degree_and_knots(self, cone, tmp_path):
        import json

        payload = json.loads(
            write_spline(cone, tmp_path / "c.json").read_text(encoding="utf-8")
        )
        assert payload["degree"] == 3
        assert len(payload["knots"]) > 4
        assert len(payload["coefficients"]) == len(payload["knots"])

    def test_rejects_a_foreign_file(self, tmp_path):
        path = tmp_path / "nope.json"
        path.write_text('{"format": "something-else"}', encoding="utf-8")
        with pytest.raises(ValueError, match="not a bellwether spline"):
            read_spline(path)

    def test_needs_enough_points_for_the_degree(self, cone):
        from core.contours.base import Contour

        stub = Contour(
            x=np.array([0.0, 1.0]),
            y=np.array([1.0, 2.0]),
            throat_radius=R_T,
            gamma=GAMMA,
        )
        with pytest.raises(ValueError, match="degree"):
            spline_of(stub)


class TestSU2Case:
    def test_writes_both_files_and_the_mesh_command(self, bell, tmp_path):
        case = write_su2_case(bell, tmp_path)
        geo, cfg = case.files()
        assert geo.exists() and cfg.exists()
        assert geo.suffix == ".geo" and cfg.suffix == ".cfg"
        assert "gmsh" in case.mesh_command
        assert geo.name in case.mesh_command

    def test_every_cfg_marker_exists_in_the_geo(self, bell, tmp_path):
        """The one failure mode that wastes a whole meshing cycle."""
        case = write_su2_case(bell, tmp_path)
        geo = case.geo.read_text(encoding="utf-8")
        cfg = case.cfg.read_text(encoding="utf-8")
        for marker in (WALL_MARKER, AXIS_MARKER, INLET_MARKER, OUTLET_MARKER):
            assert f'Physical Curve("{marker}")' in geo
            assert marker in cfg

    def test_cfg_points_at_the_mesh_the_geo_will_produce(self, bell, tmp_path):
        case = write_su2_case(bell, tmp_path, name="dualbell_base")
        cfg = case.cfg.read_text(encoding="utf-8")
        assert "MESH_FILENAME= dualbell_base.su2" in cfg
        assert "dualbell_base.su2" in case.mesh_command

    def test_cfg_carries_the_contour_gamma(self, bell, tmp_path):
        cfg = write_su2_case(bell, tmp_path).cfg.read_text(encoding="utf-8")
        assert f"GAMMA_VALUE= {GAMMA:.10g}" in cfg
        assert "AXISYMMETRIC= YES" in cfg

    def test_unknowable_fields_are_marked_todo_not_guessed(self, bell, tmp_path):
        """Rule 3's spirit applied to a CFD case.

        A config that runs with invented chamber conditions produces a
        converged answer to a question nobody asked, which is worse than one
        that refuses to run.
        """
        cfg = write_su2_case(bell, tmp_path).cfg.read_text(encoding="utf-8")
        for field in (
            "GAS_CONSTANT",
            "FREESTREAM_PRESSURE",
            "FREESTREAM_TEMPERATURE",
            "MARKER_INLET",
            "MARKER_OUTLET",
        ):
            line = [ln for ln in cfg.splitlines() if ln.startswith(field)][0]
            assert "TODO" in line

    def test_geo_contains_every_contour_point(self, cone, tmp_path):
        geo = write_su2_case(cone, tmp_path).geo.read_text(encoding="utf-8")
        assert geo.count("Point(") == len(cone) + 2  # + two axis points
        assert "Spline(1)" in geo

    def test_plenum_adds_an_upstream_duct(self, cone, tmp_path):
        plain = write_su2_case(cone, tmp_path / "a").geo.read_text(encoding="utf-8")
        with_plenum = write_su2_case(
            cone, tmp_path / "b", plenum_length=0.02
        ).geo.read_text(encoding="utf-8")
        assert with_plenum.count("Point(") == plain.count("Point(") + 1
        assert "Line(5)" in with_plenum

    def test_case_name_is_sanitised(self, bell, tmp_path):
        case = write_su2_case(bell, tmp_path, name="dual bell/v2")
        assert "/" not in case.geo.name
        assert " " not in case.geo.name


class TestCAD:
    def test_meridian_points(self, cone):
        pts = cad.contour_as_polyline_3d(cone)
        assert pts.shape == (len(cone), 3)
        assert np.allclose(pts[:, 2], 0.0)
        assert np.allclose(pts[:, 1], cone.y)

    def test_swept_points_lie_on_the_surface_of_revolution(self, cone):
        pts = cad.contour_as_polyline_3d(cone, n_angles=8)
        assert pts.shape == (8 * len(cone), 3)
        radii = np.hypot(pts[:, 1], pts[:, 2])
        assert np.allclose(radii, np.tile(cone.y, 8))

    def test_rejects_zero_angles(self, cone):
        with pytest.raises(ValueError, match="n_angles"):
            cad.contour_as_polyline_3d(cone, n_angles=0)

    def test_step_export_says_how_to_install_cadquery_when_missing(
        self, cone, tmp_path
    ):
        if cad.cadquery_available():
            path = cad.write_step(cone, tmp_path / "cone.step")
            assert path.exists() and path.stat().st_size > 0
        else:
            with pytest.raises(ImportError, match="pip install cadquery"):
                cad.write_step(cone, tmp_path / "cone.step")
