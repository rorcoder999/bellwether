"""Tests for dual-bell geometry and the extension families.

The spec's checklist for this phase is: continuity at the inflection, the
pressure-family property actually holding along the extension wall, and area
ratios coming out as specified.  All three are here, plus the two that this
construction turned out to need:

* a **domain-of-dependence margin**.  The bottom of the extension mesh is
  prescribed from source flow rather than solved, so the one thing that must be
  proved is that it cannot have reached the wall.  That is countable exactly --
  influence travels one node index per line -- so it is checked as an identity
  rather than estimated.
* **convergence in the node count**, because a designed contour that only
  agrees with itself at one resolution is not a contour.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from core import gasdynamics as gd
from core.contours.dualbell import (
    EXTENSION_FAMILIES,
    SourceFlow,
    dual_bell,
    extension_nu_law,
    source_flow_start_line,
    sweep,
)
from core.contours.rao import rao_contour

GAMMA = 1.2
R_T = 0.05


@pytest.fixture(scope="module")
def base():
    return rao_contour(
        throat_radius=R_T,
        area_ratio=60.0,
        theta_n=math.radians(33.0),
        theta_e=math.radians(7.0),
        gamma=GAMMA,
        percent_length=0.8,
        n_points=400,
    )


@pytest.fixture(scope="module")
def bell(base):
    return dual_bell(
        base=base,
        inflection_area_ratio=20.0,
        exit_area_ratio=45.0,
        inflection_angle_jump=math.radians(6.0),
        family="CP",
        n_points=60,
    )


class TestGeometry:
    def test_area_ratios_are_exact(self, bell):
        assert bell.base.area_ratio == pytest.approx(20.0, rel=1e-12)
        assert bell.contour.area_ratio == pytest.approx(45.0, rel=1e-12)
        assert bell.extension.area_ratio == pytest.approx(45.0, rel=1e-12)

    def test_contour_is_continuous_at_the_inflection(self, bell):
        """Position continuous, angle not -- that is what makes it a dual bell."""
        assert bell.extension.x[0] == pytest.approx(bell.base.x[-1], rel=1e-12)
        assert bell.extension.y[0] == pytest.approx(bell.base.y[-1], rel=1e-12)
        joined = bell.contour
        gaps = np.hypot(np.diff(joined.x), np.diff(joined.y))
        assert np.max(gaps) < 0.5 * R_T  # no hole where the pieces meet

    def test_the_inflection_is_a_corner_of_the_requested_size(self, base):
        """The angle discontinuity is the whole mechanism -- check it exists."""
        jump = math.radians(6.0)
        db = dual_bell(
            base=base,
            inflection_area_ratio=20.0,
            exit_area_ratio=45.0,
            inflection_angle_jump=jump,
            n_points=60,
        )
        theta_base = float(db.base.wall_angle[-1])
        theta_ext = float(db.extension.wall_angle[0])
        assert theta_ext - theta_base == pytest.approx(jump, abs=math.radians(0.6))

    def test_the_wall_turns_back_along_the_extension(self, bell):
        """A CP extension keeps expanding, so the wall angle falls."""
        angles = bell.extension.wall_angle
        assert angles[-1] < angles[0]

    def test_contour_is_monotone_and_exportable(self, bell, tmp_path):
        from core.export import write_csv, write_su2_case

        assert np.all(np.diff(bell.contour.x) > 0)
        assert np.all(np.diff(bell.contour.y) > 0)
        write_csv(bell.contour, tmp_path / "db.csv")
        case = write_su2_case(bell.contour, tmp_path)
        assert case.geo.exists() and case.cfg.exists()

    def test_rejects_an_inflection_beyond_the_base(self, base):
        with pytest.raises(ValueError, match="beyond the base"):
            dual_bell(
                base=base,
                inflection_area_ratio=80.0,
                exit_area_ratio=95.0,
                inflection_angle_jump=math.radians(6.0),
            )

    def test_rejects_a_smooth_join(self, base):
        with pytest.raises(ValueError, match="convex corner"):
            dual_bell(
                base=base,
                inflection_area_ratio=20.0,
                exit_area_ratio=45.0,
                inflection_angle_jump=0.0,
            )

    def test_rejects_an_exit_inside_the_inflection(self, base):
        with pytest.raises(ValueError, match="exit_area_ratio"):
            dual_bell(
                base=base,
                inflection_area_ratio=30.0,
                exit_area_ratio=20.0,
                inflection_angle_jump=math.radians(6.0),
            )


class TestExtensionFamilies:
    """The families are defined by wall pressure, so test the wall pressure."""

    def test_constant_pressure_extension_has_constant_wall_pressure(self, bell):
        """The property the family is named for, measured on the result."""
        assert bell.extension_pressure_spread() == pytest.approx(1.0, abs=1e-9)

    @pytest.mark.parametrize(
        "family,ratio", [("PPG", 1.3), ("PPG", 1.15), ("NPG", 0.75), ("NPG", 0.9)]
    )
    def test_pressure_gradient_families_hit_their_end_pressure(
        self, base, family, ratio
    ):
        db = dual_bell(
            base=base,
            inflection_area_ratio=20.0,
            exit_area_ratio=45.0,
            inflection_angle_jump=math.radians(6.0),
            family=family,
            pressure_ratio_end=ratio,
            n_points=60,
        )
        p = db.wall_pressure_ratio()
        assert p[-1] / p[0] == pytest.approx(ratio, rel=1e-6)
        if family == "PPG":
            assert np.all(np.diff(p) > -1e-15)  # recompressing
        else:
            assert np.all(np.diff(p) < 1e-15)  # still expanding

    def test_cm_is_an_alias_of_cp_and_says_so(self, base):
        """Rule 3 applied to a family name rather than a coefficient."""
        common = dict(
            base=base,
            inflection_area_ratio=20.0,
            exit_area_ratio=45.0,
            inflection_angle_jump=math.radians(6.0),
            n_points=60,
        )
        cp = dual_bell(**common, family="CP")
        cm = dual_bell(**common, family="CM")
        assert cm.metadata["cm_aliased_to_cp"] is True
        assert cp.metadata["cm_aliased_to_cp"] is False
        assert np.allclose(cm.extension.y, cp.extension.y, rtol=1e-12)

    def test_the_corner_sets_the_extension_pressure_level(self, base):
        """A bigger turn expands the flow further, so the extension runs lower."""
        levels = []
        for jump_deg in (3.0, 6.0, 10.0):
            db = dual_bell(
                base=base,
                inflection_area_ratio=20.0,
                exit_area_ratio=45.0,
                inflection_angle_jump=math.radians(jump_deg),
                n_points=60,
            )
            levels.append(float(db.wall_pressure_ratio()[0]))
        assert levels == sorted(levels, reverse=True)

    def test_too_strong_a_positive_gradient_is_refused_by_name(self, base):
        """The limit is geometric, so the message says so.

        A positive gradient recompresses, which turns the wall inwards; past
        about pressure_ratio_end = 1.3 for this geometry the wall would have to
        close on the axis before reaching eps_2.  Measured: 1.3 gives an exit
        angle of 4.9 deg, 1.4 does not exist.
        """
        with pytest.raises(ValueError, match="past axial"):
            dual_bell(
                base=base,
                inflection_area_ratio=20.0,
                exit_area_ratio=45.0,
                inflection_angle_jump=math.radians(6.0),
                family="PPG",
                pressure_ratio_end=1.6,
                n_points=60,
            )

    def test_stronger_recompression_lengthens_the_extension(self, base):
        """Physical direction: more recompression, longer and flatter."""
        rows = []
        for ratio in (1.1, 1.2, 1.3):
            db = dual_bell(
                base=base,
                inflection_area_ratio=20.0,
                exit_area_ratio=45.0,
                inflection_angle_jump=math.radians(6.0),
                family="PPG",
                pressure_ratio_end=ratio,
                n_points=60,
            )
            rows.append((db.extension.length, db.contour.exit_angle))
        lengths = [r[0] for r in rows]
        angles = [r[1] for r in rows]
        assert lengths == sorted(lengths)
        assert angles == sorted(angles, reverse=True)

    def test_nu_law_rejects_a_gradient_of_the_wrong_sign(self):
        common = dict(gamma=GAMMA, nu_start=1.0, y_start=0.2, y_end=0.3)
        with pytest.raises(ValueError, match="positive pressure gradient"):
            extension_nu_law("PPG", **common, pressure_ratio_end=0.8)
        with pytest.raises(ValueError, match="negative pressure gradient"):
            extension_nu_law("NPG", **common, pressure_ratio_end=1.2)

    def test_nu_law_rejects_an_unknown_family(self):
        with pytest.raises(ValueError, match="family must be one of"):
            extension_nu_law(
                "TOP", gamma=GAMMA, nu_start=1.0, y_start=0.2, y_end=0.3
            )

    def test_every_advertised_family_generates(self, base):
        for family in EXTENSION_FAMILIES:
            ratio = {"PPG": 1.2, "NPG": 0.85}.get(family, 1.0)
            db = dual_bell(
                base=base,
                inflection_area_ratio=20.0,
                exit_area_ratio=40.0,
                inflection_angle_jump=math.radians(5.0),
                family=family,
                pressure_ratio_end=ratio,
                n_points=40,
            )
            assert db.contour.area_ratio == pytest.approx(40.0, rel=1e-12)


class TestTheMeshIsTrustworthy:
    def test_the_boundary_cannot_have_reached_the_wall(self, bell):
        """The one assumption in the extension mesh, checked as an identity."""
        assert bell.domain_of_dependence_margin() > 0.2

    def test_a_mesh_that_would_violate_it_is_refused(self, base):
        """Rule 6: not a warning, a refusal."""
        with pytest.raises(RuntimeError, match="could have influenced the wall"):
            dual_bell(
                base=base,
                inflection_area_ratio=20.0,
                exit_area_ratio=45.0,
                inflection_angle_jump=math.radians(6.0),
                n_points=12,
                start_span=0.05,
            )

    def test_extension_length_converges_with_the_node_count(self, base):
        """Measured: 6.4571, 6.4593, 6.4590, 6.4589 R_t at n = 30 to 240."""
        lengths = []
        for n in (30, 60, 120, 240):
            db = dual_bell(
                base=base,
                inflection_area_ratio=20.0,
                exit_area_ratio=45.0,
                inflection_angle_jump=math.radians(6.0),
                n_points=n,
            )
            lengths.append(db.extension.length / R_T)
        assert max(lengths) - min(lengths) < 5e-3
        assert abs(lengths[-1] - lengths[-2]) < 5e-4

    def test_the_answer_does_not_depend_on_the_start_line_length(self, base):
        """If it did, the domain of dependence would not be contained."""
        lengths = []
        for span in (0.8, 1.0, 1.5):
            db = dual_bell(
                base=base,
                inflection_area_ratio=20.0,
                exit_area_ratio=45.0,
                inflection_angle_jump=math.radians(6.0),
                n_points=120,
                start_span=span,
            )
            lengths.append(db.extension.length / R_T)
        assert max(lengths) - min(lengths) < 5e-3

    def test_start_line_assumption_is_reported(self, bell):
        report = bell.start_line_assumption()
        assert report["relative_difference"] < 0.35
        assert report["inflection_mach_1d"] > 1.0

    def test_unit_processes_converged_everywhere(self, bell):
        assert bell.metadata["worst_residual"] <= 1e-11


class TestSourceFlowStartLine:
    def test_is_exactly_on_the_source_flow(self):
        nodes, source, _ = source_flow_start_line(
            gamma=GAMMA,
            wall_radius=0.22,
            wall_angle=math.radians(21.0),
            wall_mach=4.5,
            n_points=25,
        )
        for node in nodes:
            radius = math.hypot(node.x, node.y)
            assert node.mach == pytest.approx(source.mach_at(radius), rel=1e-9)
            assert node.theta == pytest.approx(math.atan2(node.y, node.x), rel=1e-9)

    def test_ends_at_the_requested_wall_state(self):
        nodes, _, _ = source_flow_start_line(
            gamma=GAMMA,
            wall_radius=0.22,
            wall_angle=math.radians(21.0),
            wall_mach=4.5,
            n_points=25,
        )
        assert nodes[-1].y == pytest.approx(0.22, rel=1e-6)
        assert nodes[-1].mach == pytest.approx(4.5, rel=1e-6)

    def test_is_ordered_innermost_first(self):
        nodes, _, _ = source_flow_start_line(
            gamma=GAMMA,
            wall_radius=0.22,
            wall_angle=math.radians(21.0),
            wall_mach=4.5,
            n_points=25,
        )
        angles = [math.atan2(p.y, p.x) for p in nodes]
        assert angles == sorted(angles)

    def test_source_flow_matches_its_construction(self):
        source = SourceFlow.matching(
            gamma=GAMMA, wall_radius=0.22, wall_angle=math.radians(21.0), wall_mach=4.5
        )
        radius = 0.22 / math.sin(math.radians(21.0))
        assert source.mach_at(radius) == pytest.approx(4.5, rel=1e-9)
        assert gd.area_ratio(4.5, GAMMA) == pytest.approx(
            (radius / source.r_sonic) ** 2, rel=1e-9
        )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"wall_angle": 0.0},
            {"wall_angle": math.pi},
            {"wall_mach": 1.0},
            {"n_points": 2},
        ],
    )
    def test_rejects_unphysical_input(self, kwargs):
        base = dict(
            gamma=GAMMA,
            wall_radius=0.22,
            wall_angle=math.radians(21.0),
            wall_mach=4.5,
            n_points=25,
        )
        with pytest.raises(ValueError):
            source_flow_start_line(**{**base, **kwargs})


class TestSweep:
    def test_covers_the_cartesian_product(self, base):
        result = sweep(
            base=base,
            inflection_area_ratios=(15.0, 20.0),
            exit_area_ratios=(35.0, 45.0),
            angle_jumps=(math.radians(4.0), math.radians(7.0)),
            families=("CP",),
            n_points=30,
        )
        assert len(result) + len(result.failures) == 8
        for row in result.rows:
            assert row["eps_2"] > row["eps_1"]
            assert row["family"] == "CP"

    def test_skips_impossible_combinations_rather_than_failing(self, base):
        result = sweep(
            base=base,
            inflection_area_ratios=(20.0, 40.0),
            exit_area_ratios=(30.0,),
            angle_jumps=(math.radians(5.0),),
            n_points=30,
        )
        # eps_1 = 40 with eps_2 = 30 is not a nozzle, so it is never attempted
        assert len(result) + len(result.failures) == 1

    def test_does_not_duplicate_cp_across_pressure_ratios(self, base):
        result = sweep(
            base=base,
            inflection_area_ratios=(20.0,),
            exit_area_ratios=(40.0,),
            angle_jumps=(math.radians(5.0),),
            families=("CP",),
            pressure_ratio_ends=(1.0, 1.3, 0.8),
            n_points=30,
        )
        assert len(result) + len(result.failures) == 1

    def test_contradictory_combinations_are_never_attempted(self, base):
        """Failures must be findings, not grid arithmetic.

        A family/pressure-ratio pairing that cannot exist is skipped rather
        than run and recorded: on a 4x3x3x3x3 grid those outnumber the real
        designs three to one, and they would bury the failures that actually
        say something about the design space.
        """
        result = sweep(
            base=base,
            inflection_area_ratios=(20.0,),
            exit_area_ratios=(40.0,),
            angle_jumps=(math.radians(5.0),),
            families=("CP", "PPG", "NPG"),
            pressure_ratio_ends=(1.0, 1.2, 0.85),
            n_points=30,
        )
        # exactly one valid pairing per family
        assert len(result) + len(result.failures) == 3
        assert {r["family"] for r in result.rows} == {"CP", "PPG", "NPG"}
        for row in result.rows:
            if row["family"] == "PPG":
                assert row["pressure_ratio_end"] > 1.0
            elif row["family"] == "NPG":
                assert row["pressure_ratio_end"] < 1.0
            else:
                assert row["pressure_ratio_end"] == 1.0
        for failure in result.failures:
            assert "needs pressure_ratio_end" not in failure["error"]

    def test_failures_are_kept_with_their_reason(self, base):
        """A corner of the design space that will not generate is data."""
        result = sweep(
            base=base,
            inflection_area_ratios=(20.0,),
            exit_area_ratios=(40.0,),
            angle_jumps=(math.radians(5.0), math.radians(80.0)),
            n_points=30,
        )
        assert len(result.failures) >= 1
        assert "error" in result.failures[0]
        assert len(result) >= 1

    def test_reports_progress(self, base):
        seen = []
        sweep(
            base=base,
            inflection_area_ratios=(20.0,),
            exit_area_ratios=(35.0, 45.0),
            angle_jumps=(math.radians(5.0),),
            n_points=30,
            progress=lambda i, n: seen.append((i, n)),
        )
        assert seen == [(0, 2), (1, 2)]

    def test_rows_carry_the_design_parameters_and_the_outcome(self, base):
        result = sweep(
            base=base,
            inflection_area_ratios=(20.0,),
            exit_area_ratios=(40.0,),
            angle_jumps=(math.radians(5.0),),
            n_points=30,
        )
        row = result.rows[0]
        for key in (
            "eps_1",
            "eps_2",
            "angle_jump_deg",
            "family",
            "extension_pressure_spread",
            "dod_margin",
            "length_over_rt",
        ):
            assert key in row
