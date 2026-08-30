"""Tests for the atmosphere model, separation criteria and transition prediction.

The atmosphere is checked against the standard's own tabulation (LITERATURE).
The separation module is checked mostly for *shape*: rule 4 says the API must
make it awkward to collapse a spread to one number, and that is a property of
the interface, so it is tested as one.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from core import atmosphere
from core.contours.dualbell import dual_bell
from core.contours.rao import rao_contour
from core.separation import (
    IMPLEMENTED_CRITERIA,
    SEPARATION_CRITERIA,
    CriterionResult,
    CriterionSpread,
    TransitionPredictor,
    kalt_bendall,
    schmucker,
    separation_pressure_ratios,
    side_load_estimate,
    stark,
    summerfield,
)

GAMMA = 1.2
R_T = 0.05
P_C = 5.0e6  # 50 bar chamber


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


# ---------------------------------------------------------------------------


class TestAtmosphere:
    """LITERATURE: US Standard Atmosphere 1976, the standard's own table."""

    @pytest.mark.parametrize(
        "geopotential,pressure,temperature",
        [
            (0.0, 101325.0, 288.15),
            (11_000.0, 22_632.06, 216.65),
            (20_000.0, 5_474.889, 216.65),
            (32_000.0, 868.0187, 228.65),
            (47_000.0, 110.9063, 270.65),
            (51_000.0, 66.93887, 270.65),
            (71_000.0, 3.956420, 214.65),
        ],
    )
    def test_layer_bases(self, geopotential, pressure, temperature):
        """The layer bases are the model's definition, so they must be exact.

        The standard tabulates these against *geopotential* altitude while the
        API takes *geometric*, so the conversion is done here explicitly rather
        than absorbed into a loose tolerance.  It is not a small difference:
        the 71 km geopotential base sits at 71.80 km geometric, and feeding the
        unconverted value lands 800 m into the layer below, where the
        temperature is 2.2 K out.  Getting that backwards would bias every
        transition altitude this project reports.
        """
        r = atmosphere.EARTH_RADIUS
        altitude = r * geopotential / (r - geopotential)
        assert atmosphere.temperature_at(altitude) == pytest.approx(
            temperature, rel=1e-9
        )
        assert atmosphere.pressure_at(altitude) == pytest.approx(pressure, rel=1e-5)

    def test_sea_level_density_and_speed_of_sound(self):
        """LITERATURE: 1.225 kg/m^3 and 340.294 m/s at sea level."""
        state = atmosphere.state_at(0.0)
        assert state.density == pytest.approx(1.225, rel=1e-3)
        assert state.speed_of_sound == pytest.approx(340.294, rel=1e-3)

    def test_pressure_falls_monotonically(self):
        altitudes = np.linspace(-4_000.0, atmosphere.MAX_ALTITUDE, 400)
        pressures = atmosphere.pressure_profile(altitudes)
        assert np.all(np.diff(pressures) < 0.0)

    def test_pressure_inverse_round_trips(self):
        for altitude in (0.0, 1_000.0, 11_000.0, 25_000.0, 50_000.0, 80_000.0):
            p = atmosphere.pressure_at(altitude)
            assert atmosphere.altitude_for_pressure(p) == pytest.approx(
                altitude, abs=1.0
            )

    def test_refuses_outside_its_range(self):
        with pytest.raises(ValueError, match="ceiling"):
            atmosphere.pressure_at(90_000.0)
        with pytest.raises(ValueError, match="floor"):
            atmosphere.pressure_at(-6_000.0)
        with pytest.raises(ValueError, match="ceiling"):
            atmosphere.altitude_for_pressure(0.01)


# ---------------------------------------------------------------------------


class TestRuleFour:
    """The spread must be awkward to collapse.  That is the requirement."""

    def test_a_spread_is_not_a_number(self):
        spread = separation_pressure_ratios(mach=4.5)
        with pytest.raises(TypeError, match="rule 4"):
            float(spread)

    def test_a_spread_has_no_preferred_member(self):
        spread = separation_pressure_ratios(mach=4.5)
        assert not hasattr(spread, "value")
        assert not hasattr(spread, "best")
        assert not hasattr(spread, "consensus")

    def test_naming_the_criterion_is_the_only_way_to_one_number(self):
        spread = separation_pressure_ratios(mach=4.5)
        assert spread["summerfield"].pressure_ratio == pytest.approx(0.4)
        with pytest.raises(KeyError, match="no criterion"):
            spread["whatever"]

    def test_every_result_carries_its_citation(self):
        for result in separation_pressure_ratios(mach=4.5):
            assert result.reference
            assert result.criterion

    def test_the_aggregates_that_exist_are_named_as_choices(self):
        spread = separation_pressure_ratios(mach=4.5)
        lo, hi = spread.band()
        assert lo <= hi
        assert spread.worst_case().pressure_ratio == hi

    def test_a_single_criterion_band_is_flagged_as_degenerate(self):
        """A one-member band is a fact about the library, not the physics."""
        spread = separation_pressure_ratios(mach=4.5)
        assert spread.is_degenerate() is (len(IMPLEMENTED_CRITERIA) == 1)
        assert spread.spread_fraction() == pytest.approx(0.0)

    def test_a_spread_rejects_duplicates_and_emptiness(self):
        one = summerfield()
        with pytest.raises(ValueError, match="at least one"):
            CriterionSpread([])
        with pytest.raises(ValueError, match="duplicate"):
            CriterionSpread([one, one])

    def test_an_impossible_ratio_is_rejected(self):
        for bad in (0.0, 1.0, 1.5, -0.2):
            with pytest.raises(ValueError, match="must lie in"):
                CriterionResult("x", "ref", bad)


class TestCriteria:
    def test_summerfield(self):
        """LITERATURE: p_w/p_a = 0.35-0.40 (project brief)."""
        assert summerfield().pressure_ratio == pytest.approx(0.4)
        assert summerfield(level=0.35).pressure_ratio == pytest.approx(0.35)
        assert "Summerfield" in summerfield().reference

    def test_summerfield_ignores_mach_and_says_so(self):
        assert summerfield(mach=2.0).pressure_ratio == summerfield(
            mach=9.0
        ).pressure_ratio
        assert "no Mach dependence" in summerfield().note

    def test_summerfield_refuses_a_level_outside_its_band(self):
        with pytest.raises(ValueError, match="outside the 0.35-0.40 band"):
            summerfield(level=0.8)

    @pytest.mark.parametrize("stub", [schmucker, kalt_bendall, stark])
    def test_unsupplied_criteria_raise_with_a_precise_request(self, stub):
        """Rule 3: each stub says what it needs and from where."""
        with pytest.raises(NotImplementedError) as excinfo:
            stub(mach=4.5)
        message = str(excinfo.value)
        assert "TODO: supply" in message
        assert "rule 3" in message.lower()
        # a real citation, not a vague pointer
        assert any(token in message for token in ("NASA", "AIAA", "Journal"))

    def test_asking_for_a_stubbed_criterion_raises_rather_than_skipping(self):
        """A band quietly missing its most relevant member is worse than an error."""
        with pytest.raises(NotImplementedError):
            separation_pressure_ratios(mach=4.5, criteria=("summerfield", "stark"))

    def test_unknown_criterion_names_are_rejected(self):
        with pytest.raises(KeyError, match="unknown criterion"):
            separation_pressure_ratios(mach=4.5, criteria=("bernoulli",))

    def test_the_registry_lists_everything_including_the_stubs(self):
        assert set(SEPARATION_CRITERIA) == {
            "summerfield",
            "schmucker",
            "kalt_bendall",
            "stark",
        }
        assert set(IMPLEMENTED_CRITERIA) <= set(SEPARATION_CRITERIA)


# ---------------------------------------------------------------------------


class TestTransitionPrediction:
    def test_returns_one_prediction_per_criterion(self, design):
        predictions = TransitionPredictor(chamber_pressure=P_C).predict(design)
        assert len(predictions) == len(IMPLEMENTED_CRITERIA)
        assert {p.criterion for p in predictions} == set(IMPLEMENTED_CRITERIA)

    def test_transition_altitude_is_physically_plausible(self, design):
        predictions = TransitionPredictor(chamber_pressure=P_C).predict(design)
        for p in predictions:
            assert 0.0 < p.transition_altitude < atmosphere.MAX_ALTITUDE
            assert p.transition_npr > 1.0

    def test_transition_npr_matches_its_definition(self, design):
        """NPR_tr = k * p_c / p_inflection, checkable by hand."""
        predictor = TransitionPredictor(chamber_pressure=P_C)
        p = predictor.predict(design)[0]
        p_inflection = float(design.wall_pressure_ratio()[0]) * P_C
        expected = p.separation_pressure_ratio * P_C / p_inflection
        assert p.transition_npr == pytest.approx(expected, rel=1e-12)

    def test_transition_altitude_is_consistent_with_the_npr(self, design):
        p = TransitionPredictor(chamber_pressure=P_C).predict(design)[0]
        ambient = atmosphere.pressure_at(p.transition_altitude)
        assert P_C / ambient == pytest.approx(p.transition_npr, rel=1e-3)

    def test_a_constant_pressure_extension_predicts_no_hysteresis(self, design):
        """A real, falsifiable prediction of this model.

        With p constant along the extension the inflection pressure *is* the
        maximum, so transition and re-transition coincide.  Phase 8's Genin &
        Stark reproduction is where this gets tested against measurement --
        and if they measured hysteresis on a CP extension, this model is
        missing physics rather than mis-tuned.
        """
        predictions = TransitionPredictor(chamber_pressure=P_C).predict(design)
        for p in predictions:
            assert p.hysteresis_width == pytest.approx(0.0, abs=1e-9)
            assert p.sneak_npr_range == pytest.approx(0.0, abs=1e-9)
            assert p.sneak_risk is False

    def test_a_pressure_gradient_extension_predicts_hysteresis_and_sneak(self):
        base = rao_contour(
            throat_radius=R_T,
            area_ratio=80.0,
            theta_n=math.radians(33.0),
            theta_e=math.radians(7.0),
            gamma=GAMMA,
            percent_length=0.8,
            n_points=400,
        )
        ppg = dual_bell(
            base=base,
            inflection_area_ratio=20.0,
            exit_area_ratio=45.0,
            inflection_angle_jump=math.radians(6.0),
            family="PPG",
            pressure_ratio_end=1.25,
            n_points=60,
        )
        p = TransitionPredictor(chamber_pressure=P_C).predict(ppg)[0]
        assert p.hysteresis_width > 0.0
        assert p.retransition_npr < p.transition_npr
        assert p.retransition_altitude < p.transition_altitude
        assert p.sneak_npr_range > 0.0
        assert p.sneak_risk is True

    def test_a_bigger_corner_lowers_the_transition_altitude(self, design):
        """A deeper expansion at the corner means a lower extension pressure,
        so ambient has to fall further before the flow can hold it."""
        base = rao_contour(
            throat_radius=R_T,
            area_ratio=80.0,
            theta_n=math.radians(33.0),
            theta_e=math.radians(7.0),
            gamma=GAMMA,
            percent_length=0.8,
            n_points=400,
        )
        altitudes = []
        for jump in (3.0, 6.0, 10.0):
            db = dual_bell(
                base=base,
                inflection_area_ratio=20.0,
                exit_area_ratio=45.0,
                inflection_angle_jump=math.radians(jump),
                n_points=60,
            )
            altitudes.append(
                TransitionPredictor(chamber_pressure=P_C)
                .predict(db)[0]
                .transition_altitude
            )
        assert altitudes == sorted(altitudes)

    def test_higher_chamber_pressure_lowers_the_transition_altitude(self, design):
        low = TransitionPredictor(chamber_pressure=2.0e6).predict(design)[0]
        high = TransitionPredictor(chamber_pressure=8.0e6).predict(design)[0]
        assert high.transition_altitude < low.transition_altitude

    def test_altitude_band(self, design):
        lo, hi = TransitionPredictor(chamber_pressure=P_C).altitude_band(design)
        assert lo <= hi

    def test_rows_are_export_ready(self, design):
        row = TransitionPredictor(chamber_pressure=P_C).predict(design)[0].as_row()
        for key in ("criterion", "transition_npr", "transition_altitude_km"):
            assert key in row

    def test_rejects_a_nonsense_chamber_pressure(self):
        with pytest.raises(ValueError, match="chamber_pressure"):
            TransitionPredictor(chamber_pressure=0.0)


class TestSideLoad:
    def test_asymmetry_fraction_has_no_default(self, design):
        """Every possible default would be an invented coefficient."""
        with pytest.raises(TypeError):
            side_load_estimate(
                design=design, chamber_pressure=P_C, ambient_pressure=50_000.0
            )

    def test_scales_with_the_inputs_it_is_given(self, design):
        common = dict(
            design=design, chamber_pressure=P_C, ambient_pressure=50_000.0
        )
        half = side_load_estimate(**common, asymmetry_fraction=0.05)
        full = side_load_estimate(**common, asymmetry_fraction=0.10)
        assert full["side_load"] == pytest.approx(2.0 * half["side_load"])
        assert half["order_of_magnitude_only"] == 1.0

    def test_reports_the_parts_so_it_can_be_checked_by_hand(self, design):
        out = side_load_estimate(
            design=design,
            chamber_pressure=P_C,
            ambient_pressure=50_000.0,
            asymmetry_fraction=0.05,
        )
        expected = (
            out["asymmetry_fraction"] * out["delta_pressure"] * out["reference_area"]
        )
        assert out["side_load"] == pytest.approx(expected, rel=1e-12)

    def test_rejects_an_impossible_asymmetry(self, design):
        with pytest.raises(ValueError, match="asymmetry_fraction"):
            side_load_estimate(
                design=design,
                chamber_pressure=P_C,
                ambient_pressure=50_000.0,
                asymmetry_fraction=1.5,
            )
