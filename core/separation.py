"""Flow separation criteria and dual-bell transition prediction.

CLAUDE.md rule 4: **separation prediction returns a spread, never a single
number.**  That rule shapes the whole module.  :class:`CriterionSpread` has no
``.value``, no ``__float__``, and no "best" member; the only way to a single
number is to name the criterion you want, in writing, at the call site -- which
is exactly the friction rule 4 asks for.  The reason is not fastidiousness: the
published criteria disagree with each other by more than any of them differs
from a good CFD run, so a single transition altitude is a claim the physics
does not support.

Rule 3 bites hard here too.  Of the four criteria the project wants, one is
specified in the project brief and three are not, so three are stubbed with a
precise statement of what they need.  A criterion is a handful of numbers; the
temptation to "remember" them is exactly what rule 3 exists to stop, because a
plausible wrong coefficient here moves a predicted transition altitude by
kilometres and nothing downstream would notice.

What separation means here
--------------------------
The turbulent boundary layer in an overexpanded nozzle detaches where the wall
pressure has fallen too far below ambient.  Every criterion in the literature
is a statement of "too far": a value, or a correlation, for the pressure ratio
``p_wall / p_ambient`` at the separation point.  Lower ratio = the flow tolerates
more overexpansion before letting go.

For a dual bell, the wall pressure has a step at the inflection, so the
separation point does not creep -- it sits at the corner until ambient falls
enough for the flow to negotiate the extension, then jumps to the exit.  That
jump is the transition, and the altitude at which it happens is what this
module predicts, per criterion, as a band.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Mapping

import numpy as np

from core import atmosphere
from core import gasdynamics as gd

__all__ = [
    "CriterionResult",
    "CriterionSpread",
    "SEPARATION_CRITERIA",
    "IMPLEMENTED_CRITERIA",
    "summerfield",
    "schmucker",
    "kalt_bendall",
    "stark",
    "separation_pressure_ratios",
    "TransitionPrediction",
    "TransitionPredictor",
    "side_load_estimate",
]


# ---------------------------------------------------------------------------
# the result types -- rule 4 lives in these
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CriterionResult:
    """One criterion's answer, inseparable from whose answer it is.

    Attributes
    ----------
    criterion : str
        Short name, e.g. ``"summerfield"``.
    reference : str
        Full citation.  Carried on the value rather than kept in a docstring
        so that a printed table, an exported CSV or a plot legend says where
        each number came from without anyone going back to the source.
    pressure_ratio : float
        p_wall / p_ambient at separation [-].
    note : str
        Anything a reader needs in order not to misuse it -- the range the
        criterion is quoted over, what it was fitted to, known limits.
    """

    criterion: str
    reference: str
    pressure_ratio: float
    note: str = ""

    def __post_init__(self) -> None:
        if not 0.0 < self.pressure_ratio < 1.0:
            raise ValueError(
                "a separation pressure ratio must lie in (0, 1); %r gave %r"
                % (self.criterion, self.pressure_ratio)
            )


class CriterionSpread:
    """Several criteria's answers, deliberately awkward to reduce to one.

    Supports iteration, ``len``, and lookup **by name**::

        spread["summerfield"].pressure_ratio

    It does not support ``float(spread)``, ``spread.value``, or any notion of a
    preferred member, and asking for one raises with an explanation.  The
    aggregate accessors that do exist -- :meth:`band`, :meth:`worst_case` --
    are named so that using them is a decision the reader can see.
    """

    def __init__(self, results: Iterable[CriterionResult]):
        self._results = tuple(results)
        if not self._results:
            raise ValueError("a spread needs at least one criterion")
        names = [r.criterion for r in self._results]
        if len(set(names)) != len(names):
            raise ValueError("duplicate criteria in a spread: %r" % names)

    def __iter__(self) -> Iterator[CriterionResult]:
        return iter(self._results)

    def __len__(self) -> int:
        return len(self._results)

    def __getitem__(self, name: str) -> CriterionResult:
        for result in self._results:
            if result.criterion == name:
                return result
        raise KeyError(
            "no criterion %r in this spread; it has %s"
            % (name, ", ".join(r.criterion for r in self._results))
        )

    def __float__(self):
        raise TypeError(
            "a separation prediction is a spread across criteria, not a "
            "number (CLAUDE.md rule 4). Use spread['summerfield'] to name the "
            "criterion you mean, spread.band() for the range, or "
            "spread.worst_case() if you want the conservative end -- each of "
            "which says in the code which choice was made."
        )

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(r.criterion for r in self._results)

    def band(self) -> tuple[float, float]:
        """(lowest, highest) separation pressure ratio across the criteria."""
        values = [r.pressure_ratio for r in self._results]
        return min(values), max(values)

    def spread_fraction(self) -> float:
        """(max - min) / min [-] -- how much the criteria disagree.

        The number to quote when someone asks how much the criterion choice
        matters.  With a single criterion loaded it is zero, which is a
        statement about the library's contents rather than about the physics,
        and :meth:`is_degenerate` says so.
        """
        lo, hi = self.band()
        return (hi - lo) / lo

    def is_degenerate(self) -> bool:
        """True when only one criterion is available, so the band is fake."""
        return len(self._results) == 1

    def worst_case(self) -> CriterionResult:
        """The criterion predicting separation soonest (highest ratio).

        Conservative for a design question of the form "will it separate?".
        Named rather than defaulted so the choice is visible in the caller.
        """
        return max(self._results, key=lambda r: r.pressure_ratio)

    def as_rows(self) -> list[dict[str, Any]]:
        return [
            {
                "criterion": r.criterion,
                "pressure_ratio": r.pressure_ratio,
                "reference": r.reference,
                "note": r.note,
            }
            for r in self._results
        ]

    def __repr__(self) -> str:  # pragma: no cover - display only
        inner = ", ".join(
            "%s=%.4f" % (r.criterion, r.pressure_ratio) for r in self._results
        )
        return "CriterionSpread(%s)" % inner


# ---------------------------------------------------------------------------
# the criteria
# ---------------------------------------------------------------------------


def summerfield(*, mach: float | None = None, level: float = 0.4) -> CriterionResult:
    """Summerfield: separation at p_wall / p_ambient of about 0.35 to 0.4.

    The oldest and simplest criterion, and the only one in this module whose
    value came with the project brief rather than needing to be looked up.  It
    is a constant -- no Mach or pressure-ratio dependence at all -- which is
    both why it is still quoted and why it is the least accurate of the family.

    Parameters
    ----------
    mach : float, optional
        Accepted and ignored, so that every criterion has one signature and
        :func:`separation_pressure_ratios` can call them uniformly.
    level : float
        Where in the quoted 0.35-0.40 band to evaluate.  Defaulting to 0.4 is
        the conservative end (separation predicted sooner).

    References
    ----------
    Summerfield, M., Foster, C. R. and Swan, W. C., "Flow Separation in
    Overexpanded Supersonic Exhaust Nozzles", Jet Propulsion, Vol. 24, 1954,
    pp. 319-321.  The 0.35-0.40 band as quoted in the BELLWETHER brief.
    """
    if not 0.30 <= level <= 0.45:
        raise ValueError(
            "level %g is outside the 0.35-0.40 band Summerfield is quoted "
            "over (a little slack allowed either side); a value far outside it "
            "is a different criterion wearing this one's name" % level
        )
    return CriterionResult(
        criterion="summerfield",
        reference=(
            "Summerfield, Foster & Swan, Jet Propulsion 24 (1954) 319-321; "
            "band 0.35-0.40 as given in the project brief"
        ),
        pressure_ratio=float(level),
        note=(
            "constant ratio, no Mach dependence; the crudest of the family and "
            "quoted here at the %.2f end of its 0.35-0.40 band" % level
        ),
    )


def _not_implemented(name: str, needed: str) -> Callable[..., CriterionResult]:
    def stub(**kwargs) -> CriterionResult:
        raise NotImplementedError(
            "the %s separation criterion has not been supplied. %s "
            "Rule 3: I will not reconstruct a correlation from memory -- a "
            "plausible wrong coefficient here moves a predicted transition "
            "altitude by kilometres and nothing downstream would catch it."
            % (name, needed)
        )

    return stub


schmucker = _not_implemented(
    "Schmucker",
    "TODO: supply the correlation. Schmucker gives the separation pressure "
    "ratio as a function of the wall Mach number at separation, in the form "
    "p_sep/p_a = f(M_w) -- I need the exponents and coefficients of that "
    "expression, and the Mach range it was fitted over. Source: Schmucker, "
    "R. H., 'Flow Processes in Overexpanded Chemical Rocket Nozzles', "
    "NASA TM-77396 (translation of the 1973 TU Munich report).",
)
schmucker.__doc__ = """Schmucker's criterion -- NOT IMPLEMENTED.

Needs the Mach-dependent correlation form; see the error message for exactly
what.  Unlike Summerfield this one varies with the wall Mach number at the
separation point, which is why it and Summerfield diverge at high area ratio.
"""

kalt_bendall = _not_implemented(
    "Kalt-Bendall",
    "TODO: supply the correlation. Kalt & Bendall express the separation "
    "pressure ratio as a function of the local wall pressure ratio p_w/p_c "
    "(equivalently of area ratio); I need the coefficient and exponent, and "
    "the range of nozzle area ratios the fit covers. Source: Kalt, S. and "
    "Bendall, D. B., 'Conical Rocket Nozzle Performance under Flow-Separated "
    "Conditions', Journal of Spacecraft and Rockets, Vol. 2, No. 3, 1965.",
)
kalt_bendall.__doc__ = """Kalt-Bendall's criterion -- NOT IMPLEMENTED."""

stark = _not_implemented(
    "Stark/DLR",
    "TODO: supply the correlation. This is the one that matters most for this "
    "project, because it comes from the same DLR programme as the dual-bell "
    "transition measurements the validation chain uses. I need the functional "
    "form and its coefficients, plus which test campaign it was fitted to. "
    "Source: Stark, R., 'Flow Separation in Rocket Nozzles - A Simple "
    "Criteria', AIAA 2005-3940, and/or the Genin & Stark dual-bell papers.",
)
stark.__doc__ = """The Stark / DLR correlation -- NOT IMPLEMENTED.

The most important omission in this module: it is the criterion from the same
programme as the transition and hysteresis measurements phase 8 validates
against, so it is the one whose agreement with the CFD would mean the most.
"""


#: Every criterion the module knows about, implemented or not.
SEPARATION_CRITERIA: Mapping[str, Callable[..., CriterionResult]] = {
    "summerfield": summerfield,
    "schmucker": schmucker,
    "kalt_bendall": kalt_bendall,
    "stark": stark,
}

#: The ones that actually return a number today.
IMPLEMENTED_CRITERIA: tuple[str, ...] = ("summerfield",)


def separation_pressure_ratios(
    *, mach: float | None = None, criteria: Iterable[str] | None = None, **kwargs
) -> CriterionSpread:
    """Evaluate every available criterion and return the spread.

    Parameters
    ----------
    mach : float, optional
        Wall Mach number at the candidate separation point.  Passed to every
        criterion; the Mach-independent ones ignore it.
    criteria : iterable of str, optional
        Defaults to every *implemented* criterion.  Naming one that is stubbed
        raises rather than silently skipping it -- if you asked for Stark you
        presumably wanted Stark, and a band quietly missing its most relevant
        member is worse than an error.

    Returns
    -------
    CriterionSpread
    """
    names = tuple(criteria) if criteria is not None else IMPLEMENTED_CRITERIA
    results = []
    for name in names:
        if name not in SEPARATION_CRITERIA:
            raise KeyError(
                "unknown criterion %r; known: %s"
                % (name, ", ".join(SEPARATION_CRITERIA))
            )
        results.append(SEPARATION_CRITERIA[name](mach=mach, **kwargs))
    return CriterionSpread(results)


# ---------------------------------------------------------------------------
# transition prediction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TransitionPrediction:
    """One criterion's transition prediction for one dual bell.

    Every field is per-criterion.  There is deliberately no consensus object:
    :class:`TransitionPredictor` returns a tuple of these and the display layer
    plots them as a band.
    """

    criterion: str
    reference: str
    separation_pressure_ratio: float
    transition_npr: float          # p_c / p_a at which the flow attaches [-]
    transition_altitude: float     # [m], from the standard atmosphere
    retransition_npr: float        # falling NPR at which it detaches again [-]
    retransition_altitude: float   # [m]
    hysteresis_width: float        # transition_npr - retransition_npr [-]
    sneak_npr_range: float         # NPR span over which separation creeps [-]
    sneak_risk: bool

    def as_row(self) -> dict[str, Any]:
        return {
            "criterion": self.criterion,
            "p_sep_ratio": self.separation_pressure_ratio,
            "transition_npr": self.transition_npr,
            "transition_altitude_km": self.transition_altitude / 1000.0,
            "retransition_npr": self.retransition_npr,
            "retransition_altitude_km": self.retransition_altitude / 1000.0,
            "hysteresis_width_npr": self.hysteresis_width,
            "sneak_npr_range": self.sneak_npr_range,
            "sneak_risk": self.sneak_risk,
        }


class TransitionPredictor:
    """Predicts when a dual bell transitions, one answer per criterion.

    The model
    ---------
    The extension's wall pressure distribution comes from the geometry -- for a
    dual bell it is a design output, not an assumption.  A criterion says the
    flow stays attached while ``p_wall / p_ambient >= k``.  So:

    * **Transition** (rising altitude, flow filling the extension) happens when
      ambient falls to the point where the *inflection* pressure satisfies the
      criterion: the corner is where the flow is anchored, so it is the corner
      that has to let go first.  ``NPR_tr = k * p_c / p_inflection``.
    * **Re-transition** (falling altitude, flow collapsing back) happens when
      ambient rises enough that the *highest* wall pressure in the extension
      can no longer hold: ``NPR_re = k * p_c / p_max_extension``.
    * **Hysteresis** is the gap between the two, and it is therefore a
      consequence of the extension's pressure gradient rather than a fitted
      width.  A constant-pressure extension has p_inflection = p_max and so
      predicts *no* hysteresis; a positive-gradient extension predicts some.
      That is a real, testable prediction of this model and it is the first
      thing the Genin & Stark reproduction in phase 8 should check.
    * **Sneak transition** is the separation point creeping through the
      extension instead of jumping.  Its NPR span is the range over which the
      criterion is met somewhere in the extension but not everywhere -- zero
      for constant pressure, wide for a strong gradient.

    What this model is not
    ----------------------
    It is inviscid.  The criteria it uses are the only place a boundary layer
    enters, and they enter as a single number.  Real transition is smeared by
    the boundary layer's own thickness and by unsteadiness, and the measured
    hysteresis in the DLR experiments includes effects this cannot represent.
    Treat the numbers as the design-space survey they are: good for ranking
    hundreds of geometries, not for a final answer on one.
    """

    def __init__(
        self,
        *,
        chamber_pressure: float,
        criteria: Iterable[str] | None = None,
        **criterion_kwargs,
    ):
        """
        Parameters
        ----------
        chamber_pressure : float
            p_c [Pa].
        criteria : iterable of str, optional
            Defaults to every implemented criterion.
        """
        if chamber_pressure <= 0.0:
            raise ValueError("chamber_pressure [Pa] must be > 0")
        self.chamber_pressure = float(chamber_pressure)
        self.criteria = tuple(criteria) if criteria is not None else IMPLEMENTED_CRITERIA
        self.criterion_kwargs = dict(criterion_kwargs)

    def predict(self, design) -> tuple[TransitionPrediction, ...]:
        """Predict transition for a :class:`~core.contours.dualbell.DualBell`.

        Returns one prediction per criterion -- a tuple, not a number, and not
        a dict with a "best" key.
        """
        wall_p_ratio = np.asarray(design.wall_pressure_ratio())  # p_w / p_c
        p_inflection = float(wall_p_ratio[0]) * self.chamber_pressure
        p_max = float(np.max(wall_p_ratio)) * self.chamber_pressure
        p_min = float(np.min(wall_p_ratio)) * self.chamber_pressure

        mach_at_inflection = float(design.extension.mach[0])
        spread = separation_pressure_ratios(
            mach=mach_at_inflection,
            criteria=self.criteria,
            **self.criterion_kwargs,
        )

        predictions = []
        for result in spread:
            k = result.pressure_ratio
            npr_tr = k * self.chamber_pressure / p_inflection
            npr_re = k * self.chamber_pressure / p_max
            npr_min_side = k * self.chamber_pressure / p_max
            npr_max_side = k * self.chamber_pressure / p_min
            sneak_range = abs(npr_max_side - npr_min_side)
            predictions.append(
                TransitionPrediction(
                    criterion=result.criterion,
                    reference=result.reference,
                    separation_pressure_ratio=k,
                    transition_npr=npr_tr,
                    transition_altitude=self._altitude(
                        self.chamber_pressure / npr_tr
                    ),
                    retransition_npr=npr_re,
                    retransition_altitude=self._altitude(
                        self.chamber_pressure / npr_re
                    ),
                    hysteresis_width=npr_tr - npr_re,
                    sneak_npr_range=sneak_range,
                    sneak_risk=sneak_range > 0.05 * npr_tr,
                )
            )
        return tuple(predictions)

    @staticmethod
    def _altitude(pressure: float) -> float:
        """Altitude for an ambient pressure, clamped to the model's ceiling.

        A transition pressure below the 86 km value means "this nozzle never
        transitions inside the atmosphere", which is a real design answer, so
        it returns the ceiling rather than raising.
        """
        try:
            return atmosphere.altitude_for_pressure(pressure)
        except ValueError:
            return atmosphere.MAX_ALTITUDE if pressure < 1.0 else 0.0

    def altitude_band(self, design) -> tuple[float, float]:
        """(lowest, highest) predicted transition altitude [m] across criteria.

        The band is the honest headline output.  With one criterion loaded it
        collapses to a point, which is a statement about what has been supplied
        rather than about the physics -- ``len(predict(...)) == 1`` is how a
        caller detects that.
        """
        altitudes = [p.transition_altitude for p in self.predict(design)]
        return min(altitudes), max(altitudes)


# ---------------------------------------------------------------------------
# side loads
# ---------------------------------------------------------------------------


def side_load_estimate(
    *,
    design,
    chamber_pressure: float,
    ambient_pressure: float,
    asymmetry_fraction: float,
) -> dict[str, float]:
    """ORDER-OF-MAGNITUDE side load during transition [N].  Read the warning.

    This is not a prediction.  It is the product of a pressure difference, an
    area, and a number you supply for how asymmetric the separation line is --
    and that last number is the whole physics.  A real side-load estimate needs
    the unsteady separation-line motion, which is a dedicated unsteady CFD or
    experimental campaign, not an algebraic expression.

    ``asymmetry_fraction`` has **no default** on purpose.  Every value it could
    default to would be an invented coefficient, and the resulting number would
    look like a prediction.  Making the caller choose it forces the assumption
    into the caller's own code where a reader can see it.

    Returns
    -------
    dict
        ``side_load`` [N], plus the quantities that produced it so the estimate
        can be sanity-checked by hand, and ``warning``-style metadata.

    References
    ----------
    For what a real treatment looks like: Genin, C. and Stark, R., "Side Loads
    in Subscale Dual Bell Nozzles", Journal of Propulsion and Power, Vol. 27,
    No. 4, 2011, pp. 828-837.
    """
    if not 0.0 <= asymmetry_fraction <= 1.0:
        raise ValueError("asymmetry_fraction must lie in [0, 1]")
    if chamber_pressure <= 0.0 or ambient_pressure <= 0.0:
        raise ValueError("pressures [Pa] must be > 0")

    p_wall = float(design.wall_pressure_ratio()[0]) * chamber_pressure
    radius = float(design.extension.y[-1])
    area = math.pi * radius**2
    delta_p = abs(ambient_pressure - p_wall)
    return {
        "side_load": asymmetry_fraction * delta_p * area,
        "delta_pressure": delta_p,
        "reference_area": area,
        "asymmetry_fraction": asymmetry_fraction,
        "order_of_magnitude_only": 1.0,
    }
