"""The node type shared by every part of the MOC, and the sign conventions.

Conventions fixed here and relied on everywhere downstream
-----------------------------------------------------------
* x runs downstream, y is distance from the axis of symmetry (y >= 0).  All
  lengths in m, all angles in rad.
* theta is the flow angle measured from the axis, positive turning away from
  the axis.
* The **C+** characteristic leaves a point in the direction ``theta + mu``
  (up and downstream, towards the wall).  The **C-** characteristic leaves in
  the direction ``theta - mu`` (down and downstream, towards the axis).
* The quantity transported along C+ is ``j_plus = nu - theta``; along C- it is
  ``j_minus = nu + theta``.  In *planar* flow both are constants -- the
  familiar Riemann invariants.  In axisymmetric flow they are not, and the
  compatibility equations in :mod:`core.moc.unit_process` say by how much.

The pairing above is the one thing in the whole MOC that is easiest to get
backwards, so it is worth stating why it is this way round and not the other.
Take a Prandtl-Meyer fan on a wall that turns *away* from the flow: the fan's
Mach waves leave the corner at ``theta + mu`` (they are C+ lines), the flow
turns to theta = -D while nu grows to nu_1 + D, and the combination that is
unchanged between upstream and downstream is ``theta + nu``.  That combination
is therefore the one carried along the family that *crosses* the fan, which is
C-.  Hence j_minus = nu + theta on C-, and j_plus = nu - theta on C+.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from core import gasdynamics as gd

__all__ = ["FlowPoint"]


@dataclass(frozen=True)
class FlowPoint:
    """One node of the characteristic mesh.

    Carries its own ``gamma`` so that nu <-> M conversions are always done with
    the gas the point was built for; a mesh mixing two gammas is then a type
    error waiting to happen rather than a silent wrong answer.

    Attributes
    ----------
    x, y : float
        Position [m].  y is the distance from the axis, never negative.
    theta : float
        Flow angle from the axis [rad].
    nu : float
        Prandtl-Meyer angle [rad].
    mach : float
        Mach number [-], consistent with ``nu`` to solver tolerance.
    gamma : float
        Ratio of specific heats [-].
    """

    x: float
    y: float
    theta: float
    nu: float
    mach: float
    gamma: float

    @classmethod
    def from_mach(
        cls, x: float, y: float, theta: float, mach: float, gamma: float
    ) -> "FlowPoint":
        """Build a node from M, deriving nu."""
        return cls(
            float(x),
            float(y),
            float(theta),
            float(gd.prandtl_meyer(mach, gamma)),
            float(mach),
            float(gamma),
        )

    @classmethod
    def from_nu(
        cls,
        x: float,
        y: float,
        theta: float,
        nu: float,
        gamma: float,
        *,
        guess: float | None = None,
    ) -> "FlowPoint":
        """Build a node from nu, inverting for M.

        ``guess`` seeds the Prandtl-Meyer inverse; the MOC corrector passes the
        previous iterate, which is almost always within a percent.
        """
        mach = gd.mach_from_prandtl_meyer(nu, gamma, guess=guess).value
        return cls(float(x), float(y), float(theta), float(nu), float(mach), float(gamma))

    # -- derived quantities -------------------------------------------------

    @property
    def mu(self) -> float:
        """Mach angle [rad]."""
        return math.asin(1.0 / self.mach)

    @property
    def alpha_plus(self) -> float:
        """Direction of the C+ characteristic, theta + mu [rad]."""
        return self.theta + self.mu

    @property
    def alpha_minus(self) -> float:
        """Direction of the C- characteristic, theta - mu [rad]."""
        return self.theta - self.mu

    @property
    def j_plus(self) -> float:
        """nu - theta [rad]: the quantity transported along C+."""
        return self.nu - self.theta

    @property
    def j_minus(self) -> float:
        """nu + theta [rad]: the quantity transported along C-."""
        return self.nu + self.theta

    def source_coefficient(self, *, delta: int = 1) -> float:
        """The axisymmetric source coefficient sin(mu) sin(theta) / y [1/m].

        This is the entire difference between planar and axisymmetric MOC.  It
        is singular on the axis, which is why the unit processes evaluate it at
        the *mean state* of a characteristic segment rather than averaging its
        endpoint values -- see :mod:`core.moc.unit_process`.

        ``delta`` is 1 for axisymmetric flow and 0 for planar.
        """
        if delta == 0:
            return 0.0
        return math.sin(self.mu) * math.sin(self.theta) / self.y

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            "FlowPoint(x=%.6g, y=%.6g, theta=%.6gdeg, nu=%.6gdeg, M=%.6g)"
            % (
                self.x,
                self.y,
                math.degrees(self.theta),
                math.degrees(self.nu),
                self.mach,
            )
        )
