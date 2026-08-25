"""The ideal (uniform-exit) contour and its truncation to a TIC.

Status: **not implemented**, and blocked on two things that are worth stating
precisely rather than leaving as a TODO, because both were found by measurement
in phase 2 rather than assumed.

Blocker 1 -- the design closure
-------------------------------
An ideal contour is the wall that turns the flow to exactly uniform, parallel
exit flow.  Marching the mesh with a wall condition does not produce it.  A
designed wall node has four unknowns (x, y, theta, nu) and three equations: it
lies on the C+ characteristic from the interior node, it lies on the streamline
continued from the previous wall node, and the C+ compatibility relation ties
nu to theta.  The fourth condition is the design intent, and it is global.

The discrete wave-cancellation closure -- set theta at the wall to the flow
angle arriving on the C+ characteristic, which is exact in planar flow and
reproduces the textbook minimum-length nozzle there -- was implemented and
measured (see :func:`core.moc.unit_process.wall_point_cancelling`).  In
axisymmetric flow it makes the wall angle decay *asymptotically* instead of
reaching zero at a finite station, so the contour never closes: the same
geometry gives 82 R_t of length if you stop at a 3 degree wall angle and 172
R_t if you stop at 0.2 degrees.  A contour whose length is set by the tolerance
you stopped it at is not an ideal contour.

The correct construction prescribes the exit: the final C- characteristic is a
straight line across uniform flow, and the contour is built from it backwards.
That is what belongs here.

Blocker 2 -- the start line
---------------------------
Any MOC contour inherits the transonic start line, and Sauer's series is not
adequate for the throat curvatures a real bell uses.  The start line has to
span the throat radius, and the perturbation it reaches goes as

    u' ~ sqrt(2 / ((gamma + 1) R_tc/R_t))

so R_tc/R_t = 0.382 -- Rao's own value -- needs the series out to u' ~ 2.4,
which is meaningless for a small-disturbance solution.  Measured: R_tc/R_t = 2
needs u' = 1.05, R_tc/R_t = 10 needs 0.13, and only above about 40 does it stay
under 0.15.  :class:`core.moc.initial_line.SauerTransonic` refuses to build a
start line beyond that rather than returning a plausible one.

So this module needs the Kliegel-Levine coefficients before it can produce a
contour at a realistic throat curvature -- see
:class:`core.moc.initial_line.KliegelLevineTransonic` for the exact citation.

What works today without either blocker
---------------------------------------
* :mod:`core.contours.conical` and :mod:`core.contours.rao` are closed form and
  complete, and Rao is the family the dual-bell base nozzle usually is anyway.
* :func:`core.contours.base.Contour.truncate` already implements the
  truncation half of TIC -- it needs an ideal contour to truncate, not new code.
* :func:`core.moc.wall.analyse_nozzle` solves the flow in any *prescribed*
  contour, so a Rao bell can be run through the MOC to get its wall Mach and
  pressure distribution for the CFD comparison.
"""

from __future__ import annotations

from core.contours.base import Contour

__all__ = ["ideal_contour", "truncated_ideal_contour"]

_MESSAGE = (
    "The ideal contour needs the exit-characteristic construction (the "
    "wave-cancellation closure does not terminate at finite length -- see this "
    "module's docstring for the measurements) and, at realistic throat "
    "curvature, the Kliegel-Levine transonic coefficients. Use "
    "core.contours.rao for a bell today, or core.moc.wall.analyse_nozzle to "
    "solve the flow in a prescribed contour."
)


def ideal_contour(**kwargs) -> Contour:
    """NOT IMPLEMENTED -- see the module docstring for why, and what is needed."""
    raise NotImplementedError(_MESSAGE)


def truncated_ideal_contour(*, length_fraction: float = 0.8, **kwargs) -> Contour:
    """NOT IMPLEMENTED.

    Truncation itself is done: :meth:`core.contours.base.Contour.truncate`.
    What is missing is the ideal contour to apply it to.
    """
    raise NotImplementedError(_MESSAGE)
