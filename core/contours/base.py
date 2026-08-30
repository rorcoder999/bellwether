"""The contour type every family produces and every exporter consumes.

One type, one export interface -- CLAUDE.md's hard requirement from phase 1 is
that every contour leaves as a point cloud, a spline definition, and an
SU2-ready geometry with a matching .cfg.  That only stays true if the families
cannot invent their own shapes, so this is the single representation.

A contour is the *wall*, from the throat plane (x = 0, y = R_t) to the exit.
Upstream of the throat is not a contour concern: the convergent section does
not set performance and is not what the CFD resolves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

__all__ = ["Contour"]


@dataclass(frozen=True)
class Contour:
    """A nozzle wall: coordinates, provenance, and optionally the flow on it.

    Attributes
    ----------
    x, y : ndarray
        Wall coordinates [m], x increasing, starting at the throat plane.
    throat_radius : float
        R_t [m].  Stored rather than read off ``y[0]`` because a contour can be
        resampled or truncated and the reference must not move with it.
    gamma : float
        Ratio of specific heats the contour was designed for [-].
    name : str
        Short label, used for exported filenames and CFD marker comments.
    mach : ndarray or None
        Wall Mach number, where a flow solution exists.  ``None`` for the
        closed-form families: a Rao parabola is a *shape*, and pretending to
        know the wall Mach on it without solving the flow would be exactly the
        kind of plausible invention rule 3 forbids.
    metadata : mapping
        Design inputs, kept with the geometry so an exported file can say what
        it came from.
    """

    x: np.ndarray
    y: np.ndarray
    throat_radius: float
    gamma: float
    name: str = "contour"
    mach: np.ndarray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.x.shape != self.y.shape:
            raise ValueError("x and y must have the same shape")
        if self.x.size < 2:
            raise ValueError("a contour needs at least two points")
        if not np.all(np.diff(self.x) > 0.0):
            raise ValueError("contour x must increase monotonically")
        if np.any(self.y <= 0.0):
            raise ValueError("contour y must be positive everywhere")
        if self.throat_radius <= 0.0:
            raise ValueError("throat_radius [m] must be > 0")
        if self.mach is not None and self.mach.shape != self.x.shape:
            raise ValueError("mach must match the coordinate arrays")

    @classmethod
    def from_nodes(
        cls,
        nodes,
        throat_radius: float,
        *,
        name: str = "moc-wall",
        metadata: Mapping[str, Any] | None = None,
    ) -> "Contour":
        """Build a contour from MOC wall nodes, keeping their flow state.

        The bridge from :mod:`core.moc` into the contour/export world: unlike
        the closed-form families, a MOC wall arrives with a solved flow on it,
        so ``mach`` is populated here and stays populated through export.
        """
        return cls(
            x=np.array([p.x for p in nodes]),
            y=np.array([p.y for p in nodes]),
            throat_radius=float(throat_radius),
            gamma=float(nodes[0].gamma),
            name=name,
            mach=np.array([p.mach for p in nodes]),
            metadata=dict(metadata or {"family": "moc"}),
        )

    def __len__(self) -> int:
        return int(self.x.size)

    # -- derived geometry ---------------------------------------------------

    @property
    def area_ratio(self) -> float:
        """Exit area over throat area, epsilon [-]."""
        return float((self.y[-1] / self.throat_radius) ** 2)

    @property
    def length(self) -> float:
        """Axial length from the throat plane to the exit [m]."""
        return float(self.x[-1] - self.x[0])

    @property
    def exit_radius(self) -> float:
        return float(self.y[-1])

    @property
    def wall_angle(self) -> np.ndarray:
        """Local wall slope angle [rad], from the geometry itself.

        Central differences via ``np.gradient``, so it is the angle of the
        curve as exported rather than whatever the family thought it was
        drawing -- which is the version a mesher will see.
        """
        return np.arctan2(np.gradient(self.y, self.x), 1.0)

    @property
    def exit_angle(self) -> float:
        """Wall angle at the exit [rad]."""
        return float(self.wall_angle[-1])

    @property
    def max_wall_angle(self) -> float:
        return float(np.max(self.wall_angle))

    def divergence_loss(self, area_ratio: float | None = None) -> float:
        """Divergence efficiency lambda [-], from the actual wall angle.

        For a conical nozzle this reduces to Rao's (1 + cos alpha)/2, but it is
        computed from the contour's own wall angle rather than from a nominal
        half-angle, which is the whole point of having the geometry: a bell and
        a cone of the same area ratio do not lose the same momentum.

        Parameters
        ----------
        area_ratio : float, optional
            Evaluate at this area ratio instead of at the exit.  This matters
            for a **separated** nozzle: the flow leaves the wall upstream of
            the exit, so the momentum it keeps is set by the wall angle where
            it separated, not by the geometric exit angle.  Crediting a
            separated bell with its exit angle flatters it enough to reverse a
            comparison -- it made an over-expanded fixed nozzle appear to beat
            a dual bell at sea level, which is the opposite of the truth.

        This is the geometric divergence factor only.  Boundary-layer and
        kinetic losses are handled in :mod:`core.performance`, and are not
        modelled -- they are supplied.
        """
        if area_ratio is None:
            angle = self.exit_angle
        else:
            radius = self.throat_radius * math.sqrt(float(area_ratio))
            radius = min(max(radius, float(self.y[0])), float(self.y[-1]))
            angle = float(np.interp(radius, self.y, self.wall_angle))
        return 0.5 * (1.0 + float(np.cos(angle)))

    # -- manipulation -------------------------------------------------------

    def resample(self, n: int) -> "Contour":
        """Resample to ``n`` points, even in arc length.

        Even in arc length rather than in x: a mesher wants points where the
        curvature is, and a nozzle's curvature is all near the throat.
        """
        s = np.concatenate(
            [[0.0], np.cumsum(np.hypot(np.diff(self.x), np.diff(self.y)))]
        )
        targets = np.linspace(0.0, s[-1], n)
        return Contour(
            x=np.interp(targets, s, self.x),
            y=np.interp(targets, s, self.y),
            throat_radius=self.throat_radius,
            gamma=self.gamma,
            name=self.name,
            mach=None if self.mach is None else np.interp(targets, s, self.mach),
            metadata=dict(self.metadata),
        )

    def truncate(self, length_fraction: float) -> "Contour":
        """Cut the contour to a fraction of its length -- how a TIC is made.

        A truncated ideal contour is exactly this operation applied to an ideal
        contour, and dual-bell base nozzles are usually TIC, so it lives on the
        base type rather than in one family.
        """
        if not 0.0 < length_fraction <= 1.0:
            raise ValueError("length_fraction must lie in (0, 1]")
        if length_fraction == 1.0:
            return self
        x_cut = self.x[0] + length_fraction * self.length
        keep = self.x <= x_cut
        if keep.sum() < 2:
            raise ValueError("truncation left fewer than two points")
        xs = np.append(self.x[keep], x_cut)
        ys = np.append(self.y[keep], np.interp(x_cut, self.x, self.y))
        mach = None
        if self.mach is not None:
            mach = np.append(self.mach[keep], np.interp(x_cut, self.x, self.mach))
        meta = dict(self.metadata)
        meta["truncated_from"] = self.name
        meta["length_fraction"] = length_fraction
        return Contour(
            x=xs,
            y=ys,
            throat_radius=self.throat_radius,
            gamma=self.gamma,
            name=f"{self.name}-tic{int(round(length_fraction * 100))}",
            mach=mach,
            metadata=meta,
        )

    def summary(self) -> dict[str, Any]:
        """The numbers worth printing next to a contour."""
        return {
            "name": self.name,
            "points": len(self),
            "area_ratio": self.area_ratio,
            "length_over_rt": self.length / self.throat_radius,
            "exit_angle_deg": float(np.degrees(self.exit_angle)),
            "max_wall_angle_deg": float(np.degrees(self.max_wall_angle)),
            "divergence_loss": self.divergence_loss(),
        }
