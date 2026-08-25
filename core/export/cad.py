"""CAD export: STEP through CadQuery, when CadQuery is installed.

CadQuery is an optional extra (CLAUDE.md, Stack), so this module imports it
lazily and, if it is missing, says so with the install command rather than
failing on import and taking the whole package down with it.

IGES is deliberately not hand-rolled here.  A conforming IGES file means
fixed-column 80-character records and a rational B-spline entity (type 126)
whose parameter layout I am not going to reproduce from memory -- that is
exactly the sort of guessing rule 3 exists to stop.  The B-spline *definition*
you would put in one is written by :func:`core.export.points.write_spline` as
knots, coefficients and degree, which is the same information in a form that
cannot be silently malformed.  If a true IGES file is genuinely needed, say so
and it can go through OpenCASCADE's own writer rather than a hand-rolled one.
"""

from __future__ import annotations

import pathlib

import numpy as np

from core.contours.base import Contour

__all__ = ["write_step", "cadquery_available", "revolved_solid"]

_INSTALL_HINT = (
    "CadQuery is not installed. It is an optional extra: "
    "pip install cadquery  (or: pip install -e \".[cad]\" from the repo root)"
)


def cadquery_available() -> bool:
    """Whether STEP export can run in this environment."""
    try:
        import cadquery  # noqa: F401
    except Exception:  # pragma: no cover - depends on the environment
        return False
    return True


def revolved_solid(contour: Contour, *, close_ends: bool = True):
    """Build the nozzle as a solid of revolution (a CadQuery ``Workplane``).

    The contour is the inner wall; the solid is the volume it encloses about
    the axis, which is what a CFD or CAD consumer means by "the nozzle" -- not
    a shell of some invented thickness.  Giving it a wall thickness is a design
    decision this library has no basis to make.
    """
    try:
        import cadquery as cq
    except Exception as exc:  # pragma: no cover - depends on the environment
        raise ImportError(_INSTALL_HINT) from exc

    points = [(float(x), float(y)) for x, y in zip(contour.x, contour.y)]
    workplane = cq.Workplane("XZ").moveTo(*points[0]).spline(points[1:])
    if close_ends:
        workplane = (
            workplane.lineTo(points[-1][0], 0.0).lineTo(points[0][0], 0.0).close()
        )
    return workplane.revolve(360.0, (0, 0, 0), (1, 0, 0))


def write_step(contour: Contour, path: str | pathlib.Path) -> pathlib.Path:
    """Write the revolved contour as a STEP file [m].

    Raises
    ------
    ImportError
        If CadQuery is not installed, with the install command.
    """
    try:
        import cadquery as cq
    except Exception as exc:  # pragma: no cover - depends on the environment
        raise ImportError(_INSTALL_HINT) from exc

    path = pathlib.Path(path)
    solid = revolved_solid(contour)
    cq.exporters.export(solid, str(path))
    return path


def contour_as_polyline_3d(contour: Contour, *, n_angles: int = 1) -> np.ndarray:
    """The contour as 3-D points on the surface of revolution [m].

    ``n_angles = 1`` gives the meridian curve itself, which is what a 2-D
    axisymmetric mesher wants; larger values sweep it round for a quick look at
    the surface without needing CAD at all.
    """
    if n_angles < 1:
        raise ValueError("n_angles must be >= 1")
    angles = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False)
    out = np.empty((n_angles * len(contour), 3))
    for i, angle in enumerate(angles):
        block = out[i * len(contour) : (i + 1) * len(contour)]
        block[:, 0] = contour.x
        block[:, 1] = contour.y * np.cos(angle)
        block[:, 2] = contour.y * np.sin(angle)
    return out
