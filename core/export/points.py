"""Point-cloud and spline export, and reading them back.

Two of the three formats CLAUDE.md requires of every contour live here.  Both
round-trip: a contour written and read back must be the same contour, which the
test suite checks, because an export that silently loses the throat radius or
the gamma it was designed for is worse than no export.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np
from scipy.interpolate import splev, splrep

from core.contours.base import Contour

__all__ = ["write_csv", "read_csv", "write_spline", "read_spline", "spline_of"]

_HEADER_PREFIX = "# "


def write_csv(contour: Contour, path: str | pathlib.Path) -> pathlib.Path:
    """Write the contour as a commented CSV point cloud [m].

    The header carries the design metadata as ``# key = value`` lines so the
    file explains itself on a meshing machine that has never seen this repo,
    and :func:`read_csv` parses them back.
    """
    path = pathlib.Path(path)
    lines = [
        f"{_HEADER_PREFIX}BELLWETHER contour point cloud",
        f"{_HEADER_PREFIX}units = m (SI throughout)",
        f"{_HEADER_PREFIX}name = {contour.name}",
        f"{_HEADER_PREFIX}throat_radius = {_repr(contour.throat_radius)}",
        f"{_HEADER_PREFIX}gamma = {_repr(contour.gamma)}",
        f"{_HEADER_PREFIX}area_ratio = {_repr(contour.area_ratio)}",
    ]
    for key, value in contour.metadata.items():
        lines.append(f"{_HEADER_PREFIX}{key} = {_repr(value)}")

    has_mach = contour.mach is not None
    lines.append("x,y" + (",mach" if has_mach else ""))
    for i in range(len(contour)):
        row = f"{_repr(contour.x[i])},{_repr(contour.y[i])}"
        if has_mach:
            row += f",{_repr(contour.mach[i])}"
        lines.append(row)

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _repr(value: Any) -> str:
    """repr() that survives numpy scalars.

    numpy 2 reprs a float64 as ``np.float64(0.05)``, which is not a number any
    reader will parse.  Everything numeric is coerced to a Python float first,
    whose repr round-trips exactly.
    """
    if isinstance(value, (np.floating, float)):
        return repr(float(value))
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return repr(int(value))
    if isinstance(value, (tuple, list, np.ndarray)):
        return "[" + ", ".join(_repr(v) for v in value) + "]"
    return repr(value)


def read_csv(path: str | pathlib.Path) -> Contour:
    """Read a contour written by :func:`write_csv`."""
    path = pathlib.Path(path)
    meta: dict[str, Any] = {}
    xs, ys, machs = [], [], []
    columns: list[str] = []

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(_HEADER_PREFIX.strip()):
            body = line.lstrip("#").strip()
            if "=" in body:
                key, _, value = body.partition("=")
                meta[key.strip()] = _literal(value.strip())
            continue
        if not columns:
            columns = [c.strip() for c in line.split(",")]
            continue
        parts = line.split(",")
        xs.append(float(parts[0]))
        ys.append(float(parts[1]))
        if len(parts) > 2:
            machs.append(float(parts[2]))

    for required in ("throat_radius", "gamma"):
        if required not in meta:
            raise ValueError(f"{path} has no '{required}' header line")

    known = {"name", "throat_radius", "gamma", "area_ratio"}
    return Contour(
        x=np.array(xs),
        y=np.array(ys),
        throat_radius=float(meta["throat_radius"]),
        gamma=float(meta["gamma"]),
        name=str(meta.get("name", path.stem)),
        mach=np.array(machs) if machs else None,
        metadata={k: v for k, v in meta.items() if k not in known},
    )


def _literal(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            continue
    return text.strip("'\"")


def spline_of(contour: Contour, *, smoothing: float = 0.0, degree: int = 3):
    """Fit a B-spline y(x) to the contour.

    Interpolating by default (``smoothing = 0``): a nozzle contour is a
    designed curve, not measured data, so smoothing it would be discarding the
    design rather than removing noise.
    """
    if len(contour) <= degree:
        raise ValueError(
            "need more than %d points to fit a degree-%d spline" % (degree, degree)
        )
    return splrep(contour.x, contour.y, s=smoothing, k=degree)


def write_spline(
    contour: Contour,
    path: str | pathlib.Path,
    *,
    smoothing: float = 0.0,
    degree: int = 3,
) -> pathlib.Path:
    """Write the contour as a B-spline definition (JSON).

    Knots, coefficients and degree, which is what a CAD system or a mesher
    wants when it asks for "the curve" rather than a list of points.  The
    fitted curve's maximum deviation from the original points is written into
    the file as ``max_fit_error``, so nobody has to take the fit on trust.
    """
    path = pathlib.Path(path)
    knots, coeffs, k = spline_of(contour, smoothing=smoothing, degree=degree)
    fitted = splev(contour.x, (knots, coeffs, k))
    payload = {
        "format": "bellwether-bspline-1",
        "units": "m",
        "name": contour.name,
        "throat_radius": contour.throat_radius,
        "gamma": contour.gamma,
        "area_ratio": contour.area_ratio,
        "degree": int(k),
        "knots": [float(v) for v in knots],
        "coefficients": [float(v) for v in coeffs],
        "x_range": [float(contour.x[0]), float(contour.x[-1])],
        "max_fit_error": float(np.max(np.abs(fitted - contour.y))),
        "metadata": {k2: _jsonable(v) for k2, v in contour.metadata.items()},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def read_spline(path: str | pathlib.Path, *, n_points: int = 400) -> Contour:
    """Rebuild a contour by evaluating a spline written by :func:`write_spline`."""
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if payload.get("format") != "bellwether-bspline-1":
        raise ValueError("not a bellwether spline file: %s" % path)
    knots = np.array(payload["knots"])
    coeffs = np.array(payload["coefficients"])
    degree = int(payload["degree"])
    x0, x1 = payload["x_range"]
    xs = np.linspace(x0, x1, n_points)
    return Contour(
        x=xs,
        y=np.asarray(splev(xs, (knots, coeffs, degree))),
        throat_radius=float(payload["throat_radius"]),
        gamma=float(payload["gamma"]),
        name=str(payload["name"]),
        metadata=payload.get("metadata", {}),
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    return str(value)
