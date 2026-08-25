"""SU2 export: a Gmsh geometry script plus a matching .cfg template.

What this writes, and why in this form
--------------------------------------
SU2 consumes a *mesh*, not a geometry, so "SU2-ready geometry" means the two
files that get you to one without hand work:

``<name>.geo``
    A Gmsh script that builds the axisymmetric half-domain -- axis, throat
    inlet plane, the contour as a spline through its points, and the exit --
    with physical groups named to match the markers in the .cfg.  Meshed with
    ``gmsh -2 name.geo -format su2 -o name.su2``.

``<name>.cfg``
    An SU2 configuration with those marker names already wired in, the
    axisymmetric flag set, and the gas properties taken from the contour.

The .cfg is a **template**, and the fields it cannot know are written as
explicit ``TODO`` values rather than plausible defaults: chamber pressure and
temperature, ambient conditions, and the turbulence model choice are yours.  A
config that runs with invented boundary conditions is the worst possible
output, because it produces a converged answer to a question nobody asked.

Marker names are fixed here rather than parameterised so that the two files
cannot drift apart:

    ==============  ==================================================
    NOZZLE_WALL     the contour
    AXIS            the symmetry axis, y = 0
    INLET           the throat plane, x = 0
    OUTLET          the exit plane
    ==============  ==================================================

Verify the key names against your SU2 version before running: the config
schema is stable across v7 and v8 for everything used here, but SU2 renames
options occasionally and this file has been written from the v7/v8 vocabulary
rather than probed against a local install.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

import numpy as np

from core.contours.base import Contour

__all__ = ["SU2Case", "write_su2_case", "write_geo", "write_cfg"]

WALL_MARKER = "NOZZLE_WALL"
AXIS_MARKER = "AXIS"
INLET_MARKER = "INLET"
OUTLET_MARKER = "OUTLET"


@dataclass(frozen=True)
class SU2Case:
    """The files written for one contour, and the command that meshes them."""

    geo: pathlib.Path
    cfg: pathlib.Path
    mesh_command: str

    def files(self) -> tuple[pathlib.Path, pathlib.Path]:
        return self.geo, self.cfg


def write_su2_case(
    contour: Contour,
    directory: str | pathlib.Path,
    *,
    name: str | None = None,
    wall_spacing: float | None = None,
    coarse_spacing: float | None = None,
    plenum_length: float = 0.0,
) -> SU2Case:
    """Write ``<name>.geo`` and ``<name>.cfg`` for a contour.

    Parameters
    ----------
    contour : Contour
    directory : path
        Written here; created if missing.
    name : str, optional
        Case name; defaults to the contour's own name, sanitised.
    wall_spacing, coarse_spacing : float, optional
        Target mesh sizes [m] at the wall and on the axis.  Defaults are
        R_t/60 and R_t/12 -- adequate for a first inviscid look and nowhere
        near enough for a RANS boundary layer, which needs a proper
        near-wall layer.  The .geo says so where it sets them.
    plenum_length : float
        Length [m] of straight duct to prepend upstream of the throat plane.
        Zero puts the inlet on the throat, which is what a contour-only case
        wants; a positive value gives the solver somewhere to impose a
        stagnation inlet away from the sonic line.
    """
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    case = _sanitise(name or contour.name)
    r_t = contour.throat_radius
    geo = write_geo(
        contour,
        directory / f"{case}.geo",
        wall_spacing=wall_spacing if wall_spacing is not None else r_t / 60.0,
        coarse_spacing=coarse_spacing if coarse_spacing is not None else r_t / 12.0,
        plenum_length=plenum_length,
    )
    cfg = write_cfg(contour, directory / f"{case}.cfg", mesh_filename=f"{case}.su2")
    return SU2Case(
        geo=geo,
        cfg=cfg,
        mesh_command=f"gmsh -2 {geo.name} -format su2 -o {case}.su2",
    )


def write_geo(
    contour: Contour,
    path: str | pathlib.Path,
    *,
    wall_spacing: float,
    coarse_spacing: float,
    plenum_length: float = 0.0,
) -> pathlib.Path:
    """Write the Gmsh geometry script for the axisymmetric half-domain."""
    path = pathlib.Path(path)
    x = np.asarray(contour.x, dtype=float)
    y = np.asarray(contour.y, dtype=float)
    x0 = float(x[0]) - float(plenum_length)

    lines: list[str] = [
        "// BELLWETHER -> Gmsh -> SU2",
        f"// contour: {contour.name}",
        f"// area ratio: {contour.area_ratio:.6g}   throat radius: "
        f"{contour.throat_radius:.6g} m   gamma: {contour.gamma:.6g}",
        "// Axisymmetric half-domain: the axis is y = 0 and SU2 revolves it.",
        "//",
        "// Mesh sizing below is a starting point for an inviscid run.  A RANS",
        "// case needs a real near-wall layer -- add a boundary layer field or",
        "// extrude one -- because a uniform size at the wall will not resolve",
        "// the separation this project exists to predict.",
        "",
        f"lc_wall = {wall_spacing:.9g};",
        f"lc_axis = {coarse_spacing:.9g};",
        "",
    ]

    tag = 1
    wall_tags: list[int] = []
    for xi, yi in zip(x, y):
        lines.append(f"Point({tag}) = {{{xi:.12g}, {yi:.12g}, 0, lc_wall}};")
        wall_tags.append(tag)
        tag += 1

    axis_inlet = tag
    lines.append(f"Point({tag}) = {{{x0:.12g}, 0, 0, lc_axis}};")
    tag += 1
    axis_outlet = tag
    lines.append(f"Point({tag}) = {{{float(x[-1]):.12g}, 0, 0, lc_axis}};")
    tag += 1

    inlet_wall = wall_tags[0]
    if plenum_length > 0.0:
        lines.append(
            f"Point({tag}) = {{{x0:.12g}, {float(y[0]):.12g}, 0, lc_wall}};"
        )
        inlet_wall = tag
        tag += 1

    lines.append("")
    spline_ids = ", ".join(str(t) for t in wall_tags)
    lines.append(f"Spline(1) = {{{spline_ids}}};              // {WALL_MARKER}")
    lines.append(f"Line(2) = {{{wall_tags[-1]}, {axis_outlet}}};   // {OUTLET_MARKER}")
    lines.append(f"Line(3) = {{{axis_outlet}, {axis_inlet}}};      // {AXIS_MARKER}")
    if plenum_length > 0.0:
        lines.append(f"Line(4) = {{{axis_inlet}, {inlet_wall}}};      // {INLET_MARKER}")
        lines.append(f"Line(5) = {{{inlet_wall}, {wall_tags[0]}}};    // {WALL_MARKER}")
        loop = "1, 2, 3, 4, 5"
        wall_curves = "1, 5"
        inlet_curves = "4"
    else:
        lines.append(f"Line(4) = {{{axis_inlet}, {wall_tags[0]}}};    // {INLET_MARKER}")
        loop = "1, 2, 3, 4"
        wall_curves = "1"
        inlet_curves = "4"

    lines += [
        "",
        f"Curve Loop(1) = {{{loop}}};",
        "Plane Surface(1) = {1};",
        "",
        f'Physical Curve("{WALL_MARKER}") = {{{wall_curves}}};',
        f'Physical Curve("{OUTLET_MARKER}") = {{2}};',
        f'Physical Curve("{AXIS_MARKER}") = {{3}};',
        f'Physical Curve("{INLET_MARKER}") = {{{inlet_curves}}};',
        'Physical Surface("FLUID") = {1};',
        "",
        "Mesh.MshFileVersion = 2.2;",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_cfg(
    contour: Contour, path: str | pathlib.Path, *, mesh_filename: str
) -> pathlib.Path:
    """Write the SU2 configuration template for an axisymmetric RANS case."""
    path = pathlib.Path(path)
    text = f"""%
% BELLWETHER -> SU2, axisymmetric nozzle case
% contour     : {contour.name}
% area ratio  : {contour.area_ratio:.6g}
% throat R_t  : {contour.throat_radius:.6g} m
% length      : {contour.length:.6g} m ({contour.length / contour.throat_radius:.4g} R_t)
% exit angle  : {np.degrees(contour.exit_angle):.4g} deg
%
% Fields marked TODO have no defensible default and are left for you.  Filling
% them with plausible numbers would give a converged solution to a question
% nobody asked, which is worse than a config that refuses to run.
%

SOLVER= RANS
KIND_TURB_MODEL= SST
MATH_PROBLEM= DIRECT
RESTART_SOL= NO
AXISYMMETRIC= YES

% ---------------- gas ----------------
FLUID_MODEL= IDEAL_GAS
GAMMA_VALUE= {contour.gamma:.10g}
GAS_CONSTANT= TODO_specific_gas_constant_J_per_kgK

% ---------------- freestream / initialisation ----------------
% Set from the chamber state; the inlet below is what actually drives the run.
MACH_NUMBER= TODO_initialisation_mach
FREESTREAM_PRESSURE= TODO_ambient_Pa
FREESTREAM_TEMPERATURE= TODO_ambient_K
REYNOLDS_LENGTH= {contour.throat_radius:.10g}

% ---------------- boundary conditions ----------------
% Total-conditions inlet at the throat plane, static-pressure outlet.
MARKER_INLET= ( {INLET_MARKER}, TODO_total_T_K, TODO_total_p_Pa, 1.0, 0.0, 0.0 )
INLET_TYPE= TOTAL_CONDITIONS
MARKER_OUTLET= ( {OUTLET_MARKER}, TODO_back_pressure_Pa )
MARKER_HEATFLUX= ( {WALL_MARKER}, 0.0 )
MARKER_SYM= ( {AXIS_MARKER} )

MARKER_PLOTTING= ( {WALL_MARKER} )
MARKER_MONITORING= ( {WALL_MARKER} )

% ---------------- numerics ----------------
NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES
CFL_NUMBER= 2.0
CFL_ADAPT= YES
CFL_ADAPT_PARAM= ( 0.1, 2.0, 1.0, 100.0 )
ITER= 20000

CONV_NUM_METHOD_FLOW= ROE
MUSCL_FLOW= YES
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN
VENKAT_LIMITER_COEFF= 0.05
TIME_DISCRE_FLOW= EULER_IMPLICIT

CONV_NUM_METHOD_TURB= SCALAR_UPWIND
MUSCL_TURB= NO
TIME_DISCRE_TURB= EULER_IMPLICIT

LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ERROR= 1E-6
LINEAR_SOLVER_ITER= 10

% ---------------- convergence ----------------
CONV_FIELD= RMS_DENSITY
CONV_RESIDUAL_MINVAL= -9
CONV_STARTITER= 100

% ---------------- files ----------------
MESH_FILENAME= {mesh_filename}
MESH_FORMAT= SU2
SOLUTION_FILENAME= solution_flow.dat
TABULAR_FORMAT= CSV
CONV_FILENAME= history
VOLUME_FILENAME= flow
SURFACE_FILENAME= surface_flow
OUTPUT_WRT_FREQ= 500
SCREEN_OUTPUT= ( INNER_ITER, RMS_DENSITY, RMS_ENERGY, LIFT, DRAG )
"""
    path.write_text(text, encoding="utf-8")
    return path


def _sanitise(name: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_") else "_" for c in name)
