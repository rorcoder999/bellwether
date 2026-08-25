# BELLWETHER

A nozzle design workbench: axisymmetric method-of-characteristics contour
generation, comparison across conical / truncated-ideal / Rao-bell / dual-bell
families, separation-based transition prediction, and altitude-swept
performance.

It runs *ahead* of the CFD. One SU2 case is hours; a sweep across inflection
area ratio, extension family and extension length is hundreds of cases. The
workbench surveys that space and hands the surviving candidates — as SU2-ready
geometry — to RANS.

## Status

**Phases 1–2 complete. Phase 3 partly complete: the closed-form families and
the whole export path work; the ideal/TIC contour is blocked on two things
named below.** 514 tests green.

| Phase | Module | State |
|---|---|---|
| 1 | `core/gasdynamics.py` | done |
| 2 | `core/moc/` | done — verified against an exact solution |
| 3 | `core/contours/`, `core/export/` | conical, Rao, export (CSV / B-spline / SU2 .geo+.cfg / STEP) done. `ideal.py` blocked — see below |
| 4 | `core/contours/dualbell.py` | not started |
| 5 | `core/separation.py` | not started |
| 6 | `core/performance.py` | not started |
| 7 | `ui/` | not started |
| 8 | `validation/` | not started |

## Quick start

```bash
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[dev]"
.venv/Scripts/python.exe -m pytest -q
```

`make test` / `make plots` work where GNU make is installed; `.\make.ps1 test`
is the PowerShell equivalent for machines without it.

## What you can do with it today

```python
from core.contours.rao import rao_contour
from core.export import write_csv, write_spline, write_su2_case

bell = rao_contour(throat_radius=0.05, area_ratio=25.0, gamma=1.2,
                   theta_n=radians(30), theta_e=radians(9), percent_length=0.8)
write_su2_case(bell, "runs/")     # bell.geo + bell.cfg, markers already matched
```

At ε = 25 that 80% bell comes out 20.8% shorter than a 15° cone and recovers
1.10% of divergence loss — the right order for the family. `gmsh -2 name.geo
-format su2 -o name.su2` then meshes it, and the `.cfg` already names the same
markers. Fields the library cannot know — chamber conditions, gas constant,
back pressure — are written as literal `TODO` values rather than plausible
defaults, so the case refuses to run until you set them.

## The two things phase 2 found

**The start line decides everything.** The mesh advances by sweeping a C− line
across the C+ characteristics of the previous line. The lowest of those comes
from the previous line's axis node — so on a constant-x start line, the first
C− line does not meet it until it has climbed to ~55% of the wall radius, and
the triangle below gets one characteristic segment instead of a mesh. That gap
is a fixed fraction of the radius and **does not shrink with the node count**.
Measured on conical source flow, where the exact answer is known:

| nodes per line | C− characteristic start | constant-x start |
|---|---|---|
| 20  | 2.49e-4 | 9.75e-3 |
| 40  | 7.19e-5 (×3.5) | 9.34e-3 (×1.04) |
| 80  | 2.14e-5 (×3.4) | 9.15e-3 (×1.02) |
| 160 | 6.83e-6 (×3.1) | 9.05e-3 (×1.01) |

Refining the bad start line 8× buys 8% accuracy. The contours it produces are
smooth, plausible, and wrong by a fixed amount. `tests/test_kernel.py` keeps a
regression guard on this so nobody quietly reintroduces it.

**Designing a contour is not the same march with a different wall condition.**
A designed wall node has four unknowns and three equations; the missing one is
the design intent. The discrete wave-cancellation closure (θ_wall = θ of the
incident characteristic, exact in planar flow) was implemented and measured: it
makes the wall angle decay *asymptotically* rather than reach zero at a finite
station, so the contour length depends on where you stop it — 82 R_t at 3°,
172 R_t at 0.2°, same geometry. That is a real property of the closure. The
finite-length ideal contour needs the exit characteristic prescribed and the
construction run backwards, which is `ideal.py`.

## What phase 3 needs from you

Two pieces of source data, both refused rather than guessed (rule 3):

1. **Rao's θn/θe chart.** `rao_contour` is exact given the two angles, but
   `rao_angles(area_ratio, percent_length)` raises — it needs Sutton & Biblarz
   9th ed. Fig. 3-14 digitised: θn and θe against area ratio at 60/70/80/90/100%
   length, ten points per curve. `rao_angles.__doc__` lists exactly what.
2. **Kliegel–Levine's series coefficients** (AIAA J. 7(7), 1969, eqs. 5–6).
   Without them no MOC contour can be built at a realistic throat curvature:
   the start line has to span the throat radius, and Sauer's perturbation there
   goes as √(2/((γ+1)·R_tc/R_t)), so Rao's own R_tc/R_t = 0.382 would need the
   series out to u′ ≈ 2.4. Measured: R_tc/R_t = 2 needs 1.05, = 10 needs 0.13,
   and only above ~40 does it stay under 0.15. `SauerTransonic` refuses beyond
   that instead of returning a plausible start line.

## What phase 1 gives you

```python
from core import gasdynamics as gd

gd.area_ratio(2.0, 1.4)                                 # 1.6875
gd.mach_from_area_ratio(25.0, 1.2, "supersonic").value  # branch is mandatory
gd.prandtl_meyer(2.0, 1.4)                              # radians, always
gd.characteristic_velocity(1.2, 3500.0, gd.specific_gas_constant(0.022))
```

Two design decisions worth knowing before you build on it:

**The area-Mach inverse will not guess a branch.** `branch="subsonic"` or
`"supersonic"` is a required positional argument. Both roots are physical and
they crowd together near the throat, where `dAR/dM -> 0`; a solver that picks
for you is a solver that will eventually hand you chamber conditions labelled as
an exit station.

**Every iterative solve returns a `SolverResult`, not a float.** It carries
`value`, `iterations`, `residual`, `converged` and `method`, and it raises
`ConvergenceError` rather than returning an unconverged number — pass
`strict=False` if you want to inspect the failure instead. That is CLAUDE.md
rule 6 enforced by the type system rather than by discipline.

## Testing

`tests/test_gasdynamics.py` tags every reference value as either **LITERATURE**
(NACA Report 1135, gamma = 1.4, cited, compared at the table's own 1e-4
precision) or **ANALYTIC** (re-derived here by an independent route). Nothing in
between, and no invented tables: gamma = 1.2 is covered by independent
derivations — A/A* from mass conservation rather than the area formula,
nu(M) by quadrature of its defining ODE, c* by two algebraically distinct forms —
because NACA 1135 tabulates only gamma = 1.4 and fabricating a "published" table
for 1.2 would break rule 3.

The near-sonic tests (`test_near_sonic_is_robust`, A/A* = 1 + 1e-10) are the ones
that matter. They are where a naive Newton crosses branches, and they will be the
first thing to break if the solver is ever "simplified".

## Layout

```
core/gasdynamics.py    isentropic, area-Mach, Prandtl-Meyer, normal shock, c*
core/moc/              phase 2 — axisymmetric MOC (the hard part)
core/contours/         phase 3/4 — conical, TIC, Rao, dual-bell
core/export/           phase 3 — SU2 geometry + cfg, STEP/IGES, point cloud
tests/                 pytest
validation/            phase 8 — Genin & Stark, Sutton C_F, SU2 cross-check
dev_plots/             eyeball checks; PNGs are gitignored
ui/                    phase 7 — viewer
```

Project rules live in `CLAUDE.md` and are not negotiable — particularly that the
MOC is axisymmetric, that the characteristic mesh starts from a curved transonic
line, and that no empirical coefficient enters the codebase without a citation.
