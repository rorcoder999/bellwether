# BELLWETHER — project context

## What this is

A rocket nozzle design workbench: axisymmetric method-of-characteristics contour
generation, comparison across conical / truncated-ideal / Rao-bell / dual-bell
families, separation-based transition prediction, and altitude-swept performance.
It feeds an existing SU2 CFD pipeline — generated geometry must be directly usable
as CFD input.

## Non-negotiable rules

1. **The MOC implementation is AXISYMMETRIC, not planar.** The invariants
   θ ∓ ν = const do NOT hold. Every unit process uses the axisymmetric
   compatibility equations with predictor-corrector iteration on averaged
   coefficients. If you find yourself writing `K_minus = theta + nu` as a
   conserved quantity, stop — that is the planar formulation and it is wrong here.
2. **The characteristic mesh starts from a curved transonic line**, not a straight
   sonic line at the throat. Implement Sauer first, structure the code so
   Kliegel-Levine can replace it. Throat curvature ratio is a user parameter.
3. **Every empirical correlation carries its source in a docstring** — author,
   year, publication, table or figure number. This includes Rao's θn/θe charts and
   every separation criterion. If you do not have a verified source, DO NOT invent
   coefficients. Raise NotImplementedError with a TODO naming the exact source
   needed and tell me, so I can supply the digitised values.
4. **Separation prediction returns a spread, never a single number.** Multiple
   criteria are evaluated and all results returned with the criterion named. The
   API must make it awkward to silently pick one.
5. **SI internally, always.** Conversion only at the boundary. Every function
   signature documents units.
6. **Numerical methods report their own convergence.** Iterative solvers return
   iteration count and residual. Contour generation exposes a mesh-convergence
   study. Silent non-convergence is a bug.
7. **Test each unit process before building anything on top of it.** MOC bugs
   produce contours that look plausible and are wrong; only isolated tests catch
   them.

## Stack

Python 3.11 · numpy · scipy · pytest · matplotlib. Chemistry (CEA/Cantera) is an
OPTIONAL extra — core must run with constant-gamma and no heavy deps. CadQuery
optional for STEP export.

## Testing

`pytest -q` green before any phase is done. The planar-limit test for MOC
(r → ∞ recovers the Prandtl-Meyer invariants) is the single most important test in
the suite — write it early and never let it break.

## Build phases

1. Gas dynamics + robust solvers + tests                          done
2. MOC: initial line, three unit processes, kernel marching       done
3. Contour families: conical, TIC, Rao + export                   done
   (ideal/TIC blocked on Kliegel-Levine)
4. Dual-bell geometry + extension families                        done
5. Separation criteria + transition prediction + hysteresis       architecture done,
   3 of 4 criteria blocked on sources
6. Performance, altitude sweep, trajectory-integrated impulse     done
7. UI / plotting layer                                            done
   (figures in ui/plots.py, viewer in ui/app.py -- bellwether gui)
8. Validation suite and parameter sweep driver                    done
   (6 pass, 0 fail, 2 blocked on data)

## Local conventions established in phase 1

- Every iterative solver returns a `SolverResult`-style object carrying `value`,
  `iterations`, `residual`, `converged`, and `method`. Rule 6 is enforced by the
  type, not by discipline.
- Reference data used in tests is tagged in the test docstring as either
  LITERATURE (a published table, cited) or ANALYTIC (independently re-derived
  closed form). Never blur the two.
- The interpreter is `.venv/` (Python 3.12 — 3.11 was not available on this
  machine; nothing in the codebase depends on the difference).

## Local conventions established in phase 2

- **Characteristic pairing**: C+ leaves a node along `theta + mu` and carries
  `j_plus = nu - theta`; C- leaves along `theta - mu` and carries
  `j_minus = nu + theta`. Both are verified against exact spherical source flow
  in `tests/test_unit_process.py`, which is what pins the pairing, the
  coefficient and the sign — the planar limit alone cannot see any of them.
- **Source term at the mean state, not the mean of the coefficients.**
  `sin(mu) sin(theta)/y` is evaluated once at the segment's mean state. That is
  the midpoint rule rather than the trapezoid rule, is second order just the
  same, and is finite on the axis — so the axis process needs no l'Hopital
  special case.
- **The start line must be a C- characteristic.** A constant-x start line
  leaves a near-axis gap that does not shrink with refinement; see README.
- **Meshes march C- lines from the wall down to the axis**, not C+ lines up
  from the axis. The other direction puts all the resolution at the axis and
  steps over the whole throat arc in one line.

## Local conventions established in phase 3

- **One `Contour` type** (`core/contours/base.py`) for every family, and every
  exporter consumes it. `mach` is `None` for the closed-form families, because
  a Rao parabola is a shape and inventing a wall Mach for it would be a rule-3
  violation dressed up as convenience.
- **Angles are read off the exported curve**, not off the construction's own
  algebra — `Contour.wall_angle` differentiates x, y. That is what a mesher
  sees, so that is what the tests check.
- **Points are allocated by turning, not by arc length.** The throat arc is a
  few percent of the length and carries all the curvature; splitting points by
  arc length starves it and a spline through the result cuts the throat corner.
- **CFD fields that cannot be derived are written as `TODO`**, never as
  plausible defaults. A config that runs on invented chamber conditions gives a
  converged answer to a question nobody asked.

## Local conventions established in phase 4

- **A design condition must be local to close a node.** `wall_point_pressure`
  is well posed (4 unknowns, 4 equations) because a wall pressure is a local
  statement; the ideal contour's "uniform exit flow" is global and is why that
  one stays open. This is the distinction to check before adding a family.
- **The extension mesh has no axis.** At an inflection, `theta - mu` is
  positive, so the C- climbs away from the axis — the axis is outside the
  extension's domain of dependence. The mesh is closed at the bottom by
  continuing the C- into undisturbed source flow.
- **Prove containment by counting, not by estimating.** The bottom boundary's
  influence travels one node index per line, so `1 - lines/(n-1) > 0` proves
  the wall never heard it. `dual_bell` refuses to return a design where it
  does not hold. Measuring how *nearly* undisturbed the boundary is would be
  the weaker check and would fail for a good design.
- **Where a family name maps to no distinct curve, say so.** CM is CP under an
  isentropic model, and the metadata records the aliasing rather than
  presenting two names for one contour.

## Local conventions established in phases 5-8

- **Rule 4 is enforced by the type.** `CriterionSpread` has no `.value`, no
  `__float__` and no preferred member; the aggregates that exist (`band`,
  `worst_case`) are named so that using one is a visible decision. A
  one-member band reports `is_degenerate()` rather than passing as consensus.
- **A loss factor that was applied must be visible in the result.**
  `PerformancePoint.losses_applied` lists them, so no Isp can quietly include
  a boundary-layer factor a reader did not know about.
- **A separated nozzle keeps the divergence of its separation point**, not of
  its geometric exit. Crediting the exit angle flatters an over-expanded
  nozzle enough to reverse a dual-bell comparison.
- **The viewer has no geometry in it.** `ui/model.py` computes by calling
  `core` and holds no widgets; `ui/app.py` holds widgets and no physics. There
  must be exactly one implementation of the MOC and it is the tested one.
- **A refused design is shown as a refusal**, never by leaving the last good
  geometry on screen.
- **Validation publishes its ceilings.** The prescribed-wall march converges to
  n = 35 and then fails; that is reported as a check, not avoided by picking a
  working n.
