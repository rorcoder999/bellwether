# Validation

```bat
bellwether validate
```

or `python validation/run_validation.py`. Current state: **6 passed, 0 failed,
2 blocked.**

Nothing here has been tuned to improve a match. Where a check cannot run it
reports as blocked with what it needs, rather than being quietly dropped — a
suite that only contains the checks that pass is not a validation suite.

## What is actually proved

### Tier 1 — analytic

These are exact, and they are the ones that would catch the errors that matter.

**MOC planar limit.** With the axisymmetric source term switched off, ν∓θ are
conserved to **0.000e+00 rad** — bit-exact, not merely within tolerance. With
it on, the invariant drift falls by **9.97, 10.00, 10.00** per decade of
radius, i.e. exactly as 1/y. The first proves the planar algebra; the second
proves the axisymmetric term is present and correctly scaled. Neither alone is
enough: a planar-only implementation passes the first and fails the second.

**MOC convergence against exact source flow.** Spherical source flow is an
exact solution of the axisymmetric equations, so the marched mesh has a known
right answer. Max |ΔM| = 2.49e-4, 7.19e-5, 2.14e-5 at n = 20/40/80 — a rate of
**3.46 and 3.37 per halving**, against 4 for second order. Mass flux is
conserved start-line to exit at ~4e-4.

This is also where the project's worst near-miss is recorded. The first
implementation plateaued at 9e-3 and *did not converge at all* — refining the
mesh eightfold bought 8% accuracy — because the start line was a constant-x cut
rather than a C− characteristic, which leaves a near-axis gap that is a fixed
fraction of the radius. The contours it produced were smooth and plausible.
`tests/test_kernel.py` keeps a regression guard on it.

**C_F grid.** 35 combinations of γ ∈ {1.15 … 1.4} and ε ∈ {2 … 200}, worst
deviation from the independently re-derived closed form **0.00e+00**. Plus the
physical limits: vacuum above sea level, and the optimum at matched exit
pressure.

**Contour area ratios.** Worst relative error 1.78e-16 across conical and Rao —
the exported coordinates have the area ratio they claim.

**Dual-bell CP extension.** Wall pressure max/min = 1.000000000000, and the
domain-of-dependence margin is +0.525, which proves by counting that the
prescribed source-flow boundary at the bottom of the extension mesh cannot have
influenced the wall.

**Resolution ceiling.** Published rather than avoided: the prescribed-wall
analysis march converges (mass error 4.9e-4 → 1.5e-4 from n = 20 to 35) and
then **fails at n ≥ 40**, on marginal near-axis or near-wall geometry. Use
n ≤ 35 for that configuration. This is a robustness limit, not a wrong answer,
but a user raising n to get a better result will hit it.

### Tier 2 — literature

NACA Report 1135 isentropic, Prandtl–Meyer and normal-shock tables at γ = 1.4
(in `tests/test_gasdynamics.py`, compared at the table's own 1e-4 precision),
and the US Standard Atmosphere 1976 layer table (in `tests/test_separation.py`,
to 1e-5 with the geopotential conversion done explicitly).

**Sutton's C_F table is *not* transcribed.** The brief asks for it. I do not
have the table to hand, and rule 3 applies to reference data exactly as it does
to coefficients — a "remembered" table entry is an invented one. What is
checked instead is the closed form re-derived independently plus the physical
limits, which catches every algebra error the table would, but not a
transcription error in the formula itself. Supply the table and it takes ten
minutes to add.

## What is blocked, and on what

### Génin & Stark reproduction — the important one

This is the only check in the suite that can falsify the *physics* rather than
the algebra. Everything above tests that the code computes what it says;
this would test whether what it says is true.

To run it I need, from Génin & Stark:

1. the subscale dual-bell geometry — throat radius, base contour family and its
   parameters, ε₁, ε₂, extension family, inflection angle;
2. the measured transition and re-transition NPRs;
3. the test gas and chamber temperature.

With those it is a ten-line check. It also has a specific, falsifiable target:
the transition model here predicts that a **constant-pressure extension has
zero hysteresis**, because hysteresis in this model comes entirely from the
extension's pressure gradient (transition is set by the inflection pressure,
re-transition by the maximum extension pressure, and for CP those are the same
number). If they measured appreciable hysteresis on a CP extension, this model
is missing physics rather than needing a tuned coefficient — and that is worth
knowing before it goes in a paper.

### SU2 wall-pressure cross-check

`validation/su2_crosscheck/` now contains `moc_crosscheck.geo`,
`moc_crosscheck.cfg` and `moc_wall_pressure.csv` (the MOC prediction). To run:

```bash
gmsh -2 moc_crosscheck.geo -format su2 -o moc_crosscheck.su2
# fill the TODO fields in moc_crosscheck.cfg, then
SU2_CFD moc_crosscheck.cfg
```

then compare `surface_flow.csv` against `moc_wall_pressure.csv`.

**Compare only over the attached region.** Downstream of separation the MOC has
no boundary layer and no separation physics at all, so disagreement there is
expected and is not evidence of anything. Agreement in the attached region is
what validates the contour generator.

One caveat on this case specifically: it uses R_tc/R_t = 40, because Sauer's
start line is not valid below roughly that. So it compares the MOC's *marching*
against RANS, not its throat treatment. A cross-check at a realistic throat
curvature needs Kliegel–Levine first.

## Where the method necessarily fails

Worth stating plainly, because a validation document that only lists successes
is marketing.

- **Separated flow.** The MOC is inviscid and irrotational. It cannot predict
  separation; separation enters this project only through the criteria in
  `core/separation.py`, as a single number. Everything downstream of a
  separation point is outside the method.
- **Boundary layer.** Not modelled anywhere. Displacement thickness changes the
  effective area ratio by around a percent on a real nozzle, and the wall
  pressure near separation by more. `core/performance.py` takes a
  boundary-layer efficiency as an explicit input defaulting to 1.0 and records
  in the result when it was not 1.0, so an Isp from this library is an
  inviscid number and says so.
- **Real gas.** Constant γ throughout. Frozen versus equilibrium chemistry
  moves Isp by a few percent and moves it differently at different area ratios.
  The CEA path is stubbed as an optional extra.
- **Unsteadiness.** Transition is treated as a quasi-steady jump between two
  states. The real thing is unsteady, and the side loads it generates — the
  reason dual bells are hard to qualify — are outside this model entirely.
  `side_load_estimate` is order-of-magnitude only and requires the caller to
  supply the asymmetry fraction precisely so that nobody mistakes it for a
  prediction.
- **The transonic start line.** Sauer's small-disturbance series is only valid
  for R_tc/R_t ≳ 40; Rao's own construction uses 0.382. Every MOC contour in
  this library therefore either uses an unrealistically gentle throat or is
  refused. This is the single biggest gap and it is one citation deep — see the
  README's "What phase 3 needs from you".

## Summary table

| Tier | Check | Status |
|---|---|---|
| analytic | MOC planar limit | pass, drift 0.000e+00 |
| analytic | MOC convergence vs source flow | pass, rate 3.4/halving |
| analytic | C_F grid, 35 combinations | pass, 0.00e+00 |
| analytic | contour area ratios | pass, 1.8e-16 |
| analytic | dual-bell CP extension | pass, spread 1.000000000000 |
| analytic | prescribed-wall march + ceiling | pass, ceiling n = 35 |
| literature | NACA 1135, US Std Atm 1976 | pass (in the test suite) |
| literature | Sutton C_F table | **blocked** — table not supplied |
| experiment | Génin & Stark transition | **blocked** — geometry and NPRs |
| CFD | SU2 wall pressure | **blocked** — case written, needs a run |
