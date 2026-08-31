# The interactive viewer — design, and what was built

This began as the proposal the brief asks for (palette, type pairing, layout
before any CSS). It has since been **built**: `ui/app.py`, launched with
`bellwether gui`. The design below is what it was built to; the closing
section records the three open questions and how they were answered.

`ui/plots.py` remains the separate publication figure set.

## Visual direction

The brief's framing: *a nozzle test-stand instrument, not a SaaS dashboard*.
Concretely that means the page should look like it was printed by equipment
rather than designed by a studio. Four commitments follow from it:

1. **Schlieren greys carry the data.** Every contour family, every performance
   curve, is a grey. Colour is not how you tell them apart — position, order
   and direct labelling are. This is also why the figures survive being
   photocopied into a thesis.
2. **One saturated accent, reserved for the transition.** Not "mostly used
   for" — reserved. In `ui/plots.py` the accent is deliberately kept out of the
   matplotlib colour cycle so it cannot be spent by accident on a fourth data
   series. The viewer should keep that discipline.
3. **Every number is monospace.** Wall angle, area ratio, transition altitude,
   residuals. Digits line up in a column so a reader can scan them, which is
   what an instrument panel is for.
4. **Graph paper, not cards.** Thin rules, generous margins, no drop shadows,
   no rounded containers, no elevation. Sections are separated by whitespace
   and hairlines.

## Palette

| Token | Value | Used for |
|---|---|---|
| `--ink` | `#1a1a1a` | primary curves, headings |
| `--ink-2` | `#4d4d4d` | second family |
| `--ink-3` | `#7a7a7a` | third family |
| `--ink-4` | `#a3a3a3` | fourth family |
| `--rule` | `#c4c4c4` | hairlines, axis spines |
| `--paper` | `#fbfbf9` | background — bone, not white |
| `--accent` | `#c8102e` | **transition only** |
| `--band` | `#2b5c8a` | criteria-spread band fill, at ~14% alpha |
| `--warn` | `#8a6d2b` | blocked/stubbed states, validity warnings |

Sequential data (the design-space scatter) uses **cividis**: perceptually
uniform, colour-vision-safe, and readable in greyscale. Not a rainbow map —
rainbows invent structure the data does not have.

## Type pairing

- **Numerals and data:** `IBM Plex Mono` (fallback `DejaVu Sans Mono`,
  `ui-monospace`). Chosen over a generic monospace for its unambiguous 0/O and
  1/l, which matters when a reader is checking an area ratio against a table.
- **Prose, labels, headings:** `IBM Plex Sans` (fallback `DejaVu Sans`,
  `system-ui`). Same family, so the two faces share metrics and the page reads
  as one thing.
- **Scale:** 13 px base, 1.25 ratio. Headings are weight, not size — a panel
  title is 13 px semibold, not 20 px light.

If a web font is unacceptable, the DejaVu fallbacks already ship with
matplotlib and the design degrades without redesign.

## Layout wireframe

```
┌────────────────────────────────────────────────────────────────────────┐
│  BELLWETHER                                    gamma 1.20 · R_t 50 mm  │  ← rule below
├──────────────────────────────┬─────────────────────────────────────────┤
│                              │  PARAMETERS                             │
│   CONTOUR OVERLAY            │  ┌───────────────────────────────────┐  │
│   all families, shared axes  │  │ eps_1        [ 20.0 ]  ────○────  │  │
│   Mach field optional        │  │ eps_2        [ 45.0 ]  ──────○──  │  │
│                              │  │ angle jump   [  6.0 ]  ──○──────  │  │
│   ┌────────────────────────┐ │  │ family       (CP) PPG NPG         │  │
│   │                        │ │  └───────────────────────────────────┘  │
│   │      (contours)        │ │                                         │
│   │                        │ │  READOUT            (monospace column)  │
│   └────────────────────────┘ │    length / R_t            12.35        │
│   wall angle strip below     │    exit angle              13.98 deg    │
│                              │    transition alt      9.4 – 9.4 km     │
├──────────────────────────────┤    dod margin              +0.525       │
│   ALTITUDE SWEEP             │    p spread              1.000000       │
│   Isp vs altitude, all       │                                         │
│   families; transition as    │  ⚠ one criterion loaded — the band is   │
│   a band across criteria     │    a point, not a consensus             │
├──────────────────────────────┴─────────────────────────────────────────┤
│   DESIGN SPACE     scatter, eps_1 × eps_2, transition altitude on      │
│                    colour; click a point to load it above              │
└────────────────────────────────────────────────────────────────────────┘
```

Three decisions in that sketch worth agreeing or rejecting explicitly:

- **Parameters right, not left.** The geometry is the subject; controls sit
  beside it like a rig's control box, and the eye lands on the contour first.
- **The readout is a column of numbers, not tiles.** No cards, no big
  typography. It reads like an instrument, and it stays legible when there are
  twenty rows instead of five.
- **The degenerate-band warning is part of the layout, not a tooltip.** While
  only one separation criterion is loaded, every transition altitude in the UI
  carries that caveat visibly. Rule 4 in pixels.

## What it would be built with

Plain HTML/CSS with the geometry drawn as inline SVG, and the Python side
exporting a single JSON payload per design. No framework: the interactions are
a slider, a radio group and a scatter click, and a build step would cost more
than it saves. Live regeneration calls back into `core` rather than
reimplementing any geometry in JavaScript — there must be exactly one
implementation of the MOC, and it is the tested one.

## The three open questions, and how they were answered

Answered by building rather than by asking again, so all three stay open to
redirection.

1. **Web page or local window?** Local window — Tkinter with matplotlib
   embedded. The deciding argument was not effort but the single-implementation
   rule: a local window calls `core` directly, whereas a browser build would
   have tempted a second copy of the geometry in JavaScript. Tkinter is also
   stdlib, so the viewer adds no dependency. If the shareable link matters
   more, the same `ui/model.py` serves a web front end unchanged — that is
   exactly why it has no widgets in it.
2. **Pyodide?** Not taken, for the same reason. Reopen it if the CV angle
   outweighs proximity to SU2.
3. **Should it write SU2 cases?** Yes — *Export SU2 case* writes CSV, spline,
   `.geo` and `.cfg` for the current design and gives you the `gmsh` command.
   It writes the same `TODO`-guarded `.cfg` the CLI does, so a case exported
   from the GUI still refuses to run until you set the chamber conditions.

## What the built window does differently from this sketch

- **The design-space scatter is not in it.** A sweep is 80 seconds; a viewer
  panel wants milliseconds. It belongs behind a "run sweep" action with a
  progress bar, which is the obvious next increment.
- **Solving is debounced and threaded.** A dual bell takes ~600 ms, so sliders
  update their label live and schedule the solve for when they settle, on a
  worker thread. The status line reports solving / solved / refused, because a
  viewer that silently shows stale geometry is worse than one that admits it
  is thinking.
- **Refusals are first-class.** When the library rejects a design — "the wall
  turned past axial" — the message is shown and the geometry is *not* redrawn.
  Leaving the last good contour on screen would be actively misleading.
- **The degenerate-band warning is in the panel**, as promised: while one
  separation criterion is loaded, the viewer says so every time it reports a
  transition altitude.
