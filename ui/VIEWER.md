# The interactive viewer — proposal, not implementation

The brief asks for palette, type pairing and a layout wireframe **before**
any CSS is written. This is that. Nothing in `ui/` implements an interactive
viewer yet; `ui/plots.py` is the publication figure set, which is a different
job and is done.

## Why this is a proposal and not a build

An interactive viewer is the one part of this project where the requirements
are aesthetic rather than physical, so getting it wrong wastes effort in a way
that a wrong contour does not — a wrong contour fails a test, a wrong palette
just quietly looks cheap. Approve or redirect the three sections below and it
is a day's work to build.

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

## Open questions for you

1. Web page, or a matplotlib/Qt window that runs beside SU2 on the same
   machine? The brief mentions CSS, which implies web, but the rest of the
   project is a local toolchain.
2. Is the Pyodide route (shareable link, no install) worth the constraint it
   puts on the Python side, or is this staying local?
3. Should the viewer be able to *write* SU2 cases, or only look?
