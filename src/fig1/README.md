# Handoff: Figure 1, "The gauge orbit of the photon dressing"

## What this is
A static, vector journal figure (SciPost-style paper) plus a separate caption. It is not an app. The deliverable is:
- `Figure-1-gauge-orbit.svg`: the figure, 452 × 298 pt, meant to go into LaTeX at **scale 1** (about one text-column wide).
- `Figure-1-caption.txt`: the caption, kept out of the image on purpose.
- `generate_figure.mjs`: **source of truth.** A dependency-free Node script that rebuilds the SVG and `preview.html` from the physics constants. Edit this, then run `node generate_figure.mjs`. Don't hand-edit the SVG.
- `preview.html`: the SVG embedded with the STIX Two Text web font. Open it in a browser and print with margins set to None to get a figure-sized PDF.

## The physics (all numbers are real, not placeholders)
- Gauge unitary: U_λ = exp[iλG(a + a†)]. x = a + a† is unchanged; p = i(a† − a) → p + 2λG.
- Photon number is an exact parabola: ⟨a†a⟩_λ = n0 + Cλ + Qλ², with Q = ⟨G²⟩.
- **Updated 2026-12-11 (arXiv v2):** horizontal axis is now the gauge fraction α = −λ/η, ticks 0 (Coulomb), α_min, 1 (dipole), range α ∈ [−0.15, 1.15]. Reference gauge λ = 0 is the corrected Coulomb gauge.
- QRM ED values at g = 0.8 ω_c, Δ = 0.7 ω_c: η = 0.8, Q = 1, C = 0.6626, n0 = 0.1362 (Coulomb), so ⟨a†a⟩_α = n0 − Cηα + η²α², α_min = C/2η = 0.414, floor ⟨a†a⟩_min = n0 − C²/4 = 0.0265, dipole value 0.246. (The previous version used the Coulomb value 0.136 as the floor, which was wrong.)
- Phase space: ⟨x²⟩ = 0.7423 (squeezed, gauge invariant), so the x semi-axis is √0.742 ≈ 0.86 and **constant**. ⟨p²⟩(α) = 4n(α) + 2 − ⟨x²⟩. Vacuum is the unit circle. ⟨a†a⟩ = (⟨x²⟩ + ⟨p²⟩ − 2)/4. Insets at α = 0, 0.2, α_min, 0.7, 1.
- Previous files are in `_original/`. PDF: `Figure-1-gauge-orbit.pdf` (printed from preview.html with headless Brave, STIX fonts embedded).

### Hard constraints (the author asked for these; keep them)
- Ellipses stay **centred at the origin** for every λ (⟨x⟩ = ⟨p⟩ = 0 by parity). Only the p width changes; no rigid sliding.
- The x semi-axis is exactly constant. At λ* the ellipse is smallest but still not a circle (still squeezed), so the floor is > 0.
- The floor line and the blue band never depend on λ.
- It's a basin, not a seesaw: both endpoints sit above the floor, and λ* is strictly inside the range.

## Layout (units are pt, 1 SVG unit = 1 pt)
- Canvas 452 × 298, white background.
- **Top row:** 5 phase-space states at λ = −0.45, −0.10, 0.15 (λ*, highlighted), 0.40, 0.75. They are centred at y = 54 with their x positions matching their λ on the plot below, and drawn at 16 pt per quadrature unit. Each state is a dashed grey vacuum circle (r = 16) plus a blue ellipse. A dotted leader runs from each ellipse down to its marker on the curve.
- Annotations along the top edge (y = 13), with thin arrows: "vacuum (n = 0)", "x = a + a† : fixed", "p → p + 2λG : breathes".
- **Plot:** x from 46 to 444 (λ −0.5 to 0.8), y from 262 (n = 0) up to 100 (n = 0.56).
  - Blue band from the floor to 0, with a solid blue floor line.
  - Light grey "removable" wedge between the curve and the floor.
  - Orange parabola, 5 markers (the λ* one is a larger orange dot), and a dashed vertical line at λ*.
- **On-plot formulas:** the parabola equation at the upper right (2 lines), ⟨a†a⟩_min = n0 − C²/4Q > 0 above the floor at the left, and λ* = −C/2Q next to the λ* line.
- **Labels:**
  - Ticks: "Coulomb", "λ*", and "dipole" (right-aligned to the canvas edge so it isn't clipped).
  - Axis titles: "gauge parameter λ" at y = 290, and a rotated "photon number ⟨a†a⟩_λ".

## Style tokens
- Palette (Okabe–Ito):
  - Parabola #E69F00
  - Ellipse/floor #0072B2: band at fill-opacity 0.16; ellipses at 0.07, or 0.22 for λ*
  - Removable wedge #968c7d at fill-opacity 0.15
  - Vacuum circle #888888, dashed
  - Axes #222222
  - λ* labels #9a6c00
  - Floor text #005f96 / #2f6d94
  - Removable text #7a6e58
- **Use `fill` + `fill-opacity`, never `rgba()`.** Many SVG-to-PDF and LaTeX tools (Inkscape, rsvg, svg2pdf) draw `rgba()` fills as solid black. That bug happened earlier in this project.
- Font: STIX Two Text, falling back to Times. Sizes: body labels 9.5–10.5 pt (close to SciPost body text), subscripts 7.5 pt. Variables are italic.

## History / decisions already made (don't undo without asking)
1. This started as an interactive widget with a slider. The author turned it into a static paper figure and removed the slider, the controls and the formula strip.
2. The cavity panel "(a)" was removed entirely. All prose goes in the caption; only the key formulas stay in the image, pointing at what they describe.
3. The figure was shrunk to its real printed size so text reads correctly at LaTeX scale 1.
4. The canvas was made taller (to 298 pt) and "dipole" right-aligned, after the bottom labels were clipped at the page edge.

## Known caveats
- If STIX Two Text isn't installed where the SVG is converted, it falls back to Times and spacing shifts slightly. To avoid that, convert text to paths (e.g. `inkscape --export-text-to-path --export-type=pdf`).
- Suggested LaTeX: convert to PDF, then `\includegraphics{Figure-1-gauge-orbit.pdf}` with no width scaling.

## Older files (in the original project, not bundled)
`Gauge Orbit.dc.html` is the earlier large-format, on-screen version (2-panel, then 1-panel). It is superseded by the generator script here.
