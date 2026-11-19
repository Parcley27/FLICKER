# FLICKER Keynote — Asset Render Brief

Your job is to produce the transparent-background video clips and still images listed in the Keynote build guide's asset manifest, rendered to the FLICKER token palette so they composite cleanly onto near-black slides. These are decorative/data assets for a live keynote; correctness of the visual styling and the alpha channel matters more than raw performance.

Pipeline in one line: draw each scene with **node-canvas** (Cairo-backed Canvas 2D) to a transparent PNG frame sequence, then encode to **Apple ProRes 4444 with alpha** (or HEVC-with-alpha for the long ambient loop) with **ffmpeg**. node-canvas is chosen over a headless browser because `canvas.toBuffer('image/png')` preserves alpha deterministically and there's no screen-capture step to lose transparency in.

Priority order: build `phasefold.mov` and `starfield_flicker.mov` first — those two carry the Apple feel. Then the stills, then `data_stream.mov`, then the optional `sky_sweep.mov`.

Code conventions for this project: camelCase for variables and functions, PascalCase for classes, spaces around all operators, named intermediate variables over dense one-liners, two blank lines between top-level definitions.

---

## 1. Environment

```bash
mkdir flicker-assets && cd flicker-assets
npm init -y
npm install canvas
# ffmpeg must be on PATH; on the Mac: brew install ffmpeg
ffmpeg -version    # confirm before rendering
```

node-canvas pulls Cairo/Pango via prebuilt binaries on macOS; if the install fails, `brew install pkg-config cairo pango libpng jpeg giflib librsvg` then reinstall.

### File tree
```
flicker-assets/
  package.json
  lib/
    palette.js        # colour tokens
    math.js           # clamp, lerp, easeInOut, gaussian
    lightcurve.js     # synthetic transit data generator
    draw.js           # shared canvas primitives (curve, glow, panel)
  render/
    phasefold.js      # PRIORITY 1 — frame sequence
    starfield.js      # PRIORITY 2 — frame sequence (seamless loop)
    dataStream.js
    skySweep.js
  stills/
    renderStills.js   # all transparent PNGs in one pass
  frames/             # PNG output, one subdir per clip (gitignore)
  assets/             # final .mov and .png delivered to Keynote
  encode.sh           # ffmpeg recipes
```

---

## 2. Shared libraries

### lib/palette.js
```js
const palette = {
  ink:        "#F4F4F6",
  inkDim:     "#9A9AA6",
  accent:     "#E8B04B",
  accentSoft: "rgba(232, 176, 75, 0.20)",
  cool:       "#5AC8FA",
  line:       "#2A2A33"
}

module.exports = { palette }
```

Render everything on a transparent canvas — never paint a background. There is no `#060608` fill in any asset; the slide supplies that. Clear each frame with `ctx.clearRect(0, 0, width, height)`.

### lib/math.js
```js
function clamp(value, low, high) {
  return Math.max(low, Math.min(high, value))
}


function lerp(from, to, t) {
  return from + (to - from) * t
}


function easeInOut(t) {
  // smootherstep — gentle, no overshoot, matches the Apple motion feel
  const x = clamp(t, 0, 1)

  return x * x * x * (x * (x * 6 - 15) + 10)
}


function gaussian() {
  // Box-Muller, standard normal
  let u = 0
  let v = 0
  while (u === 0) u = Math.random()
  while (v === 0) v = Math.random()

  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)
}


module.exports = { clamp, lerp, easeInOut, gaussian }
```

### lib/lightcurve.js — the synthetic data generator
A light curve is flux versus time: a flat baseline at 1.0 with Gaussian noise and periodic trapezoidal dips. The transit is centred at phase 0.5 so the folded view sits in the middle of the frame.

```js
const { gaussian } = require("./math")


function generateLightCurve(options) {
  const period = options.period ?? 1.0
  const depth = options.depth ?? 0.012
  const durationFrac = options.durationFrac ?? 0.035   // transit width as fraction of period
  const noise = options.noise ?? 0.0025
  const nPoints = options.nPoints ?? 1500
  const nTransits = options.nTransits ?? 8

  const span = period * nTransits
  const halfDur = durationFrac / 2
  const flatBottom = 0.6   // inner 60% of the dip is flat; outer 40% ramps (trapezoid)

  const points = []
  for (let i = 0; i < nPoints; i++) {
    const t = (i / (nPoints - 1)) * span
    const phase = (t % period) / period
    const distFromCentre = Math.abs(phase - 0.5)

    let flux = 1.0
    if (distFromCentre < halfDur) {
      const x = distFromCentre / halfDur            // 0 at centre, 1 at dip edge
      const dipFraction = x < flatBottom ? 1 : 1 - (x - flatBottom) / (1 - flatBottom)
      flux -= depth * dipFraction
    }

    flux += gaussian() * noise

    points.push({ t, phase, flux, timeX: i / (nPoints - 1) })
  }

  return { points, period, depth, span }
}


module.exports = { generateLightCurve }
```

Three presets the scenes will request: a clean candidate (defaults), a noisy junk signal (`depth: 0.002, noise: 0.006`), and a deep binary eclipse (`depth: 0.03`).

### lib/draw.js — shared primitives
```js
const { palette } = require("./palette")
const { clamp } = require("./math")


const MARGIN_X = 160
const MARGIN_Y = 200


function fluxToY(flux, height, fluxMin, fluxMax) {
  const usable = height - MARGIN_Y * 2
  const norm = (flux - fluxMin) / (fluxMax - fluxMin)

  return MARGIN_Y + (1 - norm) * usable
}


function drawCurvePoints(ctx, points, width, height, getX, style) {
  // getX(point) returns a 0..1 horizontal position; used so the fold can remap x over time
  const fluxMin = 1.0 - style.depth * 1.6
  const fluxMax = 1.0 + 0.004
  const usableW = width - MARGIN_X * 2
  const radius = style.radius ?? 2.2

  ctx.fillStyle = style.colour
  ctx.globalAlpha = style.alpha ?? 0.4

  for (const point of points) {
    const x = MARGIN_X + clamp(getX(point), 0, 1) * usableW
    const y = fluxToY(point.flux, height, fluxMin, fluxMax)

    ctx.beginPath()
    ctx.arc(x, y, radius, 0, Math.PI * 2)
    ctx.fill()
  }

  ctx.globalAlpha = 1
}


function applyGlow(ctx, colour, blur) {
  ctx.shadowColor = colour
  ctx.shadowBlur = blur
}


function clearGlow(ctx) {
  ctx.shadowColor = "transparent"
  ctx.shadowBlur = 0
}


module.exports = { drawCurvePoints, fluxToY, applyGlow, clearGlow, MARGIN_X, MARGIN_Y }
```

Styling rules for every chart asset, enforced here and in the stills: no axes ticks, no gridlines, no legend, no default fonts, no chart border. A line or a point cloud and nothing else. Lines are 3px; in-transit emphasis uses `palette.accent` with a soft glow (`applyGlow(ctx, palette.accent, 24)`); everything else is `palette.ink`/`palette.inkDim`. Render at the target pixel size with antialiasing on (node-canvas default). Do not import or trace the project's existing test plots.

---

## 3. PRIORITY 1 — render/phasefold.js

The signature animation. ~1500 points start spread across the frame in time order, then every point sweeps horizontally from its time position to its phase position, collapsing into a centred folded U that holds on the final frame.

Timeline at 60fps: hold the raw scatter for 0.6s (36 frames), fold over 1.4s (84 frames), hold the folded shape for 0.4s (24 frames) = **144 frames / 2.4s**.

```js
const fs = require("fs")
const { createCanvas } = require("canvas")
const { generateLightCurve } = require("../lib/lightcurve")
const { drawCurvePoints, applyGlow, clearGlow } = require("../lib/draw")
const { palette } = require("../lib/palette")
const { easeInOut, clamp } = require("../lib/math")


const WIDTH = 1920
const HEIGHT = 1080
const FPS = 60
const HOLD_RAW = 36
const FOLD = 84
const HOLD_FOLDED = 24
const TOTAL = HOLD_RAW + FOLD + HOLD_FOLDED

const outDir = "frames/phasefold"
fs.mkdirSync(outDir, { recursive: true })

const curve = generateLightCurve({ depth: 0.014, noise: 0.0022, nPoints: 1500 })


function foldProgress(frame) {
  if (frame < HOLD_RAW) return 0
  if (frame >= HOLD_RAW + FOLD) return 1

  return easeInOut((frame - HOLD_RAW) / FOLD)
}


function renderFrame(frame) {
  const canvas = createCanvas(WIDTH, HEIGHT)
  const ctx = canvas.getContext("2d")
  ctx.clearRect(0, 0, WIDTH, HEIGHT)

  const progress = foldProgress(frame)

  // points well inside the transit glow amber as they settle; others stay ink
  const inTransit = curve.points.filter(p => Math.abs(p.phase - 0.5) < 0.025)
  const outTransit = curve.points.filter(p => Math.abs(p.phase - 0.5) >= 0.025)

  const getX = point => point.timeX + (point.phase - point.timeX) * progress

  drawCurvePoints(ctx, outTransit, WIDTH, HEIGHT, getX, {
    colour: palette.ink, depth: curve.depth, alpha: 0.35, radius: 2.0
  })

  applyGlow(ctx, palette.accent, 18 * progress)
  drawCurvePoints(ctx, inTransit, WIDTH, HEIGHT, getX, {
    colour: palette.accent, depth: curve.depth, alpha: 0.25 + 0.45 * progress, radius: 2.4
  })
  clearGlow(ctx)

  const name = String(frame).padStart(4, "0")
  fs.writeFileSync(`${outDir}/frame_${name}.png`, canvas.toBuffer("image/png"))
}


for (let frame = 0; frame < TOTAL; frame++) {
  renderFrame(frame)
}

console.log(`phasefold: wrote ${TOTAL} frames`)
```

The last frame of this clip is the folded shape — capture it (or re-render it) as `folded_curve.png` so the Keynote Magic Move from the video into the five-views slide lines up exactly.

---

## 4. PRIORITY 2 — render/starfield.js

Ambient looping background: a few hundred drifting, twinkling stars with one larger centre star that dims and recovers on a slow cycle. Loop seam must be invisible, so every time-varying quantity must complete a whole number of cycles across the clip.

At 30fps for 12s = **360 frames**. Drift wraps modulo the width; twinkle and the hero flicker use `frame / TOTAL` so phase returns to its start at the seam.

```js
const fs = require("fs")
const { createCanvas } = require("canvas")
const { palette } = require("../lib/palette")
const { clamp } = require("../lib/math")


const WIDTH = 1920
const HEIGHT = 1080
const TOTAL = 360
const STAR_COUNT = 320
const DRIFT_WRAPS = 1        // stars travel one full width over the loop
const TWINKLE_CYCLES = 3     // integer → seamless
const FLICKER_CYCLES = 2     // hero star dims twice across the 12s loop

const outDir = "frames/starfield"
fs.mkdirSync(outDir, { recursive: true })

const stars = []
for (let i = 0; i < STAR_COUNT; i++) {
  stars.push({
    x: Math.random() * WIDTH,
    y: Math.random() * HEIGHT,
    radius: 0.6 + Math.random() * 1.6,
    baseAlpha: 0.15 + Math.random() * 0.5,
    twinklePhase: Math.random() * Math.PI * 2
  })
}

const hero = { x: WIDTH * 0.5, y: HEIGHT * 0.44, radius: 3.4 }


function renderFrame(frame) {
  const canvas = createCanvas(WIDTH, HEIGHT)
  const ctx = canvas.getContext("2d")
  ctx.clearRect(0, 0, WIDTH, HEIGHT)

  const loopT = frame / TOTAL
  const driftX = loopT * WIDTH * DRIFT_WRAPS

  ctx.fillStyle = palette.ink
  for (const star of stars) {
    const x = (star.x + driftX) % WIDTH
    const twinkle = 0.5 + 0.5 * Math.sin(star.twinklePhase + loopT * Math.PI * 2 * TWINKLE_CYCLES)
    ctx.globalAlpha = clamp(star.baseAlpha * (0.55 + 0.45 * twinkle), 0, 1)

    ctx.beginPath()
    ctx.arc(x, star.y, star.radius, 0, Math.PI * 2)
    ctx.fill()
  }
  ctx.globalAlpha = 1

  // hero star: dims to ~40% on a slow cycle, with an amber halo
  const flicker = 0.5 + 0.5 * Math.cos(loopT * Math.PI * 2 * FLICKER_CYCLES)  // 1 bright .. 0 dim
  const brightness = 0.4 + 0.6 * flicker

  ctx.shadowColor = palette.accent
  ctx.shadowBlur = 26 * brightness
  ctx.fillStyle = palette.ink
  ctx.globalAlpha = brightness
  ctx.beginPath()
  ctx.arc(hero.x, hero.y, hero.radius, 0, Math.PI * 2)
  ctx.fill()
  ctx.shadowBlur = 0
  ctx.globalAlpha = 1

  const name = String(frame).padStart(4, "0")
  fs.writeFileSync(`${outDir}/frame_${name}.png`, canvas.toBuffer("image/png"))
}


for (let frame = 0; frame < TOTAL; frame++) {
  renderFrame(frame)
}

console.log(`starfield: wrote ${TOTAL} frames`)
```

---

## 5. Remaining clips (specs, not full code)

**render/dataStream.js** — 60fps, ~180 frames. A single curve at centre clones into a grid of ~40 small curves that fade/slide in fast (junk in `inkDim` at low alpha), then most dim out and drop, leaving ~5 highlighted shortlist curves in `ink` with one dip in `accent`. Reuse `generateLightCurve` with mixed presets; reuse `drawCurvePoints` scaled into small cells. One-shot, holds the shortlist on the final frame.

**render/skySweep.js** *(optional)* — 30fps, ~75 frames. A grid of ~40 sky-sector rectangles that fade up in `inkDim` in sequence, staggered a couple of frames each. Restrained. One-shot.

**stills/renderStills.js** — render each as a transparent PNG at 2× (3840×2160) and downscale on export, or render at 1920×1080 with high antialiasing:
- `lightcurve_transit.png` — one clean flat–dip–flat curve as a continuous 3px `ink` stroke (use `ctx.lineTo`, not points), dip region filled `accentSoft`.
- `folded_curve.png` — the phasefold final frame.
- `view_global/local/secondary/oddeven/halfperiod.png` — small panels, 1px `cool` rounded border, clean line inside, an SF-Pro-styled label drawn in `inkDim` small caps (node-canvas can use the installed SF Pro via `ctx.font`). Recall you might need cut data or lines at the edges to prevent the folding from drawing lines across the frame.

---

## 6. encode.sh — ffmpeg recipes

```bash
#!/usr/bin/env bash
set -euo pipefail
mkdir -p assets

# ProRes 4444 with alpha — the reliable choice for Keynote. Use for the short, precise one-shots.
encodeProRes () {
  local name="$1"; local fps="$2"
  ffmpeg -y -framerate "$fps" -i "frames/${name}/frame_%04d.png" \
    -c:v prores_ks -profile:v 4444 -pix_fmt yuva444p10le \
    "assets/${name}.mov"
}

encodeProRes phasefold 60
encodeProRes dataStream 60
encodeProRes skySweep 30

# Long ambient loop: HEVC with alpha via macOS VideoToolbox keeps the file small.
# If this gives any trouble in Keynote, fall back to encodeProRes starfield 30.
ffmpeg -y -framerate 30 -i "frames/starfield/frame_%04d.png" \
  -c:v hevc_videotoolbox -alpha_quality 0.9 -tag:v hvc1 -pix_fmt bgra \
  "assets/starfield_flicker.mov"

echo "encoded all clips into assets/"
```

ProRes 4444 at 1080p is large (hundreds of MB for a few seconds) but fine for a local presentation; the short clips keep it manageable, which is why only the 12s starfield uses HEVC.

---

## 7. Build order and acceptance

Run order: `node render/phasefold.js` and `node render/starfield.js` first, encode them, and verify before building anything else. Then stills, then `dataStream`, then `skySweep`.

Verify the alpha channel is real, not baked black: drop each `.mov` onto a Keynote slide that has a coloured (non-black) background — the transparent areas must show the slide colour, not a black box. QuickTime alone is misleading because it composites over black.

Done when: `phasefold.mov` shows the point cloud collapsing smoothly into a centred folded U and holding; `starfield_flicker.mov` loops with no visible seam and the hero star dims and recovers on a slow amber-haloed cycle; `folded_curve.png` matches the phasefold end frame for a clean Magic Move; every chart asset is transparent, antialiased, and free of axes/gridlines/legends/default fonts; and all clips carry a working alpha channel confirmed against a coloured background. Keep every asset subordinate to the spoken beat it supports in `FLICKER_Keynote_Script.md` — restraint over spectacle.