const fs = require("fs")
const { createCanvas } = require("canvas")
const { generateLightCurve } = require("../lib/lightcurve")
const { drawCurvePoints, binnedFit, drawFitLine, applyGlow, clearGlow } = require("../lib/draw")
const { palette } = require("../lib/palette")
const { easeInOut, clamp } = require("../lib/math")


const WIDTH = 1920
const HEIGHT = 1080
const FPS = 60
const HOLD_RAW = 60
const FOLD = 144
const LINE_DRAW = 48
const HOLD_FOLDED = 36
const TOTAL = HOLD_RAW + FOLD + LINE_DRAW + HOLD_FOLDED

const TRANSIT_HALF = 0.03
const VERTICAL_SHIFT = 150   // the baseline maps high; nudge the whole plot down to centre it

const outDir = "frames/phasefold"
fs.mkdirSync(outDir, { recursive: true })

const curve = generateLightCurve({ depth: 0.014, noise: 0.0022, nPoints: 3000 })
const fit = binnedFit(curve.points, 80, 3)


function foldProgress(frame) {
  if (frame < HOLD_RAW) return 0
  if (frame >= HOLD_RAW + FOLD) return 1

  return easeInOut((frame - HOLD_RAW) / FOLD)
}


function lineReveal(frame) {
  const start = HOLD_RAW + FOLD
  if (frame < start) return 0
  if (frame >= start + LINE_DRAW) return 1

  return easeInOut((frame - start) / LINE_DRAW)
}


function renderFrame(frame) {
  const canvas = createCanvas(WIDTH, HEIGHT)
  const ctx = canvas.getContext("2d")
  ctx.clearRect(0, 0, WIDTH, HEIGHT)
  ctx.translate(0, VERTICAL_SHIFT)

  const progress = foldProgress(frame)
  const reveal = lineReveal(frame)

  // points well inside the transit glow blue as they settle; others stay ink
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

  // once folded, sweep the line of best fit in from left to right over the scatter
  if (reveal > 0) {
    drawFitLine(ctx, fit, WIDTH, HEIGHT, {
      depth: curve.depth,
      reveal: reveal,
      transitHalf: TRANSIT_HALF,
      inkColour: palette.ink,
      accentColour: palette.accent,
      lineWidth: 3
    })
  }

  const name = String(frame).padStart(4, "0")
  fs.writeFileSync(`${outDir}/frame_${name}.png`, canvas.toBuffer("image/png"))
}


for (let frame = 0; frame < TOTAL; frame++) {
  renderFrame(frame)
}

console.log(`phasefold: wrote ${TOTAL} frames`)
