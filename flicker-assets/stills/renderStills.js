const fs = require("fs")
const { createCanvas } = require("canvas")
const { palette } = require("../lib/palette")
const { binnedFit } = require("../lib/draw")
const { clamp, gaussian } = require("../lib/math")


const WIDTH = 1920
const HEIGHT = 1080
const SCALE = 2          // render at 2x then let the encoder/Keynote downscale

const outDir = "assets"
fs.mkdirSync(outDir, { recursive: true })


// Analytic trapezoidal transit model, centred at `centre`, no noise.
function modelFlux(phase, options) {
  const depth = options.depth ?? 0.014
  const halfDur = (options.durationFrac ?? 0.16) / 2
  const flatBottom = options.flatBottom ?? 0.55
  const centre = options.centre ?? 0.5

  const distFromCentre = Math.abs(phase - centre)
  if (distFromCentre >= halfDur) return 1.0

  const x = distFromCentre / halfDur
  const dipFraction = x < flatBottom ? 1 : 1 - (x - flatBottom) / (1 - flatBottom)

  return 1.0 - depth * dipFraction
}


function newCanvas(w, h) {
  const canvas = createCanvas(w, h)
  const ctx = canvas.getContext("2d")
  ctx.clearRect(0, 0, w, h)
  ctx.scale(SCALE, SCALE)

  return { canvas, ctx }
}


function save(canvas, name) {
  fs.writeFileSync(`${outDir}/${name}`, canvas.toBuffer("image/png"))
  console.log(`stills: wrote ${name}`)
}


// ---- lightcurve_transit.png : one clean flat-dip-flat line, dip filled accentSoft ----

function renderTransitStill() {
  const { canvas, ctx } = newCanvas(WIDTH * SCALE, HEIGHT * SCALE)

  const marginX = 260
  const baseY = HEIGHT * 0.42
  const usableW = WIDTH - marginX * 2
  const depth = 0.014
  const pixelsPerDepth = 9000          // exaggerate the shallow dip so it reads on screen
  const options = { depth, durationFrac: 0.22, flatBottom: 0.5, centre: 0.5 }

  const samples = []
  const stepCount = 600
  for (let i = 0; i <= stepCount; i++) {
    const phase = i / stepCount
    const flux = modelFlux(phase, options)
    const x = marginX + phase * usableW
    const y = baseY + (1.0 - flux) * pixelsPerDepth

    samples.push({ x, y })
  }

  // dip region fill under the curve
  ctx.beginPath()
  ctx.moveTo(samples[0].x, baseY)
  for (const s of samples) ctx.lineTo(s.x, s.y)
  ctx.lineTo(samples[samples.length - 1].x, baseY)
  ctx.closePath()
  ctx.fillStyle = palette.accentSoft
  ctx.fill()

  // the curve itself, continuous 3px ink stroke
  ctx.beginPath()
  ctx.moveTo(samples[0].x, samples[0].y)
  for (const s of samples) ctx.lineTo(s.x, s.y)
  ctx.strokeStyle = palette.ink
  ctx.lineWidth = 3
  ctx.lineJoin = "round"
  ctx.lineCap = "round"
  ctx.stroke()

  save(canvas, "lightcurve_transit.png")
}


// ---- folded_curve.png : copy the phasefold end frame so the Magic Move lines up exactly ----

function copyFoldedCurve() {
  const phaseDir = "frames/phasefold"
  if (!fs.existsSync(phaseDir)) {
    console.warn("stills: frames/phasefold not found — run render/phasefold.js first for folded_curve.png")
    return
  }

  const frames = fs.readdirSync(phaseDir).filter(f => f.endsWith(".png")).sort()
  const last = frames[frames.length - 1]
  fs.copyFileSync(`${phaseDir}/${last}`, `${outDir}/folded_curve.png`)
  console.log(`stills: wrote folded_curve.png (from ${last})`)
}


// ---- the five vetting-view panels : folded dots + line of best fit ----

// Scatter a folded point cloud around a model; baseline points sit in a tighter band
// than in-transit points so the shape stays legible.
function generatePoints(model, options) {
  const count = options.count ?? 800
  const baseNoise = options.baseNoise ?? 0.0011
  const transitNoise = options.transitNoise ?? 0.0020

  const points = []
  for (let i = 0; i < count; i++) {
    const phase = Math.random()
    const trueFlux = model(phase)
    const inDip = trueFlux < 1.0 - 1e-6
    const noise = inDip ? transitNoise : baseNoise

    points.push({ phase, flux: trueFlux + gaussian() * noise, inDip })
  }

  return points
}


function plotPanel(name, label, points, options) {
  const w = 760
  const h = 520
  const { canvas, ctx } = newCanvas(w * SCALE, h * SCALE)

  const pad = 40
  const rect = { x: pad, y: pad + 30, w: w - pad * 2, h: h - pad * 2 - 30 }

  const phaseFrom = options.phaseFrom ?? 0.0
  const phaseTo = options.phaseTo ?? 1.0
  const depth = options.depth
  const baseY = rect.y + rect.h * 0.30
  const pixelsPerDepth = (rect.h * 0.55) / depth
  const dipThreshold = 1.0 - depth * 0.25

  const toX = phase => rect.x + ((phase - phaseFrom) / (phaseTo - phaseFrom)) * rect.w
  const toY = flux => baseY + (1.0 - flux) * pixelsPerDepth

  // folded dots, clipped to the panel's phase window
  for (const point of points) {
    if (point.phase < phaseFrom || point.phase > phaseTo) continue

    ctx.fillStyle = point.inDip ? palette.accent : palette.ink
    ctx.globalAlpha = point.inDip ? 0.7 : 0.32

    ctx.beginPath()
    ctx.arc(toX(point.phase), toY(point.flux), point.inDip ? 2.3 : 1.9, 0, Math.PI * 2)
    ctx.fill()
  }
  ctx.globalAlpha = 1

  // line of best fit over the dots, blue through the dips
  const fit = binnedFit(points, 50, 3).filter(bin => bin.phase >= phaseFrom && bin.phase <= phaseTo)
  ctx.lineWidth = 3
  ctx.lineJoin = "round"
  ctx.lineCap = "round"
  for (let i = 1; i < fit.length; i++) {
    const from = fit[i - 1]
    const to = fit[i]
    const inDip = Math.min(from.flux, to.flux) < dipThreshold

    ctx.strokeStyle = inDip ? palette.accent : palette.ink
    ctx.shadowColor = inDip ? palette.accent : "transparent"
    ctx.shadowBlur = inDip ? 14 : 0

    ctx.beginPath()
    ctx.moveTo(toX(from.phase), toY(from.flux))
    ctx.lineTo(toX(to.phase), toY(to.flux))
    ctx.stroke()
  }
  ctx.shadowBlur = 0

  save(canvas, name)
}


function renderViews() {
  // GLOBAL — full phase, one shallow centred dip
  plotPanel("view_global.png", "Global view",
    generatePoints(phase => modelFlux(phase, { depth: 0.014, durationFrac: 0.14, centre: 0.5 }), {}),
    { depth: 0.014, phaseFrom: 0.0, phaseTo: 1.0 })

  // LOCAL — zoomed on the transit; baseline shoulders frame a deep central dip
  plotPanel("view_local.png", "Local view",
    generatePoints(phase => modelFlux(phase, { depth: 0.024, durationFrac: 0.2, centre: 0.5 }),
      { count: 1100 }),
    { depth: 0.024, phaseFrom: 0.3, phaseTo: 0.7 })

  // SECONDARY — primary dip plus a shallow secondary off to one side
  plotPanel("view_secondary.png", "Secondary eclipse",
    generatePoints(phase => {
      const primary = modelFlux(phase, { depth: 0.02, durationFrac: 0.16, centre: 0.5 })
      const secondary = modelFlux(phase, { depth: 0.006, durationFrac: 0.12, centre: 0.18 })

      return Math.min(primary, secondary)
    }, {}),
    { depth: 0.02, phaseFrom: 0.0, phaseTo: 1.0 })

  // ODD-EVEN — two transits side by side, slightly mismatched depths
  plotPanel("view_oddeven.png", "Odd-even test",
    generatePoints(phase => {
      const odd = modelFlux(phase, { depth: 0.02, durationFrac: 0.12, centre: 0.28 })
      const even = modelFlux(phase, { depth: 0.016, durationFrac: 0.12, centre: 0.72 })

      return Math.min(odd, even)
    }, {}),
    { depth: 0.02, phaseFrom: 0.0, phaseTo: 1.0 })

  // HALF-PERIOD — folded at half the period, two equal dips appear
  plotPanel("view_halfperiod.png", "Half-period",
    generatePoints(phase => {
      const a = modelFlux(phase, { depth: 0.018, durationFrac: 0.12, centre: 0.28 })
      const b = modelFlux(phase, { depth: 0.018, durationFrac: 0.12, centre: 0.72 })

      return Math.min(a, b)
    }, {}),
    { depth: 0.018, phaseFrom: 0.0, phaseTo: 1.0 })
}


renderTransitStill()
copyFoldedCurve()
renderViews()
console.log("stills: done")
