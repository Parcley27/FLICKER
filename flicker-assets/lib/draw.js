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


function binnedFit(points, nBins, smoothWindow) {
  // mean flux per phase bin — a data-driven line of best fit through the folded scatter
  const sums = new Array(nBins).fill(0)
  const counts = new Array(nBins).fill(0)

  for (const point of points) {
    const index = Math.min(nBins - 1, Math.floor(clamp(point.phase, 0, 1) * nBins))
    sums[index] += point.flux
    counts[index] += 1
  }

  const raw = []
  for (let i = 0; i < nBins; i++) {
    if (counts[i] === 0) continue
    raw.push({ phase: (i + 0.5) / nBins, flux: sums[i] / counts[i] })
  }

  const window = smoothWindow ?? 0
  if (window < 2) return raw

  // moving-average smoothing so the baseline reads as a clean line, not noisy zigzag
  const half = Math.floor(window / 2)
  const fit = []
  for (let i = 0; i < raw.length; i++) {
    let sum = 0
    let n = 0
    for (let k = i - half; k <= i + half; k++) {
      if (k < 0 || k >= raw.length) continue
      sum += raw[k].flux
      n += 1
    }
    fit.push({ phase: raw[i].phase, flux: sum / n })
  }

  return fit
}


function drawFitLine(ctx, fit, width, height, style) {
  // maps phase 0..1 across the same margins as drawCurvePoints; reveals left-to-right
  const fluxMin = 1.0 - style.depth * 1.6
  const fluxMax = 1.0 + 0.004
  const usableW = width - MARGIN_X * 2
  const reveal = style.reveal ?? 1
  const transitHalf = style.transitHalf ?? 0.03

  const screen = fit
    .filter(bin => bin.phase <= reveal)
    .map(bin => ({
      phase: bin.phase,
      x: MARGIN_X + bin.phase * usableW,
      y: fluxToY(bin.flux, height, fluxMin, fluxMax)
    }))

  if (screen.length < 2) return

  ctx.lineWidth = style.lineWidth ?? 3
  ctx.lineJoin = "round"
  ctx.lineCap = "round"

  for (let i = 1; i < screen.length; i++) {
    const from = screen[i - 1]
    const to = screen[i]
    const midPhase = (from.phase + to.phase) / 2
    const inTransit = Math.abs(midPhase - 0.5) < transitHalf

    if (inTransit) {
      applyGlow(ctx, style.accentColour, 16)
      ctx.strokeStyle = style.accentColour
    } else {
      clearGlow(ctx)
      ctx.strokeStyle = style.inkColour
    }

    ctx.beginPath()
    ctx.moveTo(from.x, from.y)
    ctx.lineTo(to.x, to.y)
    ctx.stroke()
  }

  clearGlow(ctx)
}


function applyGlow(ctx, colour, blur) {
  ctx.shadowColor = colour
  ctx.shadowBlur = blur
}


function clearGlow(ctx) {
  ctx.shadowColor = "transparent"
  ctx.shadowBlur = 0
}


module.exports = { drawCurvePoints, binnedFit, drawFitLine, fluxToY, applyGlow, clearGlow, MARGIN_X, MARGIN_Y }
