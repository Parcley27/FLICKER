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
