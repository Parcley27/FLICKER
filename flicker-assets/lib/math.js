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
