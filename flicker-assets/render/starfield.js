const fs = require("fs")
const { createCanvas } = require("canvas")
const { palette } = require("../lib/palette")
const { clamp } = require("../lib/math")


const WIDTH = 1920
const HEIGHT = 1080
const TOTAL = 720           // 24s at 30fps
const STAR_COUNT = 320
const TWINKLE_CYCLES = 3     // integer → seamless
const FLICKER_CYCLES = 2     // hero star dims twice across the loop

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

  // background stars hold their position and only twinkle (seamless over the loop)
  ctx.fillStyle = palette.ink
  for (const star of stars) {
    const twinkle = 0.5 + 0.5 * Math.sin(star.twinklePhase + loopT * Math.PI * 2 * TWINKLE_CYCLES)
    ctx.globalAlpha = clamp(star.baseAlpha * (0.55 + 0.45 * twinkle), 0, 1)

    ctx.beginPath()
    ctx.arc(star.x, star.y, star.radius, 0, Math.PI * 2)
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
