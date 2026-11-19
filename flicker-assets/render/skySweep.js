const fs = require("fs")
const { createCanvas } = require("canvas")
const { palette } = require("../lib/palette")
const { easeInOut, clamp } = require("../lib/math")


const WIDTH = 1920
const HEIGHT = 1080
const FPS = 30
const TOTAL = 150            // 5s at 30fps

const COLS = 7
const ROWS = 3
const SECTOR_COUNT = COLS * ROWS
const STAGGER = 4              // frames between each sector lighting up
const FADE_FRAMES = 28         // how long one sector takes to fade up

const GRID_MARGIN_X = 220
const GRID_MARGIN_Y = 200
const SECTOR_GAP = 24
const CORNER = 10

const STAR_COUNT = 240

const outDir = "frames/skySweep"
fs.mkdirSync(outDir, { recursive: true })


function buildSectors() {
  const usableW = WIDTH - GRID_MARGIN_X * 2
  const usableH = HEIGHT - GRID_MARGIN_Y * 2
  const cellW = usableW / COLS
  const cellH = usableH / ROWS

  const sectors = []
  for (let index = 0; index < SECTOR_COUNT; index++) {
    const col = index % COLS
    const row = Math.floor(index / COLS)

    sectors.push({
      x: GRID_MARGIN_X + col * cellW + SECTOR_GAP / 2,
      y: GRID_MARGIN_Y + row * cellH + SECTOR_GAP / 2,
      w: cellW - SECTOR_GAP,
      h: cellH - SECTOR_GAP,
      // sweep left-to-right, top-to-bottom in reading order
      startFrame: index * STAGGER
    })
  }

  return sectors
}


const sectors = buildSectors()

// static background stars the sweep will paint over, cell by cell
const stars = []
for (let i = 0; i < STAR_COUNT; i++) {
  stars.push({
    x: Math.random() * WIDTH,
    y: Math.random() * HEIGHT,
    radius: 0.6 + Math.random() * 1.4,
    alpha: 0.12 + Math.random() * 0.4
  })
}


function roundedRect(ctx, x, y, w, h, r) {
  ctx.beginPath()
  ctx.moveTo(x + r, y)
  ctx.arcTo(x + w, y, x + w, y + h, r)
  ctx.arcTo(x + w, y + h, x, y + h, r)
  ctx.arcTo(x, y + h, x, y, r)
  ctx.arcTo(x, y, x + w, y, r)
  ctx.closePath()
}


function renderFrame(frame) {
  const canvas = createCanvas(WIDTH, HEIGHT)
  const ctx = canvas.getContext("2d")
  ctx.clearRect(0, 0, WIDTH, HEIGHT)

  // background stars first
  ctx.fillStyle = palette.ink
  for (const star of stars) {
    ctx.globalAlpha = star.alpha
    ctx.beginPath()
    ctx.arc(star.x, star.y, star.radius, 0, Math.PI * 2)
    ctx.fill()
  }
  ctx.globalAlpha = 1

  for (const sector of sectors) {
    const fadeT = easeInOut(clamp((frame - sector.startFrame) / FADE_FRAMES, 0, 1))
    if (fadeT <= 0.001) continue

    // erase the stars under the sector as it fades in — the box covers them
    roundedRect(ctx, sector.x, sector.y, sector.w, sector.h, CORNER)
    ctx.globalCompositeOperation = "destination-out"
    ctx.globalAlpha = fadeT
    ctx.fillStyle = "#000000"
    ctx.fill()
    ctx.globalCompositeOperation = "source-over"

    // then draw the sector panel itself
    roundedRect(ctx, sector.x, sector.y, sector.w, sector.h, CORNER)
    ctx.fillStyle = palette.inkDim
    ctx.globalAlpha = 0.10 * fadeT
    ctx.fill()

    ctx.strokeStyle = palette.inkDim
    ctx.globalAlpha = 0.42 * fadeT
    ctx.lineWidth = 1
    ctx.stroke()
  }
  ctx.globalAlpha = 1

  const name = String(frame).padStart(4, "0")
  fs.writeFileSync(`${outDir}/frame_${name}.png`, canvas.toBuffer("image/png"))
}


for (let frame = 0; frame < TOTAL; frame++) {
  renderFrame(frame)
}

console.log(`skySweep: wrote ${TOTAL} frames`)
