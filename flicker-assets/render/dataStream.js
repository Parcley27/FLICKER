const fs = require("fs")
const { createCanvas } = require("canvas")
const { generateLightCurve } = require("../lib/lightcurve")
const { applyGlow, clearGlow } = require("../lib/draw")
const { palette } = require("../lib/palette")
const { easeInOut, clamp, lerp } = require("../lib/math")


const WIDTH = 1920
const HEIGHT = 1080
const FPS = 60

// Timeline: one curve holds, clones into a grid, junk culls away, shortlist holds.
const HOLD_SINGLE = 48
const SPAWN = 92
const CULL = 100
const HOLD_SHORTLIST = 120
const TOTAL = HOLD_SINGLE + SPAWN + CULL + HOLD_SHORTLIST

const COLS = 7
const ROWS = 3
const CELL_COUNT = COLS * ROWS
const SHORTLIST_COUNT = 5

const GRID_MARGIN_X = 200
const GRID_MARGIN_Y = 220
const CELL_PAD = 26

const outDir = "frames/dataStream"
fs.mkdirSync(outDir, { recursive: true })


// Pick which grid cells survive the cull. Spread them out so the shortlist reads as scattered.
// Grid is 7 wide x 3 tall (index = row * 7 + col).
const shortlistIndices = new Set([2, 8, 11, 15, 19])


function buildCells() {
  const usableW = WIDTH - GRID_MARGIN_X * 2
  const usableH = HEIGHT - GRID_MARGIN_Y * 2
  const cellW = usableW / COLS
  const cellH = usableH / ROWS

  const cells = []
  for (let index = 0; index < CELL_COUNT; index++) {
    const col = index % COLS
    const row = Math.floor(index / COLS)
    const isShortlist = shortlistIndices.has(index)

    const preset = isShortlist
      ? { depth: 0.014, noise: 0.0024, nPoints: 220 }
      : { depth: 0.002, noise: 0.006, nPoints: 220 }

    cells.push({
      index,
      isShortlist,
      curve: generateLightCurve(preset),
      rect: {
        x: GRID_MARGIN_X + col * cellW + CELL_PAD,
        y: GRID_MARGIN_Y + row * cellH + CELL_PAD,
        w: cellW - CELL_PAD * 2,
        h: cellH - CELL_PAD * 2
      },
      // a small per-cell spawn delay so the grid fills in as a wave, not all at once
      spawnDelay: (col / COLS) * 0.4 + Math.random() * 0.15
    })
  }

  return cells
}


const cells = buildCells()
const centreRect = {
  x: WIDTH * 0.5 - 360,
  y: HEIGHT * 0.5 - 180,
  w: 720,
  h: 360
}


function drawFoldedCurve(ctx, curve, rect, colour, accentColour, alpha, radius) {
  const fluxMin = 1.0 - curve.depth * 1.8
  const fluxMax = 1.0 + 0.004

  for (const point of curve.points) {
    const x = rect.x + clamp(point.phase, 0, 1) * rect.w
    const norm = (point.flux - fluxMin) / (fluxMax - fluxMin)
    const y = rect.y + (1 - clamp(norm, 0, 1)) * rect.h

    const inTransit = accentColour && Math.abs(point.phase - 0.5) < 0.03
    ctx.fillStyle = inTransit ? accentColour : colour
    ctx.globalAlpha = inTransit ? clamp(alpha * 1.4, 0, 1) : alpha

    ctx.beginPath()
    ctx.arc(x, y, radius, 0, Math.PI * 2)
    ctx.fill()
  }

  ctx.globalAlpha = 1
}


function lerpRect(from, to, t) {
  return {
    x: lerp(from.x, to.x, t),
    y: lerp(from.y, to.y, t),
    w: lerp(from.w, to.w, t),
    h: lerp(from.h, to.h, t)
  }
}


function renderFrame(frame) {
  const canvas = createCanvas(WIDTH, HEIGHT)
  const ctx = canvas.getContext("2d")
  ctx.clearRect(0, 0, WIDTH, HEIGHT)

  const spawnStart = HOLD_SINGLE
  const cullStart = HOLD_SINGLE + SPAWN

  for (const cell of cells) {
    // spawn: ease the cell from the big centre curve out to its grid slot
    let spawnT = clamp((frame - spawnStart) / SPAWN, 0, 1)
    spawnT = easeInOut(clamp((spawnT - cell.spawnDelay) / (1 - cell.spawnDelay), 0, 1))
    const rect = lerpRect(centreRect, cell.rect, spawnT)

    // cull: junk fades out and drops; shortlist stays put and brightens
    const cullT = easeInOut(clamp((frame - cullStart) / CULL, 0, 1))

    let alpha
    let colour
    let accentColour = null
    let radius

    if (cell.isShortlist) {
      alpha = lerp(0.4, 0.85, cullT) * spawnT
      colour = palette.ink
      accentColour = palette.accent
      radius = 1.8
    } else {
      const dropped = rect
      dropped.y = rect.y + cullT * 220
      alpha = lerp(0.22, 0.0, cullT) * spawnT
      colour = palette.inkDim
      radius = 1.4
    }

    if (alpha <= 0.001) continue

    if (cell.isShortlist && cullT > 0) {
      applyGlow(ctx, palette.accent, 10 * cullT)
    }
    drawFoldedCurve(ctx, cell.curve, rect, colour, accentColour, clamp(alpha, 0, 1), radius)
    clearGlow(ctx)
  }

  // the originating single curve, only visible before the grid spawns
  const singleAlpha = clamp(1 - (frame - HOLD_SINGLE) / (SPAWN * 0.5), 0, 1) * 0.6
  if (singleAlpha > 0.001) {
    drawFoldedCurve(ctx, cells[0].curve, centreRect, palette.ink, palette.accent, singleAlpha, 2.0)
  }

  const name = String(frame).padStart(4, "0")
  fs.writeFileSync(`${outDir}/frame_${name}.png`, canvas.toBuffer("image/png"))
}


for (let frame = 0; frame < TOTAL; frame++) {
  renderFrame(frame)
}

console.log(`dataStream: wrote ${TOTAL} frames`)
