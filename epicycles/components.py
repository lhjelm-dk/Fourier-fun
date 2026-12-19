"""Browser-side pieces (Streamlit custom components v2, inline).

epicycle_canvas: animates the chained circles at full frame rate in the browser, so the drawing
stays smooth while Streamlit only sends new settings.
drawing_pad: a black canvas to draw your own figure; "Use drawing" sends the strokes to Python.
"""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

# --------------------------------------------------------------------------- epicycle animation
_ANIM_HTML = """
<div class="wrap">
  <canvas class="cv"></canvas>
  <div class="bar">
    <button type="button" class="play" aria-label="Pause">Pause</button>
    <button type="button" class="restart" aria-label="Restart">Restart</button>
    <span class="hud"></span>
  </div>
</div>
"""

_ANIM_CSS = """
.wrap { position: relative; width: 100%; background: #000; border-radius: 10px; overflow: hidden; }
.cv { display: block; width: 100%; }
.bar { position: absolute; left: 10px; bottom: 10px; right: 10px; display: flex; gap: 8px;
       align-items: center; pointer-events: none; }
.bar button { pointer-events: auto; background: rgba(255,255,255,0.12); color: #fff;
       border: 1px solid rgba(255,255,255,0.35); border-radius: 6px; padding: 4px 12px;
       font: 13px sans-serif; cursor: pointer; }
.bar button:hover { background: rgba(255,255,255,0.25); }
.hud { margin-left: auto; color: rgba(255,255,255,0.8); font: 13px monospace; }
"""

_ANIM_JS = """
const STATES = new WeakMap()
const XMAS = ["#ff4d5e", "#3ddc84", "#ffd166"]
const GOLD = "#ffd166"

function activeTerms(s) {
  const k = Math.max(1, Math.min(s.kNow, s.p.terms.length))
  const act = s.p.terms.slice(0, k)
  if (s.p.order === "frequency") {
    act.sort((a, b) => (Math.abs(a[0]) - Math.abs(b[0])) || (b[0] - a[0]))
  }
  s.active = act
}

function tipAt(s, t) {
  let x = 0, y = 0
  for (const [f, re, im] of s.active) {
    const a = 2 * Math.PI * f * t
    const c = Math.cos(a), sn = Math.sin(a)
    x += re * c - im * sn
    y += re * sn + im * c
  }
  return [x, y]
}

function restart(s) {
  s.t = 0
  s.trail = []
  s.ghost = null
  s.kNow = s.p.progressive ? Math.min(s.p.step, s.p.k) : s.p.k
  activeTerms(s)
}

function makeSnow(n) {
  const flakes = []
  for (let i = 0; i < n; i++) {
    flakes.push({ x: Math.random(), y: Math.random(), r: 0.6 + Math.random() * 2.2,
                  v: 0.02 + Math.random() * 0.05, ph: Math.random() * 6.28 })
  }
  return flakes
}

function resize(s) {
  const dpr = window.devicePixelRatio || 1
  const w = Math.max(200, s.canvas.parentElement.clientWidth)
  const h = s.p.height
  s.canvas.width = Math.round(w * dpr)
  s.canvas.height = Math.round(h * dpr)
  s.canvas.style.height = h + "px"
  s.ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  s.w = w
  s.h = h
}

function drawPath(ctx, pts, map, closed) {
  if (pts.length < 2) return
  ctx.beginPath()
  let [x, y] = map(pts[0])
  ctx.moveTo(x, y)
  for (let i = 1; i < pts.length; i++) {
    [x, y] = map(pts[i])
    ctx.lineTo(x, y)
  }
  if (closed) ctx.closePath()
  ctx.stroke()
}

function drawTrail(ctx, pts, map, xmas, alpha) {
  ctx.lineWidth = 2.4
  ctx.lineJoin = "round"
  ctx.lineCap = "round"
  ctx.globalAlpha = alpha
  if (!xmas) {
    ctx.strokeStyle = GOLD
    ctx.shadowColor = GOLD
    ctx.shadowBlur = 8
    drawPath(ctx, pts, map, false)
  } else {
    const band = 28
    for (let i = 0; i < pts.length - 1; i += band) {
      const col = XMAS[Math.floor(i / band) % 3]
      ctx.strokeStyle = col
      ctx.shadowColor = col
      ctx.shadowBlur = 8
      drawPath(ctx, pts.slice(i, i + band + 1), map, false)
    }
  }
  ctx.shadowBlur = 0
  ctx.globalAlpha = 1
}

function frame(s, now) {
  const p = s.p
  const dt = Math.min(0.05, (now - (s.last || now)) / 1000)
  s.last = now
  if (s.playing) {
    const adv = dt / p.cycleSeconds
    const nsub = Math.max(1, Math.ceil(adv * 4096))
    for (let i = 1; i <= nsub; i++) {
      let t = s.t + adv * i / nsub
      if (t >= 1) {
        s.ghost = s.trail
        s.trail = []
        s.t = 0
        if (p.progressive && s.kNow < p.k) {
          s.kNow = Math.min(p.k, s.kNow + p.step)
          activeTerms(s)
          s.ghost = null
        }
        break
      }
      s.trail.push(tipAt(s, t))
      if (i === nsub) s.t = t
    }
  }

  const ctx = s.ctx
  const w = s.w, h = s.h
  ctx.fillStyle = "#000"
  ctx.fillRect(0, 0, w, h)

  if (p.christmas && p.snow) {
    ctx.fillStyle = "rgba(255,255,255,0.75)"
    for (const f of s.flakes) {
      f.y += f.v * dt
      f.ph += dt
      if (f.y > 1.02) { f.y = -0.02; f.x = Math.random() }
      ctx.beginPath()
      ctx.arc((f.x + 0.01 * Math.sin(f.ph)) * w, f.y * h, f.r, 0, 6.283)
      ctx.fill()
    }
  }

  const tip = tipAt(s, s.t)
  let scale = Math.min(w, h) / 2 * 0.86
  let cx = w / 2, cy = h / 2
  if (p.follow) {
    scale *= p.zoom
    cx = w / 2 - tip[0] * scale
    cy = h / 2 + tip[1] * scale
  }
  const map = (q) => [cx + q[0] * scale, cy - q[1] * scale]

  if (p.showOutline && p.target.length > 2) {
    ctx.strokeStyle = "#fff"
    ctx.globalAlpha = p.outlineAlpha
    ctx.lineWidth = 1.6
    drawPath(ctx, p.target, map, true)
    ctx.globalAlpha = 1
  }
  if (s.ghost && s.ghost.length > 1) drawTrail(ctx, s.ghost, map, p.christmas, 0.35)
  drawTrail(ctx, s.trail, map, p.christmas, 1)

  // the chain of circles, tip to tail
  let x = 0, y = 0
  const pts = [[0, 0]]
  for (const [f, re, im] of s.active) {
    const a = 2 * Math.PI * f * s.t
    x += re * Math.cos(a) - im * Math.sin(a)
    y += re * Math.sin(a) + im * Math.cos(a)
    pts.push([x, y])
  }
  if (p.showCircles) {
    ctx.strokeStyle = "rgba(160,190,255,0.28)"
    ctx.lineWidth = 1
    for (let i = 0; i < s.active.length; i++) {
      const [re, im] = [s.active[i][1], s.active[i][2]]
      const r = Math.hypot(re, im) * scale
      if (r < 0.4) continue
      const [px, py] = map(pts[i])
      ctx.beginPath()
      ctx.arc(px, py, r, 0, 6.283)
      ctx.stroke()
    }
  }
  if (p.showArrows) {
    ctx.strokeStyle = "rgba(255,255,255,0.7)"
    ctx.lineWidth = 1.1
    drawPath(ctx, pts, map, false)
  }
  const [tx, ty] = map(pts[pts.length - 1])
  ctx.fillStyle = p.christmas ? "#ff4d5e" : GOLD
  ctx.beginPath()
  ctx.arc(tx, ty, 3.2, 0, 6.283)
  ctx.fill()

  s.hud.textContent = `circles ${s.kNow} / ${p.k}   cycle ${Math.floor(s.t * 100)}%`
  s.raf = requestAnimationFrame((n) => frame(s, n))
}

export default function (component) {
  const { data, parentElement } = component
  const canvas = parentElement.querySelector(".cv")
  if (!canvas || !data) return
  let s = STATES.get(parentElement)
  const fresh = !s
  if (fresh) {
    s = { canvas, ctx: canvas.getContext("2d"), playing: true, t: 0, trail: [], ghost: null,
          flakes: makeSnow(160), hud: parentElement.querySelector(".hud") }
    STATES.set(parentElement, s)
  }
  const old = s.p
  s.p = data
  resize(s)

  const needsRestart = fresh || !old || old.sig !== data.sig || old.k !== data.k ||
    old.progressive !== data.progressive || old.step !== data.step
  if (needsRestart) restart(s)
  else if (old.order !== data.order) activeTerms(s)

  const playBtn = parentElement.querySelector(".play")
  const label = () => { playBtn.textContent = s.playing ? "Pause" : "Play"
                        playBtn.setAttribute("aria-label", playBtn.textContent) }
  label()
  playBtn.onclick = () => { s.playing = !s.playing; label() }
  parentElement.querySelector(".restart").onclick = () => { restart(s); s.playing = true; label() }

  if (!s.ro) {
    s.ro = new ResizeObserver(() => resize(s))
    s.ro.observe(canvas.parentElement)
  }
  if (!s.raf) s.raf = requestAnimationFrame((n) => frame(s, n))

  return () => {
    cancelAnimationFrame(s.raf)
    if (s.ro) s.ro.disconnect()
    STATES.delete(parentElement)
  }
}
"""

_EPICYCLES = st.components.v2.component(
    "fourier_epicycle_canvas", html=_ANIM_HTML, css=_ANIM_CSS, js=_ANIM_JS
)


def epicycle_canvas(params: dict, *, key: str = "epicycles") -> None:
    """Mount the animation. params holds terms, target outline and display settings."""
    _EPICYCLES(data=params, key=key)


# --------------------------------------------------------------------------- drawing pad
_PAD_HTML = """
<div class="pad">
  <canvas class="cv" aria-label="Drawing area: hold the mouse button down and draw a closed shape"></canvas>
  <div class="bar">
    <button type="button" class="undo">Undo stroke</button>
    <button type="button" class="clear">Clear</button>
    <button type="button" class="use primary">Use drawing</button>
    <span class="msg"></span>
  </div>
</div>
"""

_PAD_CSS = """
.pad { width: 100%; }
.cv { display: block; width: 100%; height: 420px; background: #000; border-radius: 10px;
      cursor: crosshair; touch-action: none; }
.bar { display: flex; gap: 8px; margin-top: 8px; align-items: center; }
.bar button { background: var(--st-secondary-background-color, #222); color: var(--st-text-color, #fff);
      border: 1px solid rgba(128,128,128,0.5); border-radius: 6px; padding: 5px 14px;
      font: 14px sans-serif; cursor: pointer; }
.bar button.primary { background: var(--st-primary-color, #ff4b4b); color: #fff; border-color: transparent; }
.msg { color: var(--st-text-color, #ccc); opacity: 0.75; font: 13px sans-serif; margin-left: 6px; }
"""

_PAD_JS = """
const PADS = new WeakMap()

function redraw(s) {
  const { ctx, cv } = s
  const w = cv.clientWidth, h = cv.clientHeight
  ctx.fillStyle = "#000"
  ctx.fillRect(0, 0, w, h)
  ctx.strokeStyle = "#ffd166"
  ctx.lineWidth = 2.5
  ctx.lineCap = "round"
  ctx.lineJoin = "round"
  for (const st of s.strokes) {
    if (st.length < 2) continue
    ctx.beginPath()
    ctx.moveTo(st[0][0] * w, st[0][1] * h)
    for (const q of st) ctx.lineTo(q[0] * w, q[1] * h)
    ctx.stroke()
  }
  const n = s.strokes.reduce((a, b) => a + b.length, 0)
  s.msg.textContent = n ? `${s.strokes.length} stroke(s), ${n} points` : "Draw a shape. Separate strokes are joined by short lines drawn out and back."
}

function resize(s) {
  const dpr = window.devicePixelRatio || 1
  s.cv.width = Math.round(s.cv.clientWidth * dpr)
  s.cv.height = Math.round(s.cv.clientHeight * dpr)
  s.ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  redraw(s)
}

export default function (component) {
  const { parentElement, setTriggerValue } = component
  const cv = parentElement.querySelector(".cv")
  if (!cv) return
  let s = PADS.get(parentElement)
  if (!s) {
    s = { cv, ctx: cv.getContext("2d"), strokes: [], down: false,
          msg: parentElement.querySelector(".msg") }
    PADS.set(parentElement, s)
    s.ro = new ResizeObserver(() => resize(s))
    s.ro.observe(cv)
  }
  const pos = (e) => {
    const r = cv.getBoundingClientRect()
    return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]
  }
  cv.onpointerdown = (e) => { s.down = true; cv.setPointerCapture(e.pointerId); s.strokes.push([pos(e)]); redraw(s) }
  cv.onpointermove = (e) => {
    if (!s.down) return
    const st = s.strokes[s.strokes.length - 1]
    const q = pos(e), last = st[st.length - 1]
    if (Math.hypot(q[0] - last[0], q[1] - last[1]) > 0.002) { st.push(q); redraw(s) }
  }
  cv.onpointerup = cv.onpointercancel = () => { s.down = false }
  parentElement.querySelector(".undo").onclick = () => { s.strokes.pop(); redraw(s) }
  parentElement.querySelector(".clear").onclick = () => { s.strokes = []; redraw(s) }
  parentElement.querySelector(".use").onclick = () => {
    const pts = s.strokes.filter((st) => st.length > 1)
    if (!pts.length) { s.msg.textContent = "Draw something first."; return }
    setTriggerValue("drawing", { strokes: pts, aspect: cv.clientWidth / cv.clientHeight })
  }
  resize(s)
  return () => { if (s.ro) s.ro.disconnect(); PADS.delete(parentElement) }
}
"""

_PAD = st.components.v2.component("fourier_drawing_pad", html=_PAD_HTML, css=_PAD_CSS, js=_PAD_JS)


def drawing_pad(*, key: str, on_drawing: Callable[[], None]) -> None:
    _PAD(key=key, on_drawing_change=on_drawing)
