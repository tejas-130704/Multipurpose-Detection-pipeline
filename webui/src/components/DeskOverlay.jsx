import { useEffect, useRef } from 'react'

export const DESK_COLORS = {
  areaVacant: '#dc2626',
  areaVacantFill: 'rgba(220, 38, 38, 0.16)',
  areaEngaged: '#16a34a',
  areaEngagedFill: 'rgba(22, 163, 74, 0.18)',
  checking: '#ffffff',
  working: '#16a34a',
  idle: '#dc2626',
  unverified: '#d97706',
  visitor: '#94a3b8',
}

const fmtTimer = sec => {
  const s = Math.max(0, Math.floor(sec || 0))
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`
}

const inPoly = (px, py, pts) => {
  let inside = false
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const [xi, yi] = pts[i], [xj, yj] = pts[j]
    if (((yi > py) !== (yj > py)) && (px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi)) inside = !inside
  }
  return inside
}

const orderQuad = pts => {
  const ccw = (a, b, c) => (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])
  const cross = (a, b, c, d) => ((ccw(c, d, a) * ccw(c, d, b)) < 0) && ((ccw(a, b, c) * ccw(a, b, d)) < 0)
  if (cross(pts[0], pts[1], pts[2], pts[3]) || cross(pts[1], pts[2], pts[3], pts[0])) {
    const cx = pts.reduce((s, p) => s + p[0], 0) / pts.length
    const cy = pts.reduce((s, p) => s + p[1], 0) / pts.length
    return [...pts].sort((a, b) => Math.atan2(a[1] - cy, a[0] - cx) - Math.atan2(b[1] - cy, b[0] - cx))
  }
  return pts
}

export default function DeskOverlay({ areas, setAreas, drawArmed, setDrawArmed, metaRef, redrawRef }) {
  const cvRef = useRef()
  const draftRef = useRef([])
  const cursorRef = useRef(null)
  const dragRef = useRef(null)
  const areasRef = useRef(areas); areasRef.current = areas
  const armedRef = useRef(drawArmed); armedRef.current = drawArmed

  const draw = () => {
    const cv = cvRef.current
    if (!cv) return
    const W = cv.width, H = cv.height
    if (!W || !H) return
    const ctx = cv.getContext('2d')
    ctx.clearRect(0, 0, W, H)

    const meta = metaRef.current || { persons: [], areas: [] }
    const areaState = Object.fromEntries((meta.areas || []).map(a => [a.id, a.state]))

    for (const a of areasRef.current) {
      if (!a.points?.length) continue
      const eng = areaState[a.id] === 'engaged'
      const stroke = eng ? DESK_COLORS.areaEngaged : DESK_COLORS.areaVacant
      const fill = eng ? DESK_COLORS.areaEngagedFill : DESK_COLORS.areaVacantFill
      ctx.beginPath()
      a.points.forEach(([x, y], idx) => (idx ? ctx.lineTo(x * W, y * H) : ctx.moveTo(x * W, y * H)))
      ctx.closePath()
      ctx.fillStyle = fill
      ctx.fill()
      ctx.lineWidth = 2
      ctx.strokeStyle = stroke
      ctx.stroke()

      const [lx, ly] = a.points[0]
      ctx.font = '600 12px system-ui, sans-serif'
      const tw = ctx.measureText(a.name).width
      const tx = Math.max(2, Math.min(W - tw - 10, lx * W)), ty = Math.max(18, ly * H - 4)
      ctx.fillStyle = stroke
      ctx.fillRect(tx, ty - 15, tw + 8, 17)
      ctx.fillStyle = '#fff'
      ctx.fillText(a.name, tx + 4, ty - 3)

      for (const [hx, hy] of a.points) {
        ctx.beginPath()
        ctx.arc(hx * W, hy * H, 4.5, 0, Math.PI * 2)
        ctx.fillStyle = '#fff'
        ctx.fill()
        ctx.lineWidth = 2
        ctx.strokeStyle = stroke
        ctx.stroke()
      }
    }

    for (const p of meta.persons || []) {
      const [x1, y1, x2, y2] = p.bbox
      const col = DESK_COLORS[p.state] || DESK_COLORS.visitor
      const rx = x1 * W, ry = y1 * H, rw = (x2 - x1) * W, rh = (y2 - y1) * H
      ctx.lineWidth = 2.5
      ctx.strokeStyle = col
      ctx.strokeRect(rx, ry, rw, rh)
      const label = p.state === 'idle' && p.timer != null
        ? fmtTimer(p.timer)
        : p.state === 'visitor' ? `#${p.id}` : p.state
      ctx.font = '700 11px ui-monospace, monospace'
      const tw = ctx.measureText(label).width
      const ly = ry >= 18 ? ry - 18 : ry + 2
      ctx.fillStyle = p.state === 'checking' ? 'rgba(15,23,42,0.85)' : col
      ctx.fillRect(rx, ly, tw + 8, 16)
      ctx.fillStyle = '#fff'
      ctx.fillText(label, rx + 4, ly + 12)
    }

    const d = draftRef.current
    if (armedRef.current && d.length) {
      ctx.beginPath()
      d.forEach(([x, y], idx) => (idx ? ctx.lineTo(x * W, y * H) : ctx.moveTo(x * W, y * H)))
      if (cursorRef.current) ctx.lineTo(cursorRef.current[0] * W, cursorRef.current[1] * H)
      ctx.setLineDash([5, 4])
      ctx.lineWidth = 2
      ctx.strokeStyle = DESK_COLORS.areaVacant
      ctx.stroke()
      ctx.setLineDash([])
      d.forEach(([x, y], idx) => {
        ctx.beginPath()
        ctx.arc(x * W, y * H, 7, 0, Math.PI * 2)
        ctx.fillStyle = DESK_COLORS.areaVacant
        ctx.fill()
        ctx.fillStyle = '#fff'
        ctx.font = '700 10px ui-monospace, monospace'
        ctx.fillText(String(idx + 1), x * W - 3, y * H + 3.5)
      })
    }
  }

  redrawRef.current = draw

  useEffect(() => {
    const cv = cvRef.current
    if (!cv) return
    const ro = new ResizeObserver(() => {
      const r = cv.getBoundingClientRect()
      if (r.width && r.height) { cv.width = Math.round(r.width); cv.height = Math.round(r.height); draw() }
    })
    ro.observe(cv)
    return () => ro.disconnect()
  }, []) // eslint-disable-line

  useEffect(() => { draw() }, [areas, drawArmed]) // eslint-disable-line

  useEffect(() => {
    if (!drawArmed) { draftRef.current = []; cursorRef.current = null; draw() }
    const onKey = e => {
      if (e.key === 'Escape' && armedRef.current) { draftRef.current = []; setDrawArmed(false) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [drawArmed, setDrawArmed]) // eslint-disable-line

  const normPt = e => {
    const r = cvRef.current.getBoundingClientRect()
    return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))]
  }

  const onDown = e => {
    const [nx, ny] = normPt(e)
    if (armedRef.current) {
      const next = [...draftRef.current, [nx, ny]]
      if (next.length >= 4) {
        const ordered = orderQuad(next)
        const id = 'a_' + Date.now().toString(36)
        setAreas(prev => [...prev, { id, name: `Area ${prev.length + 1}`, points: ordered }])
        draftRef.current = []; cursorRef.current = null
        setDrawArmed(false)
      } else {
        draftRef.current = next
        draw()
      }
      return
    }
    const r = cvRef.current.getBoundingClientRect()
    for (let ai = areasRef.current.length - 1; ai >= 0; ai--) {
      const pts = areasRef.current[ai].points
      for (let pi = 0; pi < pts.length; pi++) {
        if (Math.hypot((pts[pi][0] - nx) * r.width, (pts[pi][1] - ny) * r.height) <= 10) {
          dragRef.current = { kind: 'pt', ai, pi }
          cvRef.current.setPointerCapture(e.pointerId)
          return
        }
      }
      if (inPoly(nx, ny, pts)) {
        dragRef.current = { kind: 'move', ai, startX: nx, startY: ny, orig: pts.map(p => [...p]) }
        cvRef.current.setPointerCapture(e.pointerId)
        return
      }
    }
  }

  const onMove = e => {
    const [nx, ny] = normPt(e)
    if (armedRef.current) { cursorRef.current = [nx, ny]; draw(); return }
    const d = dragRef.current
    if (!d) return
    setAreas(prev => prev.map((a, idx) => {
      if (idx !== d.ai) return a
      if (d.kind === 'pt') {
        const pts = a.points.map((p, i) => (i === d.pi ? [nx, ny] : p))
        return { ...a, points: pts }
      }
      const dx = nx - d.startX, dy = ny - d.startY
      const minX = Math.min(...d.orig.map(p => p[0])), maxX = Math.max(...d.orig.map(p => p[0]))
      const minY = Math.min(...d.orig.map(p => p[1])), maxY = Math.max(...d.orig.map(p => p[1]))
      const cdx = Math.min(1 - maxX, Math.max(-minX, dx)), cdy = Math.min(1 - maxY, Math.max(-minY, dy))
      return { ...a, points: d.orig.map(([x, y]) => [x + cdx, y + cdy]) }
    }))
  }

  const onUp = () => { dragRef.current = null }

  return (
    <canvas ref={cvRef} className={`desk-ovl ${drawArmed ? 'arm' : ''}`}
      onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={onUp} />
  )
}
