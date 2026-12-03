import { useEffect, useRef, useState } from 'react'
import { wsUrl } from './api'

/** WebSocket: binary = [u32 header-len][json header][jpeg] drawn on the canvas, text = status / keyframe / desk events. */
export function useStream(canvasRef, onKeyframe, onFrame, onDesk) {
  const [status, setStatus] = useState({ state: 'idle', view: 10 })
  const [last, setLast] = useState(null)
  const [deskStats, setDeskStats] = useState(null)
  const cb = useRef(onKeyframe); cb.current = onKeyframe
  const frameCb = useRef(onFrame); frameCb.current = onFrame
  const deskCb = useRef(onDesk); deskCb.current = onDesk

  useEffect(() => {
    let ws, dead = false, timer
    const open = () => {
      ws = new WebSocket(wsUrl()); ws.binaryType = 'arraybuffer'
      ws.onmessage = async e => {
        if (typeof e.data === 'string') {
          const m = JSON.parse(e.data)
          if (m.type === 'status') setStatus(m)
          else if (m.type === 'keyframe') { setLast({ ...m.row, result: m.result }); cb.current(m.row) }
          else if (m.type === 'desk') { setDeskStats(m); deskCb.current?.(m) }
          return
        }
        const n = new DataView(e.data).getUint32(0)
        const hdr = n ? JSON.parse(new TextDecoder().decode(new Uint8Array(e.data, 4, n))) : {}
        const bmp = await createImageBitmap(new Blob([e.data.slice(4 + n)], { type: 'image/jpeg' }))
        const c = canvasRef.current
        if (c) { c.width = bmp.width; c.height = bmp.height; c.getContext('2d').drawImage(bmp, 0, 0) }
        bmp.close()
        frameCb.current?.(hdr)
      }
      ws.onclose = () => { if (!dead) timer = setTimeout(open, 1500) }
    }
    open()
    return () => { dead = true; clearTimeout(timer); ws && ws.close() }
  }, [canvasRef])

  return { status, last, deskStats, setDeskStats }
}
