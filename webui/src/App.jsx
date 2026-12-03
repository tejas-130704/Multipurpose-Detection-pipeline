import { useCallback, useEffect, useRef, useState } from 'react'
import { api, upload, url } from './api'
import { useStream } from './useStream'
import LeftPanel from './components/LeftPanel'
import LivePlayer from './components/LivePlayer'
import Results from './components/Results'
import History from './components/History'
import DeskAnalytics from './components/DeskAnalytics'

const todayStr = () => {
  const d = new Date()
  return new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 10)
}

const useLocal = (k, d) => {
  const [v, set] = useState(() => { try {
    const o = JSON.parse(localStorage.getItem(k)) || {}        // per-mode cfg merge: a saved UI from before a mode existed still works
    return { ...d, ...o, cfg: Object.fromEntries(Object.keys(d.cfg).map(m => [m, { ...d.cfg[m], ...o.cfg?.[m] }])) }
  } catch { return d } })
  useEffect(() => localStorage.setItem(k, JSON.stringify(v)), [k, v])
  return [v, set]
}
const DEFAULT_CFG = {
  ppe: { det_conf: 0.45, person_mode: 'crop' },
  bottle: { det_conf: 0.45, ocr: false },
  pharma: { max_side: 1024, model: '' },
  metal: { max_side: 1024, model: '' },
  custom: { use_rfdetr: true, classes: [44], det_conf: 0.45, max_crops: 4, prompt: '', model: '' },
  desk: { overlap_thr: 90, engage_s: 2, check_s: 2, det_conf: 0.45, fps: 10, leave_s: 3, model: '', persist_video: false },
}

export default function App() {
  const canvas = useRef()
  const [s, setS] = useLocal('ui', { mode: 'ppe', src: 'rtsp', rtsp: '', camera: 0, cfg: DEFAULT_CFG })
  const [files, setFiles] = useState(null)
  const [hist, setHist] = useState([])
  const [filter, setFilter] = useState('')
  const [more, setMore] = useState(true)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const [histOpen, setHistOpen] = useState(true)

  // Employee (desk) state
  const [deskAreas, setDeskAreas] = useState([])
  const [deskSnap, setDeskSnap] = useState(null)
  const [deskSnapBusy, setDeskSnapBusy] = useState(false)
  const [drawArmed, setDrawArmed] = useState(false)
  const [deskDay, setDeskDay] = useState(todayStr)
  const [deskDayData, setDeskDayData] = useState(null)
  const metaRef = useRef({ persons: [], areas: [] })
  const redrawRef = useRef(() => {})
  const uploadedVideoRef = useRef(null)
  const skipSaveRef = useRef(false)

  const onFrame = useCallback(hdr => {
    if (hdr?.mode === 'desk' && hdr.meta) {
      metaRef.current = hdr.meta
      redrawRef.current?.()
    }
  }, [])

  const { status, last, deskStats, setDeskStats } = useStream(
    canvas,
    row => setHist(h => (!filter || filter === row.pipeline ? [row, ...h] : h)),
    onFrame,
  )
  const running = status.state === 'running' || status.state === 'starting'

  const load = useCallback(async (reset) => {
    const before = !reset && hist.length ? `&before=${hist[hist.length - 1].id}` : ''
    const rows = await api(`/history?limit=50${filter ? `&pipeline=${filter}` : ''}${before}`)
    setHist(h => (reset ? rows : [...h, ...rows])); setMore(rows.length === 50)
  }, [filter, hist])
  useEffect(() => { load(true).catch(() => {}) }, [filter])        // eslint-disable-line

  const captureSnap = useCallback(async () => {
    if (s.mode !== 'desk' || running) return
    setDeskSnapBusy(true); setErr('')
    try {
      let value
      if (s.src === 'camera') value = +s.camera
      else if (s.src === 'rtsp') {
        value = s.rtsp.trim()
        if (!/^rtsps?:\/\/.+/i.test(value)) { setDeskSnap(null); return }
      } else if (s.src === 'video') {
        const f = files?.[0]
        if (!f) { setDeskSnap(null); return }
        if (uploadedVideoRef.current?.file === f) value = uploadedVideoRef.current.name
        else {
          const r = await upload('video', files)
          value = r.files[0]
          uploadedVideoRef.current = { file: f, name: value }
        }
      } else return
      const snap = await api('/desk/snapshot', { method: 'POST', body: { source: s.src, value } })
      setDeskSnap(snap)
      const lay = await api('/desk/layout?key=' + encodeURIComponent(snap.key))
      skipSaveRef.current = true
      setDeskAreas(lay.areas || [])
    } catch (e) { setDeskSnap(null); setErr(e.message) } finally { setDeskSnapBusy(false) }
  }, [s.mode, s.src, s.camera, s.rtsp, files, running])

  useEffect(() => {
    if (s.mode !== 'desk' || running) return
    const delay = s.src === 'rtsp' ? 450 : 0
    const t = setTimeout(() => { captureSnap() }, delay)
    return () => clearTimeout(t)
  }, [s.mode, s.src, s.camera, s.rtsp, files, running, captureSnap])

  useEffect(() => {
    if (s.mode !== 'desk' || !deskSnap?.key) return
    if (skipSaveRef.current) { skipSaveRef.current = false; return }
    const t = setTimeout(() => {
      api('/desk/layout', { method: 'PUT', body: { key: deskSnap.key, areas: deskAreas, settings: s.cfg.desk } }).catch(() => {})
    }, 500)
    return () => clearTimeout(t)
  }, [deskAreas, s.cfg.desk, deskSnap?.key, s.mode])

  useEffect(() => {
    if (s.mode !== 'desk') return
    api('/desk/analytics?day=' + encodeURIComponent(deskDay)).then(setDeskDayData).catch(() => {})
  }, [s.mode, deskDay])

  const start = async () => {
    setBusy(true); setErr('')
    try {
      let value
      if (s.src === 'camera') value = +s.camera
      else if (s.src === 'rtsp') value = s.rtsp.trim()
      else {
        if (!files?.length) throw new Error('Choose a file first')
        if (s.src === 'video' && uploadedVideoRef.current?.file === files[0]) value = uploadedVideoRef.current.name
        else {
          const r = await upload(s.src, files)
          value = s.src === 'video' ? r.files[0] : r.files
          if (s.src === 'video') uploadedVideoRef.current = { file: files[0], name: value }
        }
      }
      if (s.mode === 'desk') metaRef.current = { persons: [], areas: [] }
      const config = s.mode === 'desk' ? { ...s.cfg.desk, areas: deskAreas } : s.cfg[s.mode]
      await api('/session/start', { method: 'POST', body: { pipeline: s.mode, source: s.src, value, view_fps: status.view || 10, config } })
    } catch (e) { setErr(e.message) } finally { setBusy(false) }
  }
  const stop = () => api('/session/stop', { method: 'POST' }).catch(e => setErr(e.message))
  const setCfg = patch => setS(p => ({ ...p, cfg: { ...p.cfg, [p.mode]: { ...p.cfg[p.mode], ...patch } } }))

  const deskCtx = {
    areas: deskAreas, setAreas: setDeskAreas, snap: deskSnap, snapBusy: deskSnapBusy,
    retake: captureSnap, drawArmed, setDrawArmed, metaRef, redrawRef,
  }
  const analyticsData = deskStats?.day === deskDay ? deskStats : deskDayData

  return (
    <div className={`app ${s.mode !== 'desk' && !histOpen ? 'hist-closed' : ''}`}>
      <LeftPanel s={s} setS={setS} setCfg={setCfg} files={files} setFiles={setFiles} running={running} busy={busy}
        start={start} stop={stop} err={err || (status.state === 'error' ? status.error : '')} desk={deskCtx} />
      <main className="center">
        <LivePlayer canvas={canvas} status={status} mode={s.mode} desk={deskCtx} />
        {s.mode !== 'desk' && <Results last={last} mode={s.mode} />}
      </main>
      {s.mode === 'desk' ? (
        <DeskAnalytics data={analyticsData} day={deskDay} setDay={setDeskDay}
          testMode={s.src === 'video' && !s.cfg.desk.persist_video}
          onExport={() => window.open(url('/api/desk/analytics/export?day=' + encodeURIComponent(deskDay)), '_blank')}
          onReset={() => api('/desk/analytics?day=' + encodeURIComponent(deskDay), { method: 'DELETE' }).then(() => {
            setDeskDayData({ day: deskDay, observed_s: 0, zones: [] }); setDeskStats(null)
          })} />
      ) : (
        <History items={hist} more={more} onMore={() => load(false)} filter={filter} setFilter={setFilter}
          onDelete={id => setHist(h => h.filter(x => x.id !== id))} onClear={() => api('/history', { method: 'DELETE' }).then(() => setHist([]))}
          isOpen={histOpen} onToggle={() => setHistOpen(o => !o)} />
      )}
    </div>
  )
}
