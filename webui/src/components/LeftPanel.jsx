import { useEffect, useState } from 'react'
import { api } from '../api'

const MODES = [['ppe', 'PPE'], ['bottle', 'Bottle'], ['pharma', 'Pharma'], ['metal', 'Metal'], ['custom', 'Custom'], ['desk', 'Employee']]
const SRCS = [['camera', 'Camera'], ['rtsp', 'RTSP'], ['video', 'Video'], ['images', 'Images']]

const Slider = ({ label, v, set, min = 0.1, max = 0.95, step = 0.05 }) => (
  <label className="fld">{label} <b>{v}</b>
    <input type="range" min={min} max={max} step={step} value={v} onChange={e => set(+e.target.value)} /></label>
)

function ClassPicker({ value, onChange }) {
  const [all, setAll] = useState([]); const [q, setQ] = useState('')
  useEffect(() => { api('/classes').then(setAll).catch(() => {}) }, [])
  const name = id => all.find(c => c.id === id)?.name || id
  const tog = id => onChange(value.includes(id) ? value.filter(x => x !== id) : [...value, id])
  return (
    <div className="fld">Classes <b>{value.length} / 80</b>
      <div className="chips">{value.map(id => <button key={id} className="chip on" onClick={() => tog(id)}>{name(id)} ×</button>)}</div>
      <input placeholder="search classes…" value={q} onChange={e => setQ(e.target.value)} />
      <div className="cls">{all.filter(c => c.name.includes(q.toLowerCase())).map(c => (
        <label key={c.id}><input type="checkbox" checked={value.includes(c.id)} onChange={() => tog(c.id)} /> {c.name}</label>))}</div>
    </div>
  )
}

export default function LeftPanel({ s, setS, setCfg, files, setFiles, running, busy, start, stop, err, desk }) {
  const c = s.cfg[s.mode]
  const [cams, setCams] = useState([]); const [test, setTest] = useState(null)
  const loadCams = () => api('/cameras').then(setCams).catch(() => {})
  useEffect(() => { loadCams() }, [])
  const testRtsp = () => { setTest({ busy: true }); api('/rtsp/test', { method: 'POST', body: { url: s.rtsp.trim() } }).then(setTest).catch(e => setTest({ error: e.message })) }

  return (
    <aside className="side left">
      <h1>S2P <span>Eye 2.0</span></h1>
      <div className="tabs">{MODES.map(([k, l]) => (
        <button key={k} className={s.mode === k ? 'on' : ''} disabled={running}
          onClick={() => setS(p => ({ ...p, mode: k, src: k === 'desk' && p.src === 'images' ? 'camera' : p.src }))}>{l}</button>))}</div>

      <h3>Source</h3>
      <div className="tabs sm">{SRCS.map(([k, l]) => (
        <button key={k} className={s.src === k ? 'on' : ''} disabled={running || (s.mode === 'desk' && k === 'images')}
          onClick={() => { setS(p => ({ ...p, src: k })); setFiles(null) }}>{l}</button>))}</div>
      <fieldset disabled={running}>
        {s.src === 'camera' && <div className="row">
          <select value={s.camera} onChange={e => setS(p => ({ ...p, camera: e.target.value }))}>
            {!cams.length && <option value={0}>/dev/video0 (default)</option>}
            {cams.map(x => <option key={x.index} value={x.index}>{x.name}</option>)}</select>
          <button onClick={loadCams}>↻</button></div>}
        {s.src === 'rtsp' && <>
          <input placeholder="rtsp://user:pass@192.168.1.10:554/stream" value={s.rtsp} onChange={e => setS(p => ({ ...p, rtsp: e.target.value }))} />
          <button onClick={testRtsp} disabled={!s.rtsp}>Test connection</button>
          {test?.busy && <p className="dim">connecting…</p>}
          {test?.error && <p className="bad">{test.error}</p>}
          {test?.preview && <img className="prev" src={test.preview} alt="preview" />}</>}
        {s.src === 'video' && <input type="file" accept="video/*" onChange={e => setFiles(e.target.files)} />}
        {s.src === 'images' && <input type="file" accept="image/*" multiple onChange={e => setFiles(e.target.files)} />}
      </fieldset>

      <h3>{MODES.find(m => m[0] === s.mode)[1]} settings</h3>
      <fieldset disabled={running}>
        {s.mode === 'ppe' && <>
          <Slider label="Person confidence" v={c.det_conf} set={v => setCfg({ det_conf: v })} />
          <label className="fld">Person mode<select value={c.person_mode} onChange={e => setCfg({ person_mode: e.target.value })}>
            <option value="crop">crop (largest person)</option><option value="gate">gate (full frame)</option></select></label></>}
        {s.mode === 'bottle' && <>
          <Slider label="Bottle confidence" v={c.det_conf} set={v => setCfg({ det_conf: v })} />
          <label className="chk"><input type="checkbox" checked={c.ocr} onChange={e => setCfg({ ocr: e.target.checked })} /> Label OCR (needs OCR engines)</label></>}
        {(s.mode === 'pharma' || s.mode === 'metal') && <>
          <Slider label="Image size (px)" v={c.max_side} set={v => setCfg({ max_side: v })} min={512} max={1600} step={128} />
          <p className="dim">No detector: the full frame goes to the VLM once per second, boxes come from the VLM. Larger size = finer defects, more tokens.</p>
          <label className="fld">Model (optional)<input placeholder="LLM_MODEL from .env" value={c.model} onChange={e => setCfg({ model: e.target.value })} /></label></>}
        {s.mode === 'custom' && <>
          <label className="chk"><input type="checkbox" checked={c.use_rfdetr} onChange={e => setCfg({ use_rfdetr: e.target.checked })} /> Use RF-DETR (crop objects → Qwen)</label>
          {c.use_rfdetr ? <>
            <ClassPicker value={c.classes} onChange={v => setCfg({ classes: v })} />
            <Slider label="Confidence" v={c.det_conf} set={v => setCfg({ det_conf: v })} />
            <Slider label="Max crops / frame" v={c.max_crops} set={v => setCfg({ max_crops: v })} min={1} max={10} step={1} /></>
            : <p className="dim">Off: the whole frame goes to Qwen once per second.</p>}
          <label className="fld">Prompt<textarea rows={5} placeholder="e.g. Describe the colour and condition of this object." value={c.prompt} onChange={e => setCfg({ prompt: e.target.value })} /></label>
          <label className="fld">Model (optional)<input placeholder="QWEN_MODEL from .env" value={c.model} onChange={e => setCfg({ model: e.target.value })} /></label></>}
      </fieldset>

      {s.mode === 'desk' && <>
        <h3>Areas</h3>
        <div className="row">
          <button className={desk.drawArmed ? 'chip on' : ''} disabled={!running && !desk.snap?.preview}
            onClick={() => desk.setDrawArmed(a => !a)}>＋ Draw area</button>
          <button disabled={running || desk.snapBusy} onClick={desk.retake}>Retake frame</button>
          <button disabled={!desk.areas.length} onClick={() => desk.setAreas([])}>Clear</button>
        </div>
        <p className="dim" style={{ margin: 0, fontSize: 12 }}>
          {desk.drawArmed ? 'Click 4 points on the frame (Esc to cancel).' : 'Draw the working areas on this frame, then press Start.'}
        </p>
        {desk.areas.map(a => (
          <div className="row area-row" key={a.id}>
            <input value={a.name} onChange={e => desk.setAreas(p => p.map(x => (x.id === a.id ? { ...x, name: e.target.value } : x)))} />
            <button title="Delete area" onClick={() => desk.setAreas(p => p.filter(x => x.id !== a.id))}>✕</button>
          </div>
        ))}

        <h3>Settings</h3>
        <fieldset disabled={running}>
          <label className="fld" title="Lower if seated person is partially hidden by desk">Overlap % <b>{c.overlap_thr}</b>
            <input type="range" min={50} max={100} step={5} value={c.overlap_thr} onChange={e => setCfg({ overlap_thr: +e.target.value })} /></label>
          <Slider label="Engage time (s)" v={c.engage_s} set={v => setCfg({ engage_s: v })} min={1} max={10} step={1} />
          <Slider label="Check every (s)" v={c.check_s} set={v => setCfg({ check_s: v })} min={1} max={10} step={1} />
          <Slider label="Person confidence" v={c.det_conf} set={v => setCfg({ det_conf: v })} />
          <div className="fld">FPS
            <div className="tabs sm">{[10, 15, 20].map(f => (
              <button key={f} className={c.fps === f ? 'on' : ''} onClick={() => setCfg({ fps: f })}>{f}</button>))}</div>
          </div>
          <details className="adv">
            <summary>Advanced</summary>
            <div className="fld" style={{ marginTop: 8 }}>
              <Slider label="Leave grace (s)" v={c.leave_s} set={v => setCfg({ leave_s: v })} min={1} max={10} step={1} />
              <label className="fld">Model (optional)<input placeholder="LLM_MODEL from .env" value={c.model} onChange={e => setCfg({ model: e.target.value })} /></label>
              {s.src === 'video' && (
                <label className="chk"><input type="checkbox" checked={!!c.persist_video}
                  onChange={e => setCfg({ persist_video: e.target.checked })} /> Save video test to analytics</label>
              )}
            </div>
          </details>
        </fieldset>
      </>}

      {err && <p className="bad">{err}</p>}
      {running ? <button className="go stop" onClick={stop}>■ Stop</button>
        : <button className="go" onClick={start} disabled={busy}>{busy ? 'Starting…' : '▶ Start'}</button>}
    </aside>
  )
}
