import { api } from '../api'
import DeskOverlay from './DeskOverlay'

export default function LivePlayer({ canvas, status: s, mode, desk }) {
  const live = s.state === 'running'
  const isDesk = mode === 'desk'
  const showSnap = isDesk && !live && desk?.snap?.preview
  return (
    <section className="live">
      <div className="bar">
        <span className={`dot ${s.state}`} /> <b>{s.state}</b>
        {s.source && <span className="dim">{s.source}</span>}
        <span className="grow" />
        {live && <span className="m">{s.fps} fps</span>}
        {!isDesk && s.latency != null && <span className="m">VLM {s.latency}s</span>}
        {s.progress != null && <span className="m">{Math.round(s.progress * 100)}%</span>}
        {!isDesk && <div className="tabs sm" title="10 fps: RF-DETR boxes every frame + latest VLM result. 1 fps: only analysed frames.">
          {[10, 1].map(v => <button key={v} className={s.view === v ? 'on' : ''}
            onClick={() => api('/session/view', { method: 'PATCH', body: { view: v } })}>{v} fps</button>)}</div>}
      </div>
      <div className="stage">
        <div className="frame-wrap">
          {showSnap && <img className="snap-img" src={desk.snap.preview} alt="Captured first frame" />}
          <canvas ref={canvas} style={showSnap ? { display: 'none' } : undefined} />
          {isDesk && (live || showSnap) && (
            <DeskOverlay areas={desk.areas} setAreas={desk.setAreas} drawArmed={desk.drawArmed}
              setDrawArmed={desk.setDrawArmed} metaRef={desk.metaRef} redrawRef={desk.redrawRef} />
          )}
        </div>
        {s.state === 'idle' && !showSnap && (
          <p className="empty">{isDesk ? 'Pick a source to capture the first frame' : 'Pick a source and press Start'}</p>
        )}
        {s.error && s.state !== 'error' && <p className="warn ovl">{s.error}</p>}
      </div>
    </section>
  )
}
