const hms = sec => {
  const s = Math.max(0, Math.round(sec || 0))
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`
}

const mmss = sec => {
  const s = Math.max(0, Math.round(sec || 0))
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`
}

const clk = ts => (ts ? new Date(ts * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }) : '—')

export default function DeskAnalytics({ data, day, setDay, testMode, onExport, onReset }) {
  const obs = data?.observed_s || 0
  const zones = data?.zones || []
  const totWork = zones.reduce((s, z) => s + (z.working_s || 0), 0)
  const totUtil = obs > 0 && zones.length ? Math.round((100 * totWork) / (obs * zones.length)) : 0

  return (
    <aside className="side right">
      <div className="row">
        <h3>Analytics</h3>
        <span className="grow" />
        <button onClick={onExport}>CSV</button>
        <button onClick={() => confirm(`Reset analytics for ${day}?`) && onReset()}>Reset</button>
      </div>
      <div className="row">
        <input type="date" value={day} onChange={e => setDay(e.target.value)} />
      </div>
      {testMode && <span className="pill unsure">test mode: not saved</span>}
      <div className="card">
        <div className="row"><b>Totals</b><span className="grow" /><span className="m">{totUtil}% util</span></div>
        <div className="kv">
          <div><span>observed</span><b>{hms(obs)}</b></div>
          <div><span>total working</span><b>{hms(totWork)}</b></div>
        </div>
      </div>
      <div className="list">
        {zones.map(z => {
          const denom = obs || (z.present_s + z.vacant_s) || 1
          const util = obs > 0 ? Math.round((100 * z.working_s) / obs) : 0
          const wPct = (100 * z.working_s) / denom, iPct = (100 * z.idle_s) / denom
          const uPct = (100 * z.unverified_s) / denom, vPct = Math.max(0, 100 - wPct - iPct - uPct)
          return (
            <div className="card" key={z.id}>
              <div className="row">
                <span className={`dot ${z.state === 'engaged' ? 'running' : 'error'}`} />
                <b>{z.name}</b>
                <span className="grow" />
                <span className="m">{util}%</span>
              </div>
              <div className="dbar" title="Green: working · Red: not working · Amber: unverified · Grey: vacant">
                <i style={{ width: `${wPct}%`, background: 'var(--ok)' }} />
                <i style={{ width: `${iPct}%`, background: 'var(--bad)' }} />
                <i style={{ width: `${uPct}%`, background: 'var(--warn)' }} />
                <i style={{ width: `${vPct}%`, background: 'var(--line)' }} />
              </div>
              <div className="kv" style={{ marginLeft: 0 }}>
                <div><span>present</span><b>{hms(z.present_s)}</b></div>
                <div><span>working</span><b>{hms(z.working_s)}</b></div>
                <div><span>not working</span><b>{hms(z.idle_s)}</b></div>
                <div><span>vacant</span><b>{hms(z.vacant_s)}</b></div>
                <div><span>entries / idle ep.</span><b>{z.entries} / {z.idle_episodes}</b></div>
                <div><span>longest idle</span><b>{mmss(z.longest_idle_s)}</b></div>
                <div><span>first–last seen</span><b>{clk(z.first_seen)} – {clk(z.last_seen)}</b></div>
              </div>
            </div>
          )
        })}
        {!zones.length && <p className="dim">Draw working areas and press Start to track daily time.</p>}
      </div>
    </aside>
  )
}
