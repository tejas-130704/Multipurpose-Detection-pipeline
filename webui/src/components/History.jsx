import { useEffect, useState } from 'react'
import { api, url } from '../api'

function Modal({ id, onClose, onDelete }) {
  const [d, setD] = useState(null)
  useEffect(() => { api('/history/' + id).then(setD).catch(() => {}) }, [id])
  return (
    <div className="modal" onClick={onClose}>
      <div className="box" onClick={e => e.stopPropagation()}>
        {d && <>
          <img src={url(d.image)} alt="" />
          <div className="side-json"><div className="row"><b>{d.pipeline} · {d.summary}</b><span className="grow" />
            <button onClick={() => api('/history/' + id, { method: 'DELETE' }).then(() => { onDelete(id); onClose() })}>Delete</button>
            <button onClick={onClose}>✕</button></div>
            <pre className="out">{JSON.stringify(d.result, (k, v) => (k === 'crop' ? undefined : v), 2)}</pre></div></>}
      </div>
    </div>
  )
}

export default function History({ items, more, onMore, filter, setFilter, onDelete, onClear, isOpen = true, onToggle }) {
  const [open, setOpen] = useState(null)
  return (
    <aside className={`side right ${isOpen ? '' : 'closed'}`}>
      <div className="row" style={!isOpen ? { justifyContent: 'center', width: '100%' } : undefined}>
        {isOpen && <h3>History <span className="dim">newest first</span></h3>}
        {isOpen && <span className="grow" />}
        {isOpen && <button onClick={() => confirm('Delete all history?') && onClear()}>Clear</button>}
        <button className="burger" title={isOpen ? "Close history" : "Open history"} onClick={onToggle}>
          <svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor">
            <rect y="2" width="16" height="2" rx="1" />
            <rect y="7" width="16" height="2" rx="1" />
            <rect y="12" width="16" height="2" rx="1" />
          </svg>
        </button>
      </div>
      {isOpen && <>
        <div className="tabs sm">{[['', 'All'], ['ppe', 'PPE'], ['bottle', 'Bottle'], ['pharma', 'Pharma'], ['metal', 'Metal'], ['custom', 'Custom']].map(([k, l]) => (
          <button key={k} className={filter === k ? 'on' : ''} onClick={() => setFilter(k)}>{l}</button>))}</div>
        <div className="list">
          {items.map(r => (
            <button key={r.id} className="item" onClick={() => setOpen(r.id)}>
              <img src={url(r.thumb)} alt="" loading="lazy" />
              <span><b>{r.pipeline}</b> {r.summary}</span>
              <small>{new Date(r.ts * 1000).toLocaleString()}</small></button>))}
          {!items.length && <p className="dim">No detections yet.</p>}
          {more && items.length > 0 && <button onClick={onMore}>Load more</button>}
        </div>
      </>}
      {open && <Modal key={open} id={open} onClose={() => setOpen(null)} onDelete={id => { onDelete(id); setOpen(null) }} />}
    </aside>
  )
}
