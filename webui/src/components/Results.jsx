const KV = ({ v }) => {
  if (v === null || v === undefined) return <i className="dim">—</i>
  if (typeof v === 'object') return <div className="kv">{Object.entries(v).map(([k, x]) => (
    <div key={k}><span>{k.replace(/_/g, ' ')}</span><KV v={x} /></div>))}</div>
  return <b>{String(v)}</b>
}

function PPE({ r }) {
  const items = r.groups.flatMap(g => g.items), worn = items.filter(i => i.status === 'worn').length
  return <>
    <h2>PPE worn <b>{worn}/{items.length}</b></h2>
    <div className="grid">{r.groups.map(g => (
      <div className="card" key={g.label}><h4>{g.label}</h4>
        {g.items.map(i => <span key={i.key} className={`pill ${i.status}`}>{i.key.includes('_') ? i.key.split('_')[1][0].toUpperCase() : ''} {i.status} {i.score.toFixed(2)}</span>)}</div>))}</div></>
}

const Bottle = ({ r }) => <div className="grid">{r.bottles.map(b => (
  <div className="card wide" key={b.id}>
    <h4>Bottle #{b.id} <span className={`pill ${b.inspection ? (b.inspection.issues.length ? 'missing' : 'worn') : 'unsure'}`}>
      {b.inspection ? (b.inspection.issues.length ? 'DEFECT' : 'OK') : b.state}</span></h4>
    {b.inspection?.issues.map(i => <span key={i} className="pill missing">{i}</span>)}
    {b.inspection && <KV v={b.inspection} />}</div>))}</div>

const PILL = { OK: 'worn', DEFECT: 'missing', UNSURE: 'unsure' }
const WRAPPER_PILL = { TRANSPARENT: 'worn', UNCERTAIN: 'unsure', OPAQUE: 'neutral' }
const METAL_LABELS = {
  LINE: 'Straight Scratch', SCUFF: 'Surface Rub', GOUGE: 'Deep Scratch',
  CORROSION: 'Rust', DISCOLOUR: 'Colour Change', CHIP: 'Broken Edge', BURR: 'Sharp Metal Edge', CRACK: 'Crack',
  GAS_PORE: 'Small Air Hole', SHRINKAGE: 'Shrinkage Hole', BLOWHOLE: 'Large Air Hole', PINHOLE: 'Tiny Holes',
  BENT: 'Bent', WARPED: 'Warped', TWISTED: 'Twisted', DENTED: 'Dent',
  CAVITY: 'Air Hole', SCRATCH: 'Scratch', DEFECT: 'Defect',
}
const fmtType = t => METAL_LABELS[t] || t
const fmtCat = c => c ? { ...c, types: (c.types || []).map(fmtType) } : c

const Metal = ({ r }) => <div className="grid">{r.items.map(i => {
  const d = i.detail || {}
  const view = {
    finish: d.finish ? d.finish[0] + d.finish.slice(1).toLowerCase() : null,
    air_holes: fmtCat(d.cavity),
    scratches: fmtCat(d.scratch),
    bending: fmtCat(d.bend),
    other_defects: (d.other || []).map(fmtType),
    score: d.score,
  }
  return <div className="card wide" key={i.id}>
    <h4>Part #{i.id} <span className="dim">{i.label}</span> <span className={`pill ${PILL[i.status]}`}>{i.status}</span></h4>
    {i.issues.map(t => <span key={t} className="pill missing">{t}</span>)}
    <KV v={view} /></div>
})}</div>

const Pharma = ({ r }) => <div className="grid">{r.items.map(i => {
  const d = i.detail || {}, op = d.wrapper
  const view = op === 'OPAQUE'
    ? { wrapper: op, opacity_score: d.opacity_score, pack: d.pack, pill: d.pill, pills: 'n/a (opaque)',
        damaged_pills: d.damaged_pills, strip_damage: d.strip_damage, print_legible: d.print_legible, score: d.score }
    : d
  return <div className="card wide" key={i.id}>
    <h4>Strip #{i.id} <span className="dim">{i.label}</span> <span className={`pill ${PILL[i.status]}`}>{i.status}</span>
      {op && <span className={`pill ${WRAPPER_PILL[op] || 'neutral'}`}>{op}{d.opacity_score != null ? ` ${d.opacity_score.toFixed(2)}` : ''}</span>}</h4>
    {i.issues.map(t => <span key={t} className="pill missing">{t}</span>)}
    <KV v={view} /></div>
})}</div>

const Custom = ({ r }) => <div className="grid">{r.items.map(i => (
  <div className="card wide" key={i.n}>
    <div className="row">{i.crop && <img className="crop" src={i.crop} alt="" />}
      <div><h4>#{i.n} {i.class} <span className="dim">{i.conf} · {i.latency}s</span></h4></div></div>
    <pre className="out">{i.text}</pre></div>))}</div>

export default function Results({ last }) {
  return (
    <section className="results">
      {!last ? <p className="dim">Results of the latest analysed frame appear here hello.</p> : <>
        <div className="dim">{last.pipeline} · {new Date(last.ts * 1000).toLocaleTimeString()} · {last.summary}</div>
        {last.pipeline === 'ppe' && <PPE r={last.result} />}
        {last.pipeline === 'bottle' && <Bottle r={last.result} />}
        {last.pipeline === 'pharma' && <Pharma r={last.result} />}
        {last.pipeline === 'metal' && <Metal r={last.result} />}
        {last.pipeline === 'custom' && <Custom r={last.result} />}</>}
    </section>
  )
}
