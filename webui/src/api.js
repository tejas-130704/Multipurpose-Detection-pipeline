const T = new URLSearchParams(location.search).get('token') || sessionStorage.getItem('t') || ''
if (T) sessionStorage.setItem('t', T)

export const url = u => (T ? u + (u.includes('?') ? '&' : '?') + 'token=' + encodeURIComponent(T) : u)
export const wsUrl = () => url(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/stream`)

export async function api(path, { method = 'GET', body } = {}) {
  const form = body instanceof FormData
  const r = await fetch('/api' + path, {
    method,
    headers: { ...(T && { 'x-token': T }), ...(body && !form && { 'Content-Type': 'application/json' }) },
    body: body && (form ? body : JSON.stringify(body)),
  })
  const j = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(typeof j.detail === 'string' ? j.detail : r.statusText)
  return j
}

export const upload = (kind, files) => {
  const f = new FormData()
  ;[...files].forEach(x => f.append('files', x))
  return api('/upload/' + kind, { method: 'POST', body: f })
}
