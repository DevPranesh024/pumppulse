// All calls to the FastAPI backend go through this file.
export const API_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '')

const TOKEN_KEY = 'pumppulse_token'
export const getToken = () => localStorage.getItem(TOKEN_KEY)
export const setToken = (t) => (t ? localStorage.setItem(TOKEN_KEY, t) : localStorage.removeItem(TOKEN_KEY))

async function request(path, { method = 'GET', body, form } = {}) {
  const headers = {}
  const token = getToken()
  if (token) headers.Authorization = `Bearer ${token}`
  if (body) headers['Content-Type'] = 'application/json'

  let res
  try {
    res = await fetch(`${API_URL}${path}`, { method, headers, body: form || (body && JSON.stringify(body)) })
  } catch {
    throw new Error(`Cannot reach the PumpPulse server at ${API_URL}. Is the backend running?`)
  }

  if (res.status === 401 && token) {
    setToken(null)
    window.dispatchEvent(new Event('pumppulse-logout'))
  }
  if (res.status === 204) return null
  const data = await res.json().catch(() => null)
  if (!res.ok) {
    const detail = data?.detail
    const message = Array.isArray(detail) ? detail.map((d) => d.msg).join('; ') : detail
    throw new Error(message || `Request failed (${res.status})`)
  }
  return data
}

export const api = {
  health: () => request('/api/health'),
  register: (name, email, password) => request('/api/auth/register', { method: 'POST', body: { name, email, password } }),
  login: (email, password) => request('/api/auth/login', { method: 'POST', body: { email, password } }),
  me: () => request('/api/auth/me'),
  dashboard: () => request('/api/dashboard'),
  pumps: () => request('/api/pumps'),
  createPump: (pump) => request('/api/pumps', { method: 'POST', body: pump }),
  deletePump: (id) => request(`/api/pumps/${id}`, { method: 'DELETE' }),
  predictions: (pumpId) => request(`/api/predictions${pumpId ? `?pump_id=${pumpId}` : ''}`),
  prediction: (id) => request(`/api/predictions/${id}`),
  analyse: (pumpId, file) => {
    const form = new FormData()
    form.append('pump_id', pumpId)
    form.append('file', file)
    return request('/api/predictions', { method: 'POST', form })
  },
  alerts: (status) => request(`/api/alerts${status ? `?status=${status}` : ''}`),
  resolveAlert: (id) => request(`/api/alerts/${id}/resolve`, { method: 'PATCH' }),
}
