import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api.js'
import { formatDate } from '../components/StatusBadge.jsx'

const empty = { name: '', location: '', pump_type: 'Centrifugal', power_hp: '', notes: '' }

export default function Pumps() {
  const [pumps, setPumps] = useState([])
  const [form, setForm] = useState(empty)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')

  const load = () => api.pumps().then(setPumps).catch((e) => setError(e.message))
  useEffect(() => { load() }, [])

  const submit = async (e) => {
    e.preventDefault()
    setError('')
    setMessage('')
    try {
      const pump = await api.createPump({ ...form, power_hp: form.power_hp ? Number(form.power_hp) : null, notes: form.notes || null })
      setMessage(`Pump "${pump.name}" registered.`)
      setForm(empty)
      load()
    } catch (err) {
      setError(err.message)
    }
  }

  const remove = async (pump) => {
    if (!window.confirm(`Delete "${pump.name}" and all its analyses and alerts?`)) return
    try {
      await api.deletePump(pump.id)
      load()
    } catch (err) {
      setError(err.message)
    }
  }

  const field = (key) => ({ value: form[key], onChange: (e) => setForm({ ...form, [key]: e.target.value }) })

  return (
    <>
      <h1>Pumps</h1>
      <div className="grid grid-2">
        <form className="card form" onSubmit={submit}>
          <h3>Register a pump</h3>
          {error && <div className="alert-box error">{error}</div>}
          {message && <div className="alert-box success">{message} <Link to="/upload">Analyse it now →</Link></div>}
          <label>Pump name<input required placeholder="e.g. Hostel Block A main pump" {...field('name')} /></label>
          <label>Location<input required placeholder="e.g. Ground floor pump room" {...field('location')} /></label>
          <label>Pump type
            <select {...field('pump_type')}>
              <option>Centrifugal</option><option>Submersible</option><option>Booster</option><option>Jet</option><option>Other</option>
            </select>
          </label>
          <label>Power (HP, optional)<input type="number" step="0.1" min="0.1" {...field('power_hp')} /></label>
          <label>Notes (optional)<textarea rows={2} {...field('notes')} /></label>
          <button className="btn btn-primary">Register pump</button>
        </form>

        <div className="card">
          <h3>Your pumps ({pumps.length})</h3>
          {pumps.length === 0 ? <p className="muted">No pumps registered yet.</p> : (
            <ul className="pump-list">
              {pumps.map((p) => (
                <li key={p.id}>
                  <div>
                    <b>{p.name}</b>
                    <div className="muted">{p.location} · {p.pump_type}{p.power_hp ? ` · ${p.power_hp} HP` : ''}</div>
                    <div className="muted small">Added {formatDate(p.created_at)}</div>
                  </div>
                  <div className="row">
                    <Link className="btn btn-ghost btn-sm" to={`/history?pump=${p.id}`}>History</Link>
                    <button className="btn btn-danger btn-sm" onClick={() => remove(p)}>Delete</button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </>
  )
}
