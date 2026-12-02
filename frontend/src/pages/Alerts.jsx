import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api.js'
import { formatDate } from '../components/StatusBadge.jsx'

export default function Alerts() {
  const [filter, setFilter] = useState('open')
  const [alerts, setAlerts] = useState(null)
  const [error, setError] = useState('')

  const load = () => api.alerts(filter).then(setAlerts).catch((e) => setError(e.message))
  useEffect(() => { load() }, [filter])

  const resolve = async (id) => {
    try {
      await api.resolveAlert(id)
      load()
    } catch (err) {
      setError(err.message)
    }
  }

  return (
    <>
      <div className="page-head">
        <h1>Maintenance alerts</h1>
        <div className="tabs">
          {['open', 'resolved', ''].map((f) => (
            <button key={f || 'all'} className={`tab ${filter === f ? 'active' : ''}`} onClick={() => setFilter(f)}>
              {f ? f[0].toUpperCase() + f.slice(1) : 'All'}
            </button>
          ))}
        </div>
      </div>
      {error && <div className="alert-box error">{error}</div>}
      {!alerts ? <p className="muted">Loading…</p> : alerts.length === 0 ? (
        <div className="card"><p className="muted">No {filter} alerts.</p></div>
      ) : alerts.map((a) => (
        <div key={a.id} className={`card alert-card ${a.severity} ${a.status}`}>
          <div>
            <div className="row">
              <span className={`badge badge-${a.severity}`}>{a.severity.toUpperCase()}</span>
              <b>{a.pump_name}</b>
              <span className="muted small">{formatDate(a.created_at)}</span>
            </div>
            <p>{a.message}</p>
            <Link to={`/results/${a.prediction_id}`} className="small">View analysis →</Link>
            {a.resolved_at && <span className="muted small"> · Resolved {formatDate(a.resolved_at)}</span>}
          </div>
          {a.status === 'open' && <button className="btn btn-ghost" onClick={() => resolve(a.id)}>Mark inspected</button>}
        </div>
      ))}
    </>
  )
}
