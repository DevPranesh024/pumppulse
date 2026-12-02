import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api.js'
import { useAuth } from '../AuthContext.jsx'
import StatusBadge, { formatDate, pct } from '../components/StatusBadge.jsx'

export default function Dashboard() {
  const { user } = useAuth()
  const [data, setData] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => { api.dashboard().then(setData).catch((e) => setError(e.message)) }, [])

  if (error) return <div className="alert-box error">{error}</div>
  if (!data) return <p className="muted">Loading dashboard…</p>

  const stats = [
    ['Registered pumps', data.total_pumps, ''],
    ['Total analyses', data.total_analyses, ''],
    ['Normal results', data.normal_count, 'good'],
    ['Abnormal results', data.abnormal_count, 'bad'],
    ['Open alerts', data.open_alerts, data.open_alerts ? 'bad' : ''],
  ]
  const normalShare = data.total_analyses ? data.normal_count / data.total_analyses : 0

  return (
    <>
      <div className="page-head">
        <h1>Welcome, {user.name.split(' ')[0]}</h1>
        <Link to="/upload" className="btn btn-primary">+ New analysis</Link>
      </div>

      <div className="grid grid-5">
        {stats.map(([label, value, tone]) => (
          <div className={`card stat ${tone}`} key={label}>
            <div className="stat-value">{value}</div>
            <div className="muted">{label}</div>
          </div>
        ))}
      </div>

      {data.total_analyses > 0 && (
        <div className="card">
          <h3>Result split</h3>
          <div className="split-bar">
            <div className="split-normal" style={{ width: pct(normalShare) }} />
          </div>
          <p className="muted">{pct(normalShare)} normal · {pct(1 - normalShare)} abnormal</p>
        </div>
      )}

      <div className="card">
        <h3>Pump status</h3>
        {data.pumps.length === 0 ? (
          <p className="muted">No pumps yet. <Link to="/pumps">Register your first pump</Link>.</p>
        ) : (
          <table>
            <thead><tr><th>Pump</th><th>Location</th><th>Latest result</th><th>Last checked</th><th>Analyses</th><th>Open alerts</th></tr></thead>
            <tbody>
              {data.pumps.map((p) => (
                <tr key={p.pump_id}>
                  <td>{p.name}</td>
                  <td>{p.location}</td>
                  <td><StatusBadge label={p.latest?.label} /></td>
                  <td>{p.latest ? formatDate(p.latest.created_at) : '—'}</td>
                  <td>{p.analyses}</td>
                  <td>{p.open_alerts ? <Link to="/alerts" className="danger">{p.open_alerts}</Link> : 0}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <div className="card">
        <h3>Recent analyses</h3>
        {data.recent.length === 0 ? <p className="muted">No analyses yet.</p> : (
          <table>
            <thead><tr><th>Date</th><th>Pump</th><th>File</th><th>Result</th><th>Confidence</th></tr></thead>
            <tbody>
              {data.recent.map((r) => (
                <tr key={r.id}>
                  <td><Link to={`/results/${r.id}`}>{formatDate(r.created_at)}</Link></td>
                  <td>{r.pump_name}</td>
                  <td className="mono">{r.filename}</td>
                  <td><StatusBadge label={r.label} /></td>
                  <td>{pct(r.confidence)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  )
}
