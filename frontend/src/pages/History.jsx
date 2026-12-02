import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { api } from '../api.js'
import StatusBadge, { formatDate, pct } from '../components/StatusBadge.jsx'

export default function History() {
  const [params, setParams] = useSearchParams()
  const pumpFilter = params.get('pump') || ''
  const [pumps, setPumps] = useState([])
  const [rows, setRows] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => { api.pumps().then(setPumps).catch(() => {}) }, [])
  useEffect(() => { api.predictions(pumpFilter).then(setRows).catch((e) => setError(e.message)) }, [pumpFilter])

  return (
    <>
      <div className="page-head">
        <h1>Analysis history</h1>
        <select value={pumpFilter} onChange={(e) => setParams(e.target.value ? { pump: e.target.value } : {})}>
          <option value="">All pumps</option>
          {pumps.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
        </select>
      </div>
      {error && <div className="alert-box error">{error}</div>}
      <div className="card">
        {!rows ? <p className="muted">Loading…</p> : rows.length === 0 ? (
          <p className="muted">No analyses yet. <Link to="/upload">Upload a recording</Link>.</p>
        ) : (
          <table>
            <thead><tr><th>Date</th><th>Pump</th><th>File</th><th>Result</th><th>Confidence</th><th>P(abnormal)</th><th></th></tr></thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id}>
                  <td>{formatDate(r.created_at)}</td>
                  <td>{r.pump_name}</td>
                  <td className="mono">{r.filename}</td>
                  <td><StatusBadge label={r.label} /></td>
                  <td>{pct(r.confidence)}</td>
                  <td>{r.prob_abnormal.toFixed(3)}</td>
                  <td><Link to={`/results/${r.id}`}>Details</Link></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  )
}
