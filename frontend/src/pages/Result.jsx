import { useEffect, useState } from 'react'
import { Link, useLocation, useParams } from 'react-router-dom'
import { api } from '../api.js'
import Spectrogram from '../components/Spectrogram.jsx'
import StatusBadge, { formatDate, pct } from '../components/StatusBadge.jsx'

export default function Result() {
  const { id } = useParams()
  const location = useLocation()
  // Right after an upload the full result (with spectrogram) arrives via router state;
  // when opened from history we fetch the stored record instead.
  const [result, setResult] = useState(location.state?.result || null)
  const [error, setError] = useState('')

  useEffect(() => {
    if (!result || String(result.id) !== id) api.prediction(id).then(setResult).catch((e) => setError(e.message))
  }, [id])

  if (error) return <div className="alert-box error">{error}</div>
  if (!result) return <p className="muted">Loading result…</p>

  const abnormal = result.label === 'abnormal'

  return (
    <>
      <div className={`card result-hero ${result.label}`}>
        <div>
          <h1>{abnormal ? 'Abnormal sound detected' : 'Pump sounds normal'}</h1>
          <p>
            {abnormal
              ? 'The recording differs from normal pump behaviour. Schedule an inspection of this pump.'
              : 'No anomaly was detected in this recording. Continue routine monitoring.'}
          </p>
          {result.alert_created && <p><b>A maintenance alert was created.</b> <Link to="/alerts">View alerts →</Link></p>}
        </div>
      </div>

      <div className="grid grid-2">
        <div className="card">
          <h3>Prediction details</h3>
          <dl className="details">
            <dt>Result</dt><dd><StatusBadge label={result.label} /></dd>
            <dt>Confidence</dt><dd>{pct(result.confidence)}</dd>
            <dt>Anomaly probability</dt>
            <dd>
              <div className="prob-bar"><div style={{ width: pct(result.prob_abnormal) }} /><span style={{ left: pct(result.threshold) }} /></div>
              {pct(result.prob_abnormal)} (alert threshold {pct(result.threshold)})
            </dd>
            <dt>Pump</dt><dd>{result.pump_name}</dd>
            <dt>File</dt><dd className="mono">{result.filename}</dd>
            <dt>Duration</dt><dd>{result.duration_s} s</dd>
            <dt>Processing time</dt><dd>{result.processing_ms} ms</dd>
            <dt>Model</dt><dd>{result.model_name}</dd>
            <dt>Analysed</dt><dd>{formatDate(result.created_at)}</dd>
          </dl>
        </div>
        <div className="card">
          <h3>Log-Mel spectrogram</h3>
          {result.spectrogram
            ? <><Spectrogram data={result.spectrogram} /><p className="muted small">This is the image-like input the CNN analysed: darker areas mean more energy at that frequency band.</p></>
            : <p className="muted">The spectrogram is shown only right after an upload.</p>}
        </div>
      </div>

      <div className="row">
        <Link to="/upload" className="btn btn-primary">Analyse another recording</Link>
        <Link to="/history" className="btn btn-ghost">View history</Link>
      </div>
    </>
  )
}
