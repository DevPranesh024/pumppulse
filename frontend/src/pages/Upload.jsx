import { useEffect, useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api } from '../api.js'

const MAX_MB = 20

export default function Upload() {
  const navigate = useNavigate()
  const [pumps, setPumps] = useState(null)
  const [pumpId, setPumpId] = useState('')
  const [file, setFile] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [modelReady, setModelReady] = useState(null)
  const [modelError, setModelError] = useState('')
  const previewUrl = useMemo(() => (file ? URL.createObjectURL(file) : null), [file])
  useEffect(() => () => previewUrl && URL.revokeObjectURL(previewUrl), [previewUrl])

  useEffect(() => {
    api.pumps().then((list) => {
      setPumps(list)
      if (list.length) setPumpId(String(list[0].id))
    }).catch((e) => setError(e.message))
    api.health()
      .then((h) => { setModelReady(h.model_loaded); setModelError(h.model_error) })
      .catch(() => setModelReady(false))
  }, [])

  const pickFile = (f) => {
    setError('')
    if (!f) return setFile(null)
    if (!f.name.toLowerCase().endsWith('.wav')) return setError('Please choose a .wav file.')
    if (f.size > MAX_MB * 1024 * 1024) return setError(`File is larger than ${MAX_MB} MB.`)
    setFile(f)
  }

  const submit = async (e) => {
    e.preventDefault()
    setBusy(true)
    setError('')
    try {
      const result = await api.analyse(pumpId, file)
      navigate(`/results/${result.id}`, { state: { result } })
    } catch (err) {
      setError(err.message)
      setBusy(false)
    }
  }

  if (pumps && pumps.length === 0) {
    return <div className="card narrow"><h1>Analyse a recording</h1><p>You need to <Link to="/pumps">register a pump</Link> first.</p></div>
  }

  return (
    <form className="card form narrow" onSubmit={submit}>
      <h1>Analyse a recording</h1>
      {modelReady === false && (
        <div className="alert-box error">{modelError || 'The analysis server is unavailable.'} Reload this page to check again.</div>
      )}
      {error && <div className="alert-box error">{error}</div>}

      <label>Pump
        <select value={pumpId} onChange={(e) => setPumpId(e.target.value)} required>
          {(pumps || []).map((p) => <option key={p.id} value={p.id}>{p.name} — {p.location}</option>)}
        </select>
      </label>

      <label className="dropzone">
        <input type="file" accept=".wav,audio/wav" onChange={(e) => pickFile(e.target.files[0])} />
        {file ? <><b>{file.name}</b><span className="muted">{(file.size / 1024 / 1024).toFixed(2)} MB</span></>
          : <><b>Choose a WAV recording</b><span className="muted">About 10 seconds of the pump running · max {MAX_MB} MB</span></>}
      </label>

      {previewUrl && <audio controls src={previewUrl} className="full" />}

      <button className="btn btn-primary btn-lg" disabled={!file || !pumpId || busy || modelReady === false}>
        {busy ? 'Analysing…' : 'Run analysis'}
      </button>
    </form>
  )
}
