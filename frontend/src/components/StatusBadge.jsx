export default function StatusBadge({ label }) {
  if (!label) return <span className="badge badge-none">No data</span>
  return <span className={`badge badge-${label}`}>{label === 'abnormal' ? 'Abnormal' : 'Normal'}</span>
}

export const formatDate = (iso) => new Date(iso.endsWith('Z') ? iso : `${iso}Z`).toLocaleString()
export const pct = (x) => `${(x * 100).toFixed(1)}%`
