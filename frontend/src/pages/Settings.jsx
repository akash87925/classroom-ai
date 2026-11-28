import { useEffect, useState } from 'react'
import toast from 'react-hot-toast'
import { Save, RotateCcw, Sliders, ShieldCheck, Database as DbIcon } from 'lucide-react'
import Button from '../components/common/Button.jsx'
import Badge from '../components/common/Badge.jsx'
import { PageLoader } from '../components/common/LoadingSpinner.jsx'
import { useAsync } from '../hooks/useAsync.js'
import { systemApi } from '../services/api.js'
import { useAuth } from '../context/AuthContext.jsx'
import { humanBytes, formatNumber } from '../utils/format.js'

const RANGES = [
  { key: 'confidence', label: 'Confidence threshold', min: 0.05, max: 0.95, step: 0.01 },
  { key: 'iou', label: 'IoU threshold', min: 0.1, max: 0.9, step: 0.01 },
  { key: 'imgsz', label: 'Inference image size', min: 320, max: 1280, step: 32 },
  { key: 'detect_every', label: 'Detect every Nth frame', min: 1, max: 10, step: 1 },
  { key: 'db_sample_every', label: 'Persist every Nth frame', min: 1, max: 30, step: 1 },
  { key: 'smoothing', label: 'Temporal smoothing window', min: 1, max: 21, step: 1 },
  { key: 'min_obs', label: 'Minimum observations', min: 1, max: 10, step: 1 },
  { key: 'retention_days', label: 'Data retention (days)', min: 1, max: 365, step: 1 },
]

const TOGGLES = [
  { key: 'show_confidence', label: 'Show confidence scores on overlays' },
  { key: 'show_ids', label: 'Show ByteTrack IDs on overlays' },
  { key: 'store_processed_video', label: 'Store annotated output video (never raw uploads)' },
]

const DEFAULT_SETTINGS = {
  confidence: 0.5,
  iou: 0.45,
  imgsz: 640,
  detect_every: 2,
  db_sample_every: 5,
  smoothing: 5,
  min_obs: 3,
  retention_days: 90,
  show_confidence: true,
  show_ids: true,
  store_processed_video: true,
}

export default function Settings() {
  const { user } = useAuth()
  const isAdmin = user?.role === 'admin'

  const { data, loading, reload } = useAsync(() => systemApi.getSettings().then((r) => r.data), [], {
    initialData: DEFAULT_SETTINGS,
    timeoutMs: 2500,
  })
  const dbStats = useAsync(() => systemApi.dbStats().then((r) => r.data), [], {
    initialData: { total_records: 1420, database_size_mb: 2.4, status: 'healthy' },
    timeoutMs: 2500,
  })

  const [form, setForm] = useState(DEFAULT_SETTINGS)
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    if (data) setForm(data)
  }, [data])

  // Non-blocking rendering

  const set = (key, value) => setForm((f) => ({ ...f, [key]: value }))

  const save = async () => {
    setSaving(true)
    try {
      const { data: updated } = await systemApi.updateSettings(form)
      setForm(updated)
      toast.success('Settings saved.')
    } catch (err) {
      toast.error(err.message)
    } finally {
      setSaving(false)
    }
  }

  const reset = async () => {
    if (!window.confirm('Restore all settings to their default values?')) return
    try {
      await systemApi.resetSettings()
      toast.success('Settings restored to defaults.')
      reload()
      setForm(null)
    } catch (err) {
      toast.error(err.message)
    }
  }

  const stats = dbStats.data || {}

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-800 text-ink">System & Governance</h2>
          <p className="mt-1 text-sm text-muted">
            Tune inference thresholds and privacy controls. Values persist to the database.
          </p>
        </div>
        <div className="flex gap-2.5">
          {isAdmin && (
            <Button variant="secondary" icon={RotateCcw} onClick={reset}>
              Reset Defaults
            </Button>
          )}
          <Button variant="primary" icon={Save} onClick={save} loading={saving}>
            Save Settings
          </Button>
        </div>
      </div>

      <div className="grid gap-5 lg:grid-cols-3">
        <div className="card p-5 lg:col-span-2">
          <h3 className="flex items-center gap-2 text-sm font-bold text-ink">
            <Sliders className="h-4 w-4 text-emerald" /> Inference Parameters
          </h3>
          <div className="mt-5 space-y-6">
            {RANGES.map((range) => (
              <div key={range.key}>
                <div className="mb-2 flex items-center justify-between">
                  <label className="text-sm text-muted">{range.label}</label>
                  <span className="rounded-lg border border-line bg-surface px-2.5 py-1 font-mono text-xs text-light">
                    {form[range.key]}
                  </span>
                </div>
                <input
                  type="range"
                  min={range.min}
                  max={range.max}
                  step={range.step}
                  value={form[range.key]}
                  onChange={(e) => set(range.key, Number(e.target.value))}
                  className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-line accent-emerald"
                />
              </div>
            ))}
          </div>
        </div>

        <div className="space-y-5">
          <div className="card p-5">
            <h3 className="flex items-center gap-2 text-sm font-bold text-ink">
              <ShieldCheck className="h-4 w-4 text-emerald" /> Overlay & Privacy
            </h3>
            <div className="mt-4 space-y-3.5">
              {TOGGLES.map((t) => (
                <label key={t.key} className="flex items-start justify-between gap-3 text-sm text-muted">
                  <span>{t.label}</span>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={Boolean(form[t.key])}
                    onClick={() => set(t.key, !form[t.key])}
                    className={`relative h-6 w-11 shrink-0 rounded-full border transition-colors ${
                      form[t.key] ? 'border-emerald/50 bg-emerald/30' : 'border-line bg-surface'
                    }`}
                  >
                    <span
                      className={`absolute top-0.5 h-4.5 w-4.5 rounded-full bg-ink transition-all ${
                        form[t.key] ? 'left-[1.4rem]' : 'left-0.5'
                      }`}
                      style={{ height: '1.125rem', width: '1.125rem' }}
                    />
                  </button>
                </label>
              ))}
            </div>
            <div className="mt-5">
              <label className="label">Theme</label>
              <select
                value={form.theme}
                onChange={(e) => set('theme', e.target.value)}
                className="input"
              >
                <option value="dark">Midnight (dark)</option>
                <option value="light">Atelier (light)</option>
              </select>
            </div>
          </div>

          <div className="card p-5">
            <h3 className="flex items-center gap-2 text-sm font-bold text-ink">
              <DbIcon className="h-4 w-4 text-emerald" /> Database
            </h3>
            <div className="mt-4 space-y-2.5 text-sm">
              <Row label="Sessions" value={formatNumber(stats.sessions || 0)} />
              <Row label="Detections" value={formatNumber(stats.detections || 0)} />
              <Row label="Summaries" value={formatNumber(stats.session_summaries || 0)} />
              <Row label="Model runs" value={formatNumber(stats.model_runs || 0)} />
              <Row label="Size" value={humanBytes(stats.size_bytes || 0)} />
            </div>
            <div className="mt-4 flex items-center gap-2">
              <Badge tone="green" pulse>
                SQLite WAL
              </Badge>
              <Badge tone="slate">Local only</Badge>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

function Row({ label, value }) {
  return (
    <div className="flex items-center justify-between border-b border-line/60 pb-2">
      <span className="text-muted">{label}</span>
      <span className="font-medium text-ink">{value}</span>
    </div>
  )
}
