import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import toast from 'react-hot-toast'
import { Trash2, RefreshCw, Database, Eye, Eraser, Clock } from 'lucide-react'
import DataTable from '../components/dashboard/DataTable.jsx'
import Modal from '../components/common/Modal.jsx'
import Button from '../components/common/Button.jsx'
import Badge from '../components/common/Badge.jsx'
import { PageLoader } from '../components/common/LoadingSpinner.jsx'
import { useAsync } from '../hooks/useAsync.js'
import { sessionApi, analyticsApi } from '../services/api.js'
import { formatDateTime, formatDuration, formatNumber } from '../utils/format.js'
import { CLASS_COLORS, CHART_COLORS } from '../utils/constants.js'

export default function History() {
  const [params] = useSearchParams()
  const [active, setActive] = useState(null)
  const [details, setDetails] = useState(null)
  const [purgeDays, setPurgeDays] = useState(30)
  const [confirmText, setConfirmText] = useState('')

  const search = params.get('search') || ''

  const { data: sessions, loading, reload } = useAsync(
    () => sessionApi.list({ limit: 500, search }).then((r) => r.data.sessions),
    [search],
  )

  useEffect(() => {
    if (!active) {
      setDetails(null)
      return
    }
    let alive = true
    Promise.all([
      sessionApi.summaries(active.session_id).then((r) => r.data),
      analyticsApi.kpis(active.session_id).then((r) => r.data),
    ])
      .then(([summaries, kpis]) => alive && setDetails({ summaries, kpis }))
      .catch(() => alive && setDetails({ summaries: [], kpis: {} }))
    return () => {
      alive = false
    }
  }, [active])

  const removeSession = async (row) => {
    if (!window.confirm(`Delete session ${row.session_id}? This cannot be undone.`)) return
    try {
      await sessionApi.remove(row.session_id)
      toast.success('Session deleted.')
      setActive(null)
      reload()
    } catch (err) {
      toast.error(err.message)
    }
  }

  const runPurge = async () => {
    if (!window.confirm(`Delete all sessions older than ${purgeDays} days?`)) return
    try {
      const { data } = await sessionApi.purge(purgeDays)
      toast.success(data.message)
      reload()
    } catch (err) {
      toast.error(err.message)
    }
  }

  const runClearAll = async () => {
    if (confirmText !== 'DELETE ALL') {
      toast.error('Type DELETE ALL to confirm.')
      return
    }
    try {
      const { data } = await sessionApi.clearAll(confirmText)
      toast.success(data.message)
      setConfirmText('')
      reload()
    } catch (err) {
      toast.error(err.message)
    }
  }

  const columns = [
    {
      key: 'session_id',
      header: 'Session ID',
      render: (row) => <span className="font-mono text-xs text-ink">{row.session_id}</span>,
    },
    {
      key: 'source_type',
      header: 'Source',
      render: (row) => (
        <Badge tone={row.source_type === 'webcam' ? 'green' : 'cyan'}>
          {row.source_type === 'webcam' ? 'Webcam' : 'Video'}
        </Badge>
      ),
    },
    {
      key: 'source_label',
      header: 'Label',
      render: (row) => <span className="truncate text-xs">{row.source_label || '—'}</span>,
    },
    {
      key: 'started_at',
      header: 'Started',
      render: (row) => <span className="text-xs">{formatDateTime(row.started_at)}</span>,
    },
    {
      key: 'observations',
      header: 'Observations',
      render: (row) => formatNumber(row.observations || 0),
    },
    {
      key: 'status',
      header: 'Status',
      render: (row) => (
        <Badge tone={row.status === 'active' ? 'amber' : 'green'} pulse={row.status === 'active'}>
          {row.status || 'completed'}
        </Badge>
      ),
    },
    {
      key: 'actions',
      header: '',
      sortable: false,
      render: (row) => (
        <div className="flex justify-end gap-2">
          <button
            onClick={(e) => {
              e.stopPropagation()
              setActive(row)
            }}
            className="rounded-lg border border-line bg-surface p-1.5 text-muted transition-colors hover:text-emerald"
            aria-label="View details"
          >
            <Eye className="h-3.5 w-3.5" />
          </button>
          <button
            onClick={(e) => {
              e.stopPropagation()
              removeSession(row)
            }}
            className="rounded-lg border border-red-500/30 bg-red-500/10 p-1.5 text-red-300 transition-colors hover:bg-red-500/20"
            aria-label="Delete session"
          >
            <Trash2 className="h-3.5 w-3.5" />
          </button>
        </div>
      ),
    },
  ]

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-800 text-ink">Telemetry Vault</h2>
          <p className="mt-1 text-sm text-muted">
            Search, inspect and manage every recorded monitoring session.
          </p>
        </div>
        <Button variant="secondary" icon={RefreshCw} onClick={reload} loading={loading}>
          Refresh
        </Button>
      </div>

      {loading && !sessions ? (
        <PageLoader label="Loading sessions…" />
      ) : (
        <DataTable
          columns={columns}
          rows={(sessions || []).map((s, i) => ({ ...s, id: s.session_id || i }))}
          searchKeys={['session_id', 'source_type', 'source_label', 'status']}
          emptyTitle={search ? 'No matching sessions' : 'No sessions recorded'}
          emptyDescription={
            search
              ? `Nothing matched "${search}".`
              : 'Start a live camera session or process a video to build history.'
          }
          pageSize={10}
          onRowClick={setActive}
        />
      )}

      {/* Retention & governance */}
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="card p-5">
          <h3 className="flex items-center gap-2 text-sm font-bold text-ink">
            <Clock className="h-4 w-4 text-emerald" /> Retention Policy
          </h3>
          <p className="mt-1.5 text-xs text-muted">
            Permanently delete sessions older than the selected number of days.
          </p>
          <div className="mt-4 flex flex-wrap items-center gap-3">
            <input
              type="number"
              min={1}
              value={purgeDays}
              onChange={(e) => setPurgeDays(Number(e.target.value))}
              className="input w-28"
            />
            <Button variant="secondary" icon={Eraser} onClick={runPurge}>
              Purge Older Sessions
            </Button>
          </div>
        </div>

        <div className="card border-red-500/25 p-5">
          <h3 className="flex items-center gap-2 text-sm font-bold text-red-300">
            <Database className="h-4 w-4" /> Danger Zone
          </h3>
          <p className="mt-1.5 text-xs text-muted">
            Delete <span className="font-semibold text-ink">all</span> sessions, detections and
            summaries. Type <span className="font-mono text-red-300">DELETE ALL</span> to confirm.
          </p>
          <div className="mt-4 flex flex-wrap items-center gap-3">
            <input
              value={confirmText}
              onChange={(e) => setConfirmText(e.target.value)}
              placeholder="DELETE ALL"
              className="input w-40"
            />
            <Button variant="danger" icon={Trash2} onClick={runClearAll}>
              Clear All Data
            </Button>
          </div>
        </div>
      </div>

      {/* Detail modal */}
      <Modal
        open={Boolean(active)}
        onClose={() => setActive(null)}
        title={`Session ${active?.session_id || ''}`}
        size="lg"
        footer={
          <>
            <Button variant="secondary" onClick={() => setActive(null)}>
              Close
            </Button>
            <Button variant="danger" icon={Trash2} onClick={() => removeSession(active)}>
              Delete Session
            </Button>
          </>
        }
      >
        {!details ? (
          <PageLoader label="Loading details…" />
        ) : (
          <div className="space-y-5">
            <div className="grid gap-3 sm:grid-cols-2">
              {[
                { label: 'Source', value: active?.source_type },
                { label: 'Label', value: active?.source_label || '—' },
                { label: 'Started', value: formatDateTime(active?.started_at) },
                { label: 'Ended', value: formatDateTime(active?.ended_at) },
                { label: 'Duration', value: formatDuration(active?.duration_seconds) },
                { label: 'Status', value: active?.status },
              ].map((item) => (
                <div key={item.label} className="rounded-xl border border-line bg-surface/60 p-3">
                  <p className="text-[11px] uppercase tracking-wider text-muted">{item.label}</p>
                  <p className="mt-1 text-sm font-medium text-ink">{item.value || '—'}</p>
                </div>
              ))}
            </div>

            <div>
              <h4 className="mb-2 text-xs font-bold uppercase tracking-wider text-muted">
                Class Summary
              </h4>
              {details.summaries?.length ? (
                <div className="overflow-hidden rounded-xl border border-line">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Class</th>
                        <th>Observations</th>
                        <th>Unique Tracks</th>
                      </tr>
                    </thead>
                    <tbody>
                      {details.summaries.map((s) => (
                        <tr key={s.class_name}>
                          <td>
                            <span className="inline-flex items-center gap-2">
                              <span
                                className="h-2.5 w-2.5 rounded-full"
                                style={{ background: CLASS_COLORS[s.class_name] || CHART_COLORS[0] }}
                              />
                              <span className="text-ink">{s.class_name}</span>
                            </span>
                          </td>
                          <td>{formatNumber(s.observation_count || 0)}</td>
                          <td>{formatNumber(s.unique_tracks || 0)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="rounded-xl border border-line bg-surface/60 p-4 text-sm text-muted">
                  No per-class summaries stored for this session.
                </p>
              )}
            </div>
          </div>
        )}
      </Modal>
    </div>
  )
}
