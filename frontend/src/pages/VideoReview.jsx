import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from 'recharts'
import {
  Video,
  Upload,
  Film,
  Layers,
  Activity,
  Route,
  RefreshCw,
  FileSearch,
  ShieldCheck,
} from 'lucide-react'
import ChartCard from '../components/dashboard/ChartCard.jsx'
import StatCard from '../components/dashboard/StatCard.jsx'
import DataTable from '../components/dashboard/DataTable.jsx'
import Badge from '../components/common/Badge.jsx'
import Button from '../components/common/Button.jsx'
import EmptyState from '../components/common/EmptyState.jsx'
import { PageLoader } from '../components/common/LoadingSpinner.jsx'
import { useAsync } from '../hooks/useAsync.js'
import { analyticsApi, sessionApi, systemApi } from '../services/api.js'
import { CLASS_COLORS, CHART_COLORS } from '../utils/constants.js'
import { formatDateTime, formatDuration, formatNumber } from '../utils/format.js'

const tooltipStyle = {
  background: '#142019',
  border: '1px solid #26382C',
  borderRadius: '0.75rem',
  color: '#FFFFFF',
  fontSize: '12px',
}

const MAX_BUCKETS = 24

/**
 * Video Review & Pipeline.
 *
 * Reviews any uploaded-video session using the stored per-frame detections
 * (real rows from SQLite): KPI roll-up, behaviour distribution over the clip
 * timeline and a raw observation inspector. Video ingestion itself runs in the
 * Python runtime; this page consumes its recorded output — no fabricated data.
 */
export default function VideoReview() {
  const [sessionId, setSessionId] = useState('')

  const sessions = useAsync(
    () => sessionApi.list({ limit: 300 }).then((r) => r.data.sessions),
    [],
    { initialData: [], timeoutMs: 2500 },
  )
  const classes = useAsync(() => systemApi.classes().then((r) => r.data), [])

  useEffect(() => {
    if (sessionId || !sessions.data?.length) return
    const videos = sessions.data.filter((s) =>
      String(s.source_type).toLowerCase().includes('video'),
    )
    setSessionId((videos[0] || sessions.data[0]).session_id)
  }, [sessions.data, sessionId])

  const detail = useAsync(
    async () => {
      if (!sessionId) return null
      const [meta, kpis, summaries, detections] = await Promise.all([
        sessionApi.get(sessionId).then((r) => r.data),
        analyticsApi.kpis(sessionId).then((r) => r.data),
        sessionApi.summaries(sessionId).then((r) => r.data),
        sessionApi.detections(sessionId, 5000).then((r) => r.data),
      ])
      return { meta, kpis, summaries, detections }
    },
    [sessionId],
    { immediate: Boolean(sessionId) },
  )

  const colorMap = useMemo(() => {
    const map = { ...CLASS_COLORS }
    ;(classes.data?.classes || []).forEach((c) => {
      map[c.name] = c.color
    })
    return map
  }, [classes.data])

  // Bucket detections across the clip's frame range into a stacked timeline.
  const timeline = useMemo(() => {
    const rows = detail.data?.detections || []
    if (!rows.length) return { data: [], classes: [] }
    const frames = rows.map((r) => Number(r.frame_number) || 0)
    const maxFrame = Math.max(1, ...frames)
    const buckets = Array.from({ length: MAX_BUCKETS }, (_, i) => ({
      label: `${Math.round(((i + 1) / MAX_BUCKETS) * 100)}%`,
    }))
    const seen = new Set()
    rows.forEach((r, i) => {
      const idx = Math.min(
        MAX_BUCKETS - 1,
        Math.floor(((frames[i] || 0) / maxFrame) * MAX_BUCKETS),
      )
      const key = r.class_name
      seen.add(key)
      buckets[idx][key] = (buckets[idx][key] || 0) + 1
    })
    return { data: buckets, classes: Array.from(seen) }
  }, [detail.data])

  const detectionColumns = [
    {
      key: 'frame_number',
      header: 'Frame',
      render: (row) => <span className="font-mono text-xs">{formatNumber(row.frame_number)}</span>,
    },
    {
      key: 'track_id',
      header: 'Track',
      render: (row) => <span className="font-mono text-xs">{row.track_id ?? '—'}</span>,
    },
    {
      key: 'class_name',
      header: 'Behaviour',
      render: (row) => (
        <span className="inline-flex items-center gap-2">
          <span
            className="h-2.5 w-2.5 rounded-full"
            style={{ background: colorMap[row.class_name] || CHART_COLORS[0] }}
          />
          <span className="text-ink">{row.class_name}</span>
        </span>
      ),
    },
    {
      key: 'confidence',
      header: 'Confidence',
      render: (row) =>
        row.confidence != null ? `${(row.confidence * 100).toFixed(1)}%` : '—',
    },
    {
      key: 'timestamp',
      header: 'Observed',
      render: (row) => <span className="text-xs">{formatDateTime(row.timestamp)}</span>,
    },
  ]

  if (sessions.loading && !sessions.data) return <PageLoader label="Loading video sessions…" />

  if (!sessions.data?.length) {
    return (
      <EmptyState
        icon={Video}
        title="No video sessions yet"
        description="Process an authorised classroom recording in the Python runtime and it will be available here for review."
        action={
          <Button variant="secondary" icon={Upload} onClick={() => sessions.reload()}>
            Refresh
          </Button>
        }
      />
    )
  }

  const kpis = detail.data?.kpis || {}
  const meta = detail.data?.meta || {}
  const summaries = detail.data?.summaries || []
  const detections = detail.data?.detections || []

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="text-xl font-800 text-ink">Video Review & Pipeline</h2>
          <p className="mt-1 text-sm text-muted">
            Inspect every recorded observation from a processed recording — timelines, class mix and
            raw detections straight from the telemetry vault.
          </p>
        </div>
        <div className="flex flex-wrap items-end gap-3">
          <div className="w-full sm:w-72">
            <label className="label">Session</label>
            <select
              value={sessionId}
              onChange={(e) => setSessionId(e.target.value)}
              className="input"
            >
              {(sessions.data || []).map((s) => (
                <option key={s.session_id} value={s.session_id}>
                  {s.session_id} · {s.source_type} · {s.observations || 0} obs
                </option>
              ))}
            </select>
          </div>
          <Button
            variant="secondary"
            icon={RefreshCw}
            onClick={() => {
              sessions.reload()
              detail.reload()
            }}
            loading={detail.loading}
          >
            Refresh
          </Button>
        </div>
      </div>

      {/* Session meta */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <MetaTile icon={Film} label="Source Label" value={meta.source_label || '—'} />
        <MetaTile icon={Route} label="Model" value={meta.model_version || '—'} />
        <MetaTile icon={Activity} label="Started" value={formatDateTime(meta.started_at)} />
        <MetaTile icon={Layers} label="Duration" value={formatDuration(meta.duration_seconds)} />
      </div>

      {detail.loading && !detail.data ? (
        <PageLoader label="Loading session observations…" />
      ) : (
        <>
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <StatCard label="People Tracked" value={kpis.total_people || 0} icon={Layers} index={0} />
            <StatCard
              label="Observations"
              value={kpis.total_observations || 0}
              accent="green"
              index={1}
            />
            <StatCard label="Attentive" value={kpis.attentive || 0} accent="cyan" index={2} />
            <StatCard
              label="Phone Use"
              value={kpis.watching_phone || 0}
              accent="amber"
              index={3}
            />
          </div>

          <ChartCard
            title="Behaviour Timeline"
            subtitle="Class mix sampled across the recording's frame range"
            action={<Activity className="h-4 w-4 text-emerald" />}
          >
            {timeline.data.length ? (
              <ResponsiveContainer width="100%" height={300}>
                <BarChart
                  data={timeline.data}
                  margin={{ top: 4, right: 8, left: -20, bottom: 0 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#26382C" vertical={false} />
                  <XAxis
                    dataKey="label"
                    tick={{ fill: '#A7B5AA', fontSize: 11 }}
                    tickLine={false}
                    axisLine={false}
                  />
                  <YAxis tick={{ fill: '#A7B5AA', fontSize: 11 }} tickLine={false} axisLine={false} />
                  <Tooltip
                    contentStyle={tooltipStyle}
                    cursor={{ fill: 'rgba(16,185,129,0.08)' }}
                  />
                  {timeline.classes.map((name) => (
                    <Bar
                      key={name}
                      dataKey={name}
                      stackId="a"
                      fill={colorMap[name] || CHART_COLORS[0]}
                      radius={[2, 2, 0, 0]}
                    />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <p className="flex h-[300px] items-center justify-center text-sm text-muted">
                No frame-level observations stored for this session.
              </p>
            )}
          </ChartCard>

          <div className="grid gap-5 lg:grid-cols-5">
            <div className="card overflow-hidden lg:col-span-3">
              <div className="border-b border-line px-5 py-4">
                <h3 className="text-sm font-bold text-ink">Class Summary</h3>
                <p className="mt-0.5 text-xs text-muted">
                  Per-behaviour totals and unique ByteTrack identifiers.
                </p>
              </div>
              {summaries.length ? (
                <div className="overflow-x-auto">
                  <table className="data-table min-w-[420px]">
                    <thead>
                      <tr>
                        <th>Behaviour</th>
                        <th>Observations</th>
                        <th>Unique Tracks</th>
                      </tr>
                    </thead>
                    <tbody>
                      {summaries.map((s) => (
                        <tr key={s.class_name}>
                          <td>
                            <span className="inline-flex items-center gap-2">
                              <span
                                className="h-2.5 w-2.5 rounded-full"
                                style={{ background: colorMap[s.class_name] || CHART_COLORS[0] }}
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
                <EmptyState title="No class summaries" description="This session has no per-class summary rows." />
              )}
            </div>

            <div className="card border-emerald/25 bg-emerald/5 p-5 lg:col-span-2">
              <h3 className="flex items-center gap-2 text-sm font-bold text-light">
                <ShieldCheck className="h-4 w-4" /> Process a New Video
              </h3>
              <p className="mt-2 text-xs leading-relaxed text-muted">
                Video ingestion and annotation run in the local Python vision runtime, which validates
                the file, samples frames and writes the results reviewed here.
              </p>
              <ol className="mt-3 space-y-2 text-xs text-muted">
                <li className="flex gap-2">
                  <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-emerald/15 text-[11px] font-bold text-light">
                    1
                  </span>
                  Run <span className="font-mono text-ink">streamlit run app.py</span>
                </li>
                <li className="flex gap-2">
                  <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-emerald/15 text-[11px] font-bold text-light">
                    2
                  </span>
                  Open <span className="font-mono text-ink">Upload Video</span> and honour the retention policy
                </li>
                <li className="flex gap-2">
                  <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-emerald/15 text-[11px] font-bold text-light">
                    3
                  </span>
                  Return here to review the recorded observations
                </li>
              </ol>
              <Link
                to="/dashboard/model"
                className="mt-4 inline-flex items-center gap-1.5 text-xs font-semibold text-emerald transition-colors hover:text-light"
              >
                <FileSearch className="h-3.5 w-3.5" /> Verify the model environment →
              </Link>
            </div>
          </div>

          <div>
            <div className="mb-3 flex items-center gap-2">
              <Video className="h-4 w-4 text-emerald" />
              <h3 className="text-sm font-bold text-ink">Observation Inspector</h3>
              <Badge tone="slate">{formatNumber(detections.length)} rows</Badge>
            </div>
            <DataTable
              columns={detectionColumns}
              rows={detections.map((d, i) => ({ ...d, id: d.detection_id ?? i }))}
              searchKeys={['class_name', 'track_id']}
              emptyTitle="No observations"
              emptyDescription="This session has no stored detections."
              pageSize={12}
            />
          </div>
        </>
      )}
    </div>
  )
}

function MetaTile({ icon: Icon, label, value }) {
  return (
    <div className="card flex items-center gap-3 p-4">
      <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-line bg-surface text-emerald">
        <Icon className="h-4 w-4" />
      </span>
      <div className="min-w-0">
        <p className="text-[11px] uppercase tracking-wider text-muted">{label}</p>
        <p className="mt-0.5 truncate text-sm font-semibold text-ink">{value || '—'}</p>
      </div>
    </div>
  )
}
