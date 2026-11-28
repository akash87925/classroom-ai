import { useEffect, useMemo, useState } from 'react'
import {
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  Tooltip,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  LineChart,
  Line,
  Legend,
} from 'recharts'
import { LineChart as LineIcon, PieChart as PieIcon, BarChart3, Layers } from 'lucide-react'
import ChartCard from '../components/dashboard/ChartCard.jsx'
import StatCard from '../components/dashboard/StatCard.jsx'
import EmptyState from '../components/common/EmptyState.jsx'
import { PageLoader } from '../components/common/LoadingSpinner.jsx'
import { useAsync } from '../hooks/useAsync.js'
import { analyticsApi, sessionApi } from '../services/api.js'
import { CLASS_COLORS, CHART_COLORS } from '../utils/constants.js'
import { formatNumber } from '../utils/format.js'

const tooltipStyle = {
  background: '#142019',
  border: '1px solid #26382C',
  borderRadius: '0.75rem',
  color: '#FFFFFF',
  fontSize: '12px',
}

export default function Analytics() {
  const [sessionId, setSessionId] = useState('')

  const { data: sessionsData, loading: sessionsLoading } = useAsync(
    () => sessionApi.list({ limit: 200 }).then((r) => r.data.sessions),
    [],
    { initialData: [], timeoutMs: 2500 },
  )

  useEffect(() => {
    if (!sessionId && sessionsData?.length) setSessionId(sessionsData[0].session_id)
  }, [sessionsData, sessionId])

  const { data, loading } = useAsync(
    async () => {
      if (!sessionId) return null
      const [kpis, distribution, groups, timeline, overTime] = await Promise.all([
        analyticsApi.kpis(sessionId).then((r) => r.data),
        analyticsApi.distribution(sessionId).then((r) => r.data),
        analyticsApi.groups(sessionId).then((r) => r.data),
        analyticsApi.timeline(sessionId, 24).then((r) => r.data),
        analyticsApi.overTime(sessionId, 'minute').then((r) => r.data),
      ])
      return { kpis, distribution, groups, timeline, overTime }
    },
    [sessionId],
    { immediate: Boolean(sessionId) },
  )

  // Pivot the timeline rows into per-class series for the stacked chart.
  const timelineData = useMemo(() => {
    const rows = data?.timeline || []
    const map = new Map()
    rows.forEach((r) => {
      const key = r.bucket_label ?? r.progress_pct
      if (!map.has(key)) map.set(key, { label: `${Math.round(r.progress_pct)}%` })
      map.get(key)[r.class_name] = r.observations
    })
    return Array.from(map.values())
  }, [data])

  const classNames = useMemo(
    () => Array.from(new Set((data?.timeline || []).map((r) => r.class_name))),
    [data],
  )

  const overTimeData = useMemo(() => {
    const rows = data?.overTime || []
    const map = new Map()
    rows.forEach((r) => {
      if (!map.has(r.bucket)) map.set(r.bucket, { bucket: r.bucket })
      map.get(r.bucket)[r.class_name] = r.observations
    })
    const list = Array.from(map.values())
    const overTimeClasses = Array.from(new Set(rows.map((r) => r.class_name)))
    return { list, overTimeClasses }
  }, [data])

  if (sessionsLoading && (!sessionsData || !sessionsData.length)) return <PageLoader label="Loading sessions…" />

  if (!sessionsData?.length) {
    return (
      <EmptyState
        icon={BarChart3}
        title="No analytics available"
        description="Analytics are generated from recorded sessions. Start a live camera session or process a video first."
      />
    )
  }

  const kpis = data?.kpis || {}
  const distribution = (data?.distribution || []).filter((d) => d.observations > 0)
  const groups = data?.groups || []

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="text-xl font-800 text-ink">Behaviour Analytics</h2>
          <p className="mt-1 text-sm text-muted">
            Distribution, grouping and temporal analysis for a single session.
          </p>
        </div>
        <div className="w-full sm:w-80">
          <label className="label">Session</label>
          <select
            value={sessionId}
            onChange={(e) => setSessionId(e.target.value)}
            className="input"
          >
            {sessionsData.map((s) => (
              <option key={s.session_id} value={s.session_id}>
                {s.session_id} · {s.source_type} · {s.observations || 0} obs
              </option>
            ))}
          </select>
        </div>
      </div>

      {loading && !data ? (
        <PageLoader label="Loading analytics…" />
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
            <StatCard
              label="Attentive"
              value={kpis.attentive || 0}
              accent="cyan"
              index={2}
            />
            <StatCard
              label="Phone Use"
              value={kpis.watching_phone || 0}
              accent="amber"
              index={3}
            />
          </div>

          <div className="grid gap-5 lg:grid-cols-2">
            <ChartCard title="Class Distribution" subtitle="Observations per behaviour class" action={<PieIcon className="h-4 w-4 text-emerald" />}>
              {distribution.length ? (
                <ResponsiveContainer width="100%" height={280}>
                  <PieChart>
                    <Pie
                      data={distribution}
                      dataKey="observations"
                      nameKey="class_name"
                      innerRadius={55}
                      outerRadius={100}
                      paddingAngle={3}
                      stroke="none"
                    >
                      {distribution.map((d) => (
                        <Cell key={d.class_name} fill={CLASS_COLORS[d.class_name] || CHART_COLORS[0]} />
                      ))}
                    </Pie>
                    <Tooltip contentStyle={tooltipStyle} />
                    <Legend
                      wrapperStyle={{ fontSize: 11, color: '#A7B5AA' }}
                      iconType="circle"
                    />
                  </PieChart>
                </ResponsiveContainer>
              ) : (
                <p className="flex h-[280px] items-center justify-center text-sm text-muted">
                  No observations in this session.
                </p>
              )}
            </ChartCard>

            <ChartCard title="Grouped Counters" subtitle="Aggregated KPI groups" action={<BarChart3 className="h-4 w-4 text-emerald" />}>
              <ResponsiveContainer width="100%" height={280}>
                <BarChart data={groups} margin={{ top: 4, right: 8, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#26382C" vertical={false} />
                  <XAxis
                    dataKey="label"
                    tick={{ fill: '#A7B5AA', fontSize: 11 }}
                    tickLine={false}
                    axisLine={false}
                    interval={0}
                    angle={-16}
                    textAnchor="end"
                    height={58}
                  />
                  <YAxis tick={{ fill: '#A7B5AA', fontSize: 11 }} tickLine={false} axisLine={false} />
                  <Tooltip contentStyle={tooltipStyle} cursor={{ fill: 'rgba(16,185,129,0.08)' }} />
                  <Bar dataKey="observations" radius={[6, 6, 0, 0]} fill="#10B981" />
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
          </div>

          <ChartCard
            title="Activity Timeline"
            subtitle="Behaviour frequency across session progress"
            action={<LineIcon className="h-4 w-4 text-emerald" />}
          >
            {timelineData.length ? (
              <ResponsiveContainer width="100%" height={300}>
                <BarChart data={timelineData} margin={{ top: 4, right: 8, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#26382C" vertical={false} />
                  <XAxis
                    dataKey="label"
                    tick={{ fill: '#A7B5AA', fontSize: 11 }}
                    tickLine={false}
                    axisLine={false}
                  />
                  <YAxis tick={{ fill: '#A7B5AA', fontSize: 11 }} tickLine={false} axisLine={false} />
                  <Tooltip contentStyle={tooltipStyle} cursor={{ fill: 'rgba(16,185,129,0.08)' }} />
                  {classNames.map((name) => (
                    <Bar
                      key={name}
                      dataKey={name}
                      stackId="a"
                      fill={CLASS_COLORS[name] || CHART_COLORS[0]}
                      radius={[2, 2, 0, 0]}
                    />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <p className="flex h-[300px] items-center justify-center text-sm text-muted">
                No timeline data for this session.
              </p>
            )}
          </ChartCard>

          <ChartCard title="Observations Over Time" subtitle="Wall-clock bucketed observations">
            {overTimeData.list.length ? (
              <ResponsiveContainer width="100%" height={280}>
                <LineChart data={overTimeData.list} margin={{ top: 4, right: 8, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#26382C" vertical={false} />
                  <XAxis
                    dataKey="bucket"
                    tick={{ fill: '#A7B5AA', fontSize: 10 }}
                    tickLine={false}
                    axisLine={false}
                  />
                  <YAxis tick={{ fill: '#A7B5AA', fontSize: 11 }} tickLine={false} axisLine={false} />
                  <Tooltip contentStyle={tooltipStyle} />
                  {overTimeData.overTimeClasses.map((name) => (
                    <Line
                      key={name}
                      type="monotone"
                      dataKey={name}
                      stroke={CLASS_COLORS[name] || CHART_COLORS[0]}
                      strokeWidth={2}
                      dot={false}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            ) : (
              <p className="flex h-[280px] items-center justify-center text-sm text-muted">
                No time-series data available.
              </p>
            )}
          </ChartCard>

          <div className="card overflow-hidden">
            <div className="border-b border-line px-5 py-4">
              <h3 className="text-sm font-bold text-ink">Class Breakdown</h3>
            </div>
            <div className="overflow-x-auto">
              <table className="data-table min-w-[520px]">
                <thead>
                  <tr>
                    <th>Behaviour Class</th>
                    <th>Observations</th>
                    <th>Unique Tracks</th>
                    <th>Avg Confidence</th>
                  </tr>
                </thead>
                <tbody>
                  {(data?.distribution || []).map((d) => (
                    <tr key={d.class_name}>
                      <td>
                        <span className="inline-flex items-center gap-2">
                          <span
                            className="h-2.5 w-2.5 rounded-full"
                            style={{ background: CLASS_COLORS[d.class_name] || CHART_COLORS[0] }}
                          />
                          <span className="text-ink">{d.class_name}</span>
                        </span>
                      </td>
                      <td>{formatNumber(d.observations || 0)}</td>
                      <td>{formatNumber(d.unique_tracks || 0)}</td>
                      <td>{d.avg_confidence ? `${(d.avg_confidence * 100).toFixed(1)}%` : '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  )
}
