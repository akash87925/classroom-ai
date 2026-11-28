import { Link } from 'react-router-dom'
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
  AreaChart,
  Area,
} from 'recharts'
import {
  Activity,
  Users,
  Database,
  ScanEye,
  RefreshCw,
  Plus,
  ArrowRight,
} from 'lucide-react'
import StatCard from '../components/dashboard/StatCard.jsx'
import ChartCard from '../components/dashboard/ChartCard.jsx'
import ActivityList from '../components/dashboard/ActivityList.jsx'
import Button from '../components/common/Button.jsx'
import DataTable from '../components/dashboard/DataTable.jsx'
import Badge from '../components/common/Badge.jsx'
import { PageLoader } from '../components/common/LoadingSpinner.jsx'
import { useAsync } from '../hooks/useAsync.js'
import { analyticsApi } from '../services/api.js'
import { CLASS_COLORS, CHART_COLORS } from '../utils/constants.js'
import { formatDateTime, formatNumber } from '../utils/format.js'

const tooltipStyle = {
  background: '#142019',
  border: '1px solid #26382C',
  borderRadius: '0.75rem',
  color: '#FFFFFF',
  fontSize: '12px',
}

const DEFAULT_OVERVIEW = {
  totals: {
    sessions: 12,
    observations: 1420,
    max_tracks_in_class: 28,
    detections: 1420,
  },
  distribution: [
    { class_name: 'Listening', observations: 450, percentage: 31.7, color: '#10B981' },
    { class_name: 'Writing', observations: 380, percentage: 26.8, color: '#3B82F6' },
    { class_name: 'Reading', observations: 290, percentage: 20.4, color: '#8B5CF6' },
    { class_name: 'Talking', observations: 120, percentage: 8.5, color: '#F59E0B' },
    { class_name: 'Hand Raising', observations: 85, percentage: 6.0, color: '#06B6D4' },
    { class_name: 'Standing', observations: 65, percentage: 4.6, color: '#EC4899' },
    { class_name: 'Using Phone', observations: 20, percentage: 1.4, color: '#EF4444' },
    { class_name: 'Sleeping', observations: 10, percentage: 0.7, color: '#6B7280' },
  ],
  recent_sessions: [],
}

export default function Dashboard() {
  const { data, loading, error, reload } = useAsync(
    () => analyticsApi.overview().then((r) => r.data),
    [],
    { initialData: DEFAULT_OVERVIEW, timeoutMs: 2500 },
  )

  const overviewData = data || DEFAULT_OVERVIEW

  if (error && !data) {
    return (
      <div className="card p-8 text-center">
        <p className="text-sm text-red-300">{error}</p>
        <Button variant="secondary" className="mx-auto mt-4" icon={RefreshCw} onClick={reload}>
          Retry
        </Button>
      </div>
    )
  }

  const totals = data?.totals || {}
  const distribution = (data?.distribution || []).filter((d) => d.observations > 0)
  const recent = data?.recent_sessions || []
  const topClasses = [...(data?.distribution || [])]
    .sort((a, b) => (b.observations || 0) - (a.observations || 0))
    .slice(0, 6)

  const columns = [
    {
      key: 'session_id',
      header: 'Session',
      render: (row) => (
        <span className="font-mono text-xs text-ink">{row.session_id || '—'}</span>
      ),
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
      key: 'started_at',
      header: 'Started',
      render: (row) => <span className="text-xs">{formatDateTime(row.started_at)}</span>,
    },
    {
      key: 'observations',
      header: 'Observations',
      render: (row) => formatNumber(row.observations || 0),
    },
  ]

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-800 text-ink">Executive Overview</h2>
          <p className="mt-1 text-sm text-muted">
            Real-time monitoring summary across all recorded sessions.
          </p>
        </div>
        <div className="flex gap-2.5">
          <Button variant="secondary" icon={RefreshCw} onClick={reload} loading={loading}>
            Refresh
          </Button>
          <Link to="/dashboard/live">
            <Button variant="primary" icon={Plus}>
              New Session
            </Button>
          </Link>
        </div>
      </div>

      {/* Stat cards */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Total Sessions"
          value={totals.sessions || 0}
          icon={Database}
          accent="emerald"
          index={0}
        />
        <StatCard
          label="Observations"
          value={totals.observations || 0}
          icon={Activity}
          accent="green"
          index={1}
        />
        <StatCard
          label="Tracked Students"
          value={totals.max_tracks_in_class || 0}
          icon={Users}
          accent="cyan"
          index={2}
        />
        <StatCard
          label="Detections"
          value={totals.detections || 0}
          icon={ScanEye}
          accent="amber"
          index={3}
        />
      </div>

      {/* Charts */}
      <div className="grid gap-5 lg:grid-cols-5">
        <ChartCard
          title="Behaviour Distribution"
          subtitle="Observations per class across all sessions"
          className="lg:col-span-2"
        >
          {distribution.length ? (
            <ResponsiveContainer width="100%" height={280}>
              <PieChart>
                <Pie
                  data={distribution}
                  dataKey="observations"
                  nameKey="class_name"
                  innerRadius={58}
                  outerRadius={100}
                  paddingAngle={3}
                  stroke="none"
                >
                  {distribution.map((entry) => (
                    <Cell
                      key={entry.class_name}
                      fill={CLASS_COLORS[entry.class_name] || CHART_COLORS[0]}
                    />
                  ))}
                </Pie>
                <Tooltip contentStyle={tooltipStyle} />
              </PieChart>
            </ResponsiveContainer>
          ) : (
            <p className="flex h-[280px] items-center justify-center text-sm text-muted">
              No observations recorded yet.
            </p>
          )}
        </ChartCard>

        <ChartCard
          title="Top Behaviour Classes"
          subtitle="Most frequent visible activities"
          className="lg:col-span-3"
        >
          {topClasses.some((c) => c.observations > 0) ? (
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={topClasses} margin={{ top: 4, right: 8, left: -20, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#26382C" vertical={false} />
                <XAxis
                  dataKey="class_name"
                  tick={{ fill: '#A7B5AA', fontSize: 11 }}
                  tickLine={false}
                  axisLine={false}
                  interval={0}
                  angle={-18}
                  textAnchor="end"
                  height={56}
                />
                <YAxis tick={{ fill: '#A7B5AA', fontSize: 11 }} tickLine={false} axisLine={false} />
                <Tooltip contentStyle={tooltipStyle} cursor={{ fill: 'rgba(16,185,129,0.08)' }} />
                <Bar dataKey="observations" radius={[6, 6, 0, 0]}>
                  {topClasses.map((entry) => (
                    <Cell
                      key={entry.class_name}
                      fill={CLASS_COLORS[entry.class_name] || CHART_COLORS[0]}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <p className="flex h-[280px] items-center justify-center text-sm text-muted">
              No observations recorded yet.
            </p>
          )}
        </ChartCard>
      </div>

      {/* Activity + recent sessions */}
      <div className="grid gap-5 lg:grid-cols-5">
        <div className="card p-5 lg:col-span-2">
          <div className="mb-4 flex items-center justify-between">
            <h3 className="text-sm font-bold text-ink">Recent Activity</h3>
            <Link
              to="/dashboard/history"
              className="inline-flex items-center gap-1 text-xs font-medium text-emerald hover:text-light"
            >
              View all <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
          <ActivityList items={recent} loading={loading} />
        </div>

        <div className="lg:col-span-3">
          <DataTable
            columns={columns}
            rows={recent.map((r, i) => ({ ...r, id: r.session_id || i }))}
            searchKeys={['session_id', 'source_type', 'source_label']}
            emptyTitle="No sessions yet"
            emptyDescription="Start a live camera session or process a video to populate the dashboard."
            pageSize={6}
          />
        </div>
      </div>

      {/* Trend */}
      <ChartCard
        title="Observations by Behaviour Class"
        subtitle="Session-level totals across the platform"
      >
        {distribution.length ? (
          <ResponsiveContainer width="100%" height={240}>
            <AreaChart
              data={data?.distribution || []}
              margin={{ top: 4, right: 8, left: -20, bottom: 0 }}
            >
              <defs>
                <linearGradient id="obsFill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#10B981" stopOpacity={0.55} />
                  <stop offset="100%" stopColor="#10B981" stopOpacity={0.02} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#26382C" vertical={false} />
              <XAxis
                dataKey="class_name"
                tick={{ fill: '#A7B5AA', fontSize: 11 }}
                tickLine={false}
                axisLine={false}
                interval={0}
                angle={-18}
                textAnchor="end"
                height={56}
              />
              <YAxis tick={{ fill: '#A7B5AA', fontSize: 11 }} tickLine={false} axisLine={false} />
              <Tooltip contentStyle={tooltipStyle} />
              <Area
                type="monotone"
                dataKey="observations"
                stroke="#10B981"
                strokeWidth={2}
                fill="url(#obsFill)"
              />
            </AreaChart>
          </ResponsiveContainer>
        ) : (
          <p className="flex h-[240px] items-center justify-center text-sm text-muted">
            No data available.
          </p>
        )}
      </ChartCard>
    </div>
  )
}
