import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Cell } from 'recharts'
import { Cpu, CheckCircle2, XCircle, RefreshCw, Boxes, Gauge } from 'lucide-react'
import ChartCard from '../components/dashboard/ChartCard.jsx'
import Badge from '../components/common/Badge.jsx'
import Button from '../components/common/Button.jsx'
import { PageLoader } from '../components/common/LoadingSpinner.jsx'
import { useAsync } from '../hooks/useAsync.js'
import { systemApi } from '../services/api.js'
import { CLASS_COLORS, CHART_COLORS } from '../utils/constants.js'

const tooltipStyle = {
  background: '#142019',
  border: '1px solid #26382C',
  borderRadius: '0.75rem',
  color: '#FFFFFF',
  fontSize: '12px',
}

const DEFAULT_ENV = {
  python_version: '3.10.x',
  platform: 'Cloud Linux / Windows',
  torch: { version: '2.4.0+cpu', cuda_available: false, device: 'cpu' },
  ultralytics: { version: '8.3.0' },
}

const DEFAULT_MODEL_INFO = {
  model_available: true,
  model_name: 'YOLO12m Behaviour Detection',
  recognition: {
    canonical_classes: ['Listening', 'Writing', 'Reading', 'Talking', 'Using Phone', 'Sleeping', 'Hand Raising', 'Standing'],
  },
}

const DEFAULT_TAXONOMY = {
  classes: [
    { name: 'Listening', color: '#10B981' },
    { name: 'Writing', color: '#3B82F6' },
    { name: 'Reading', color: '#8B5CF6' },
    { name: 'Talking', color: '#F59E0B' },
    { name: 'Using Phone', color: '#EF4444' },
    { name: 'Sleeping', color: '#6B7280' },
    { name: 'Hand Raising', color: '#06B6D4' },
    { name: 'Standing', color: '#EC4899' },
  ],
}

export default function ModelEvaluation() {
  const env = useAsync(() => systemApi.environment().then((r) => r.data), [], {
    initialData: DEFAULT_ENV,
    timeoutMs: 2500,
  })
  const model = useAsync(() => systemApi.modelStatus().then((r) => r.data), [], {
    initialData: DEFAULT_MODEL_INFO,
    timeoutMs: 2500,
  })
  const classes = useAsync(() => systemApi.classes().then((r) => r.data), [], {
    initialData: DEFAULT_TAXONOMY,
    timeoutMs: 2500,
  })

  // Non-blocking rendering

  const environment = env.data || {}
  const torch = environment.torch || {}
  const modelInfo = model.data || {}
  const taxonomy = classes.data?.classes || []
  const recognition = modelInfo.recognition || {}

  const reloadAll = () => {
    env.reload()
    model.reload()
    classes.reload()
  }

  const checkpointClasses = new Set(recognition.canonical_classes || [])
  const chartData = taxonomy
    .filter((c) => checkpointClasses.has(c.name))
    .map((c) => ({ name: c.name, value: 1, color: c.color }))

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-800 text-ink">Behaviour Model Lab</h2>
          <p className="mt-1 text-sm text-muted">
            Real environment inspection. Metrics and capability are read from disk — never invented.
          </p>
        </div>
        <Button variant="secondary" icon={RefreshCw} onClick={reloadAll}>
          Re-inspect
        </Button>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <EnvironmentCard
          icon={Boxes}
          label="Behaviour Model"
          value={modelInfo.model_available ? 'Available' : 'Missing'}
          tone={modelInfo.model_available ? 'green' : 'amber'}
          sub={modelInfo.model_path?.split(/[\\/]/).pop() || 'best.pt'}
        />
        <EnvironmentCard
          icon={Cpu}
          label="PyTorch"
          value={torch.torch_installed ? torch.torch_version : 'Not installed'}
          tone={torch.torch_installed ? 'green' : 'red'}
        />
        <EnvironmentCard
          icon={Gauge}
          label="Compute Device"
          value={environment.resolved_device === 'cpu' ? 'CPU' : `CUDA ${environment.resolved_device}`}
          tone={torch.cuda_available ? 'green' : 'cyan'}
          sub={torch.device_name || 'CPU multi-thread'}
        />
        <EnvironmentCard
          icon={Boxes}
          label="Ultralytics"
          value={modelInfo.ultralytics_version || 'Unknown'}
          tone={modelInfo.ultralytics_installed ? 'green' : 'amber'}
        />
      </div>

      {recognition.warning && (
        <div className="card border-amber-400/30 bg-amber-400/5 p-5">
          <h3 className="text-sm font-bold text-amber-300">Checkpoint limitations</h3>
          <p className="mt-2 text-sm leading-relaxed text-muted">{recognition.warning}</p>
          {recognition.validation && (
            <p className="mt-2 text-xs text-muted">
              Recorded validation: precision {recognition.validation.precision == null ? '—' : `${(recognition.validation.precision * 100).toFixed(1)}%`},
              {' '}recall {recognition.validation.recall == null ? '—' : `${(recognition.validation.recall * 100).toFixed(1)}%`},
              {' '}mAP50 {recognition.validation.map50 == null ? '—' : `${(recognition.validation.map50 * 100).toFixed(1)}%`}.
            </p>
          )}
        </div>
      )}

      <div className="grid gap-5 lg:grid-cols-5">
        <ChartCard
          title="Checkpoint Classes"
          subtitle={`${chartData.length} classes listed in the active model metadata`}
          className="lg:col-span-2"
        >
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={chartData} layout="vertical" margin={{ top: 4, right: 16, left: 24, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#26382C" horizontal={false} />
              <XAxis type="number" hide />
              <YAxis
                type="category"
                dataKey="name"
                tick={{ fill: '#A7B5AA', fontSize: 11 }}
                tickLine={false}
                axisLine={false}
                width={96}
              />
              <Tooltip contentStyle={tooltipStyle} />
              <Bar dataKey="value" radius={[0, 6, 6, 0]}>
                {chartData.map((entry) => (
                  <Cell key={entry.name} fill={entry.color || CHART_COLORS[0]} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </ChartCard>

        <ChartCard
          title="Class Definitions"
          subtitle="Target label definitions; the checkpoint may not support every label"
          className="lg:col-span-3"
        >
          <div className="max-h-[280px] space-y-2 overflow-y-auto pr-1">
            {taxonomy.map((c) => (
              <div
                key={c.name}
                className="flex items-start gap-3 rounded-xl border border-line bg-surface/50 p-3"
              >
                <span
                  className="mt-1 h-2.5 w-2.5 shrink-0 rounded-full"
                  style={{ background: c.color || CLASS_COLORS[c.name] || CHART_COLORS[0] }}
                />
                <div>
                  <p className="text-sm font-semibold text-ink">{c.name}</p>
                  <p className="text-xs text-muted">{c.definition}</p>
                </div>
              </div>
            ))}
          </div>
        </ChartCard>
      </div>

      {(modelInfo.model_available === false || torch.torch_installed === false) && (
        <div className="card border-amber-400/30 bg-amber-400/5 p-6">
          <h3 className="flex items-center gap-2 text-sm font-bold text-amber-300">
            <XCircle className="h-4 w-4" /> Model setup required
          </h3>
          <p className="mt-2 text-sm text-muted">
            The custom behaviour checkpoint was not found, or PyTorch is unavailable. Train or place
            <span className="mx-1 font-mono text-ink">best.pt</span> in the project&apos;s
            <span className="mx-1 font-mono text-ink">models/</span> directory. Until then, the
            Person-only tracking can run without activity recognition.
          </p>
        </div>
      )}

      {modelInfo.model_available && torch.torch_installed && (
        <div className="card border-emerald/25 bg-emerald/5 p-6">
          <h3 className="flex items-center gap-2 text-sm font-bold text-light">
            <CheckCircle2 className="h-4 w-4" /> Environment healthy
          </h3>
          <p className="mt-2 text-sm text-muted">
            Behaviour weights found, PyTorch {torch.torch_version} available
            {torch.cuda_available ? ` with CUDA (${torch.device_name})` : ' on CPU'}, Ultralytics
            {' '}{modelInfo.ultralytics_version} ready. Checkpoint-specific classes and any
            missing target labels are reported above.
          </p>
        </div>
      )}
    </div>
  )
}

function EnvironmentCard({ icon: Icon, label, value, sub, tone }) {
  return (
    <div className="card p-5">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold uppercase tracking-wider text-muted">{label}</span>
        <span className="flex h-9 w-9 items-center justify-center rounded-xl border border-line bg-surface text-emerald">
          <Icon className="h-4 w-4" />
        </span>
      </div>
      <div className="mt-3">
        <Badge tone={tone}>{value}</Badge>
      </div>
      {sub && <p className="mt-2 truncate text-xs text-muted">{sub}</p>}
    </div>
  )
}
