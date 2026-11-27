import { Activity, Camera, Cpu, Users } from 'lucide-react'

/** Interface preview only; live detections are never fabricated on the landing page. */
export default function DashboardPreview() {
  return (
    <div className="glass-strong overflow-hidden p-3 sm:p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 px-1">
        <div className="flex items-center gap-2">
          <span className="h-2.5 w-2.5 rounded-full bg-slate-400" />
          <span className="text-xs font-semibold text-light">Classroom vision console</span>
        </div>
        <span className="rounded-full border border-line bg-surface px-3 py-1 text-[11px] font-bold text-muted">
          PREVIEW · IDLE
        </span>
      </div>

      <div className="grid gap-3 md:grid-cols-3">
        <div className="relative flex aspect-video flex-col items-center justify-center overflow-hidden rounded-xl border border-line bg-base/70 px-4 text-center md:col-span-2">
          <div className="pointer-events-none absolute inset-0 bg-grid-glow opacity-40" />
          <Camera className="relative h-8 w-8 text-muted" />
          <p className="relative mt-3 text-sm font-semibold text-ink">Camera feed is idle</p>
          <p className="relative mt-1 max-w-sm text-xs text-muted">
            Start a camera session to see current person boxes and model predictions.
          </p>
        </div>

        <div className="grid grid-cols-2 gap-3 md:grid-cols-1">
          {[
            { label: 'People now', icon: Users },
            { label: 'Inference time', icon: Cpu },
            { label: 'Live frame rate', icon: Activity },
          ].map(({ label, icon: Icon }) => (
            <div key={label} className="flex items-center gap-3 rounded-xl border border-line bg-base/60 p-3">
              <Icon className="h-4 w-4 shrink-0 text-emerald" />
              <span className="text-xs text-muted">{label}</span>
              <span className="ml-auto font-mono text-sm text-light">—</span>
            </div>
          ))}
        </div>
      </div>

      <p className="mt-3 text-center text-[10px] text-muted">
        Illustrative interface only; no detection data is shown here.
      </p>
    </div>
  )
}
