import { motion } from 'framer-motion'
import { Activity } from 'lucide-react'
import { formatRelative } from '../../utils/format.js'

/**
 * Recent activity feed built from real session records.
 */
export default function ActivityList({ items = [], loading = false }) {
  if (loading) {
    return (
      <div className="space-y-3">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="h-14 animate-pulse rounded-xl bg-surface/60" />
        ))}
      </div>
    )
  }

  if (!items.length) {
    return <p className="py-8 text-center text-sm text-muted">No recent activity yet.</p>
  }

  return (
    <ol className="relative space-y-1">
      {items.map((item, i) => (
        <motion.li
          key={item.session_id || i}
          initial={{ opacity: 0, x: -12 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.3, delay: i * 0.05 }}
          className="flex items-start gap-3 rounded-xl px-2 py-2.5 transition-colors hover:bg-surface/60"
        >
          <span className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-line bg-surface text-emerald">
            <Activity className="h-4 w-4" />
          </span>
          <div className="min-w-0 flex-1">
            <p className="truncate text-sm font-medium text-ink">
              {item.source_label || item.session_id || 'Session'}
            </p>
            <p className="text-xs text-muted">
              {item.source_type === 'webcam' ? 'Webcam capture' : 'Video upload'} ·{' '}
              {(item.observations ?? 0).toLocaleString()} observations
            </p>
          </div>
          <span className="whitespace-nowrap text-[11px] text-muted">
            {formatRelative(item.started_at)}
          </span>
        </motion.li>
      ))}
    </ol>
  )
}
