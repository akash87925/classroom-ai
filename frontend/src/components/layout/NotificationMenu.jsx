import { useEffect, useRef, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Bell, CheckCircle2, AlertTriangle, Info } from 'lucide-react'
import { useAsync } from '../../hooks/useAsync.js'
import { analyticsApi } from '../../services/api.js'
import { formatRelative } from '../../utils/format.js'

/**
 * Notification menu. Generates activity items from the most recent sessions so
 * the content always reflects real data instead of hard-coded samples.
 */
export default function NotificationMenu() {
  const [open, setOpen] = useState(false)
  const ref = useRef(null)
  const { data } = useAsync(() => analyticsApi.overview().then((r) => r.data), [])

  useEffect(() => {
    const onClick = (e) => {
      if (ref.current && !ref.current.contains(e.target)) setOpen(false)
    }
    document.addEventListener('mousedown', onClick)
    return () => document.removeEventListener('mousedown', onClick)
  }, [])

  const sessions = data?.recent_sessions || []
  const items = sessions.slice(0, 5).map((s, i) => ({
    id: s.session_id || i,
    icon: i === 0 ? CheckCircle2 : i === 1 ? Info : AlertTriangle,
    tone: i === 0 ? 'text-emerald' : i === 1 ? 'text-cyan-400' : 'text-amber-400',
    title: `Session ${s.session_id || 'recorded'}`,
    body: `${(s.observations || 0).toLocaleString()} observations · ${s.source_type || 'capture'}`,
    time: formatRelative(s.started_at),
  }))

  const count = items.length

  return (
    <div className="relative" ref={ref}>
      <button
        onClick={() => setOpen((o) => !o)}
        className="relative rounded-xl border border-line bg-surface/70 p-2.5 text-muted transition-colors hover:border-emerald/40 hover:text-ink"
        aria-label="Notifications"
        aria-expanded={open}
      >
        <Bell className="h-4.5 w-4.5" />
        {count > 0 && (
          <span className="absolute -right-1 -top-1 flex h-4 min-w-4 items-center justify-center rounded-full bg-emerald px-1 text-[10px] font-800 text-[#04120A]">
            {count}
          </span>
        )}
      </button>

      <AnimatePresence>
        {open && (
          <motion.div
            initial={{ opacity: 0, y: 8, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 6, scale: 0.98 }}
            transition={{ duration: 0.15 }}
            className="absolute right-0 mt-2 w-80 overflow-hidden rounded-xl border border-line bg-card shadow-card"
          >
            <div className="flex items-center justify-between border-b border-line px-4 py-3">
              <span className="text-sm font-semibold text-ink">Notifications</span>
              <span className="text-xs text-muted">{count} new</span>
            </div>
            <div className="max-h-80 overflow-y-auto">
              {items.length === 0 ? (
                <p className="px-4 py-8 text-center text-sm text-muted">No recent activity.</p>
              ) : (
                items.map((n) => (
                  <div
                    key={n.id}
                    className="flex gap-3 border-b border-line/60 px-4 py-3 transition-colors hover:bg-surface/60"
                  >
                    <n.icon className={`mt-0.5 h-4 w-4 shrink-0 ${n.tone}`} />
                    <div className="min-w-0">
                      <p className="truncate text-sm font-medium text-ink">{n.title}</p>
                      <p className="text-xs text-muted">{n.body}</p>
                      <p className="mt-0.5 text-[11px] text-muted/70">{n.time}</p>
                    </div>
                  </div>
                ))
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
