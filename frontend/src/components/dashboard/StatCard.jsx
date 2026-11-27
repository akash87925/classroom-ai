import { motion } from 'framer-motion'
import { TrendingUp } from 'lucide-react'
import { useCountUp } from '../../hooks/useCountUp.js'
import { formatNumber } from '../../utils/format.js'

/**
 * Dashboard statistic card with an animated counter.
 */
export default function StatCard({
  label,
  value,
  icon: Icon,
  delta,
  accent = 'emerald',
  suffix = '',
  index = 0,
}) {
  const { value: animated, ref } = useCountUp(Number(value) || 0)

  const accents = {
    emerald: 'from-emerald/20 to-transparent text-emerald',
    green: 'from-primary/20 to-transparent text-light',
    cyan: 'from-cyan-400/20 to-transparent text-cyan-300',
    amber: 'from-amber-400/20 to-transparent text-amber-300',
    violet: 'from-violet-400/20 to-transparent text-violet-300',
  }

  return (
    <motion.div
      ref={ref}
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, delay: index * 0.06 }}
      className="card group relative overflow-hidden p-5"
    >
      <div
        className={`pointer-events-none absolute -right-8 -top-8 h-24 w-24 rounded-full bg-gradient-to-br ${
          accents[accent] || accents.emerald
        } opacity-70 blur-2xl transition-opacity group-hover:opacity-100`}
      />
      <div className="relative flex items-start justify-between">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-muted">{label}</p>
          <p className="mt-2 font-display text-3xl font-800 text-ink">
            {formatNumber(Math.round(animated))}
            {suffix}
          </p>
          {delta && (
            <p className="mt-1.5 flex items-center gap-1 text-xs font-medium text-light">
              <TrendingUp className="h-3.5 w-3.5" /> {delta}
            </p>
          )}
        </div>
        {Icon && (
          <span
            className={`flex h-11 w-11 items-center justify-center rounded-xl border border-line bg-surface ${
              accents[accent]?.split(' ').pop() || 'text-emerald'
            }`}
          >
            <Icon className="h-5 w-5" />
          </span>
        )}
      </div>
    </motion.div>
  )
}
