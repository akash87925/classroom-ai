import { motion } from 'framer-motion'
const STATS = [
  { value: '8', label: 'Classes in the active checkpoint', accent: 'text-emerald' },
  { value: 'ByteTrack', label: 'Temporary technical IDs', accent: 'text-light' },
  { value: 'UNKNOWN', label: 'Shown when activity is uncertain', accent: 'text-cyan-300' },
  { value: 'Live', label: 'FPS and latency measured during capture', accent: 'text-amber-300' },
]

function StatItem({ stat, index }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 22 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.3 }}
      transition={{ duration: 0.45, delay: index * 0.08 }}
      className="card relative overflow-hidden p-6 text-center"
    >
      <div className="pointer-events-none absolute inset-x-0 -top-16 mx-auto h-32 w-32 rounded-full bg-emerald/10 blur-3xl" />
      <p className={`relative font-display text-4xl font-800 sm:text-5xl ${stat.accent}`}>
        {stat.value}
      </p>
      <p className="relative mt-2 text-sm text-muted">{stat.label}</p>
    </motion.div>
  )
}

export default function Stats() {
  return (
    <section id="statistics" className="section-pad scroll-mt-24 py-16">
      <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
        {STATS.map((stat, i) => (
          <StatItem key={stat.label} stat={stat} index={i} />
        ))}
      </div>
    </section>
  )
}
