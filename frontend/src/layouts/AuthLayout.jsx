import { motion } from 'framer-motion'
import { ShieldCheck, Gauge, Lock } from 'lucide-react'
import Logo from '../components/common/Logo.jsx'

const HIGHLIGHTS = [
  { icon: Lock, text: '256-bit local session encryption' },
  { icon: ShieldCheck, text: 'Zero biometric cloud transmission' },
  { icon: Gauge, text: 'Real-time multi-student telemetry' },
]

/**
 * Shared split-screen shell for the Login / Register / Forgot-password pages.
 */
export default function AuthLayout({ title, subtitle, children, footer }) {
  return (
    <div className="flex min-h-screen bg-base">
      {/* Brand panel (hidden on small screens) */}
      <aside className="relative hidden w-1/2 flex-col justify-between overflow-hidden border-r border-line bg-surface/40 p-12 lg:flex">
        <div className="pointer-events-none absolute inset-0 bg-grid-glow" />
        <div className="relative">
          <Logo />
        </div>

        <motion.div
          initial={{ opacity: 0, y: 24 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
          className="relative max-w-md"
        >
          <h2 className="text-3xl font-800 leading-tight text-ink">
            Classroom intelligence,
            <span className="text-gradient"> responsibly engineered.</span>
          </h2>
          <p className="mt-4 text-sm leading-relaxed text-muted">
            Multi-student tracking, engagement analytics and real-time distraction alerts — with
            privacy guarantees built into the architecture.
          </p>
          <div className="mt-8 space-y-3">
            {HIGHLIGHTS.map((item) => (
              <div key={item.text} className="flex items-center gap-3 text-sm text-muted">
                <span className="flex h-8 w-8 items-center justify-center rounded-lg border border-emerald/30 bg-emerald/10 text-emerald">
                  <item.icon className="h-4 w-4" />
                </span>
                {item.text}
              </div>
            ))}
          </div>
        </motion.div>

        <p className="relative text-xs text-muted/80">
          Visual activity estimates for authorised educational research only.
        </p>
      </aside>

      {/* Form panel */}
      <main className="flex w-full flex-col justify-center px-5 py-10 sm:px-10 lg:w-1/2">
        <div className="mx-auto w-full max-w-md">
          <div className="mb-8 lg:hidden">
            <Logo />
          </div>

          <motion.div
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4 }}
          >
            <h1 className="text-2xl font-800 text-ink sm:text-3xl">{title}</h1>
            {subtitle && <p className="mt-2 text-sm text-muted">{subtitle}</p>}
            <div className="mt-8">{children}</div>
            {footer && <div className="mt-6 text-center text-sm text-muted">{footer}</div>}
          </motion.div>
        </div>
      </main>
    </div>
  )
}
