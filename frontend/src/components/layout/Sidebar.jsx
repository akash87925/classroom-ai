import { NavLink } from 'react-router-dom'
import { motion } from 'framer-motion'
import {
  Gauge,
  Camera,
  Video,
  BarChart3,
  Database,
  BrainCircuit,
  Settings as SettingsIcon,
  User,
  ShieldCheck,
  X,
  Cpu,
} from 'lucide-react'
import Logo from '../common/Logo.jsx'
import Badge from '../common/Badge.jsx'
import { useAuth } from '../../context/AuthContext.jsx'
import { DASHBOARD_NAV, ADMIN_NAV } from '../../utils/constants.js'

const ICONS = {
  gauge: Gauge,
  camera: Camera,
  video: Video,
  chart: BarChart3,
  database: Database,
  brain: BrainCircuit,
  settings: SettingsIcon,
  user: User,
  shield: ShieldCheck,
}

function NavItem({ item, onNavigate }) {
  const Icon = ICONS[item.icon] || Gauge
  return (
    <NavLink
      to={item.to}
      end={item.to === '/dashboard'}
      onClick={onNavigate}
      className={({ isActive }) =>
        `group flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm font-medium transition-all duration-200 ${
          isActive
            ? 'bg-gradient-to-r from-primary/20 to-emerald/10 text-light shadow-glow-sm ring-1 ring-emerald/25'
            : 'text-muted hover:bg-surface hover:text-ink'
        }`
      }
    >
      <Icon className="h-4.5 w-4.5 shrink-0" />
      <span className="truncate">{item.label}</span>
    </NavLink>
  )
}

export default function Sidebar({ open, onClose, modelReady = true }) {
  const { user } = useAuth()
  const nav = user?.role === 'admin' ? [...DASHBOARD_NAV, ADMIN_NAV] : DASHBOARD_NAV

  const content = (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between border-b border-line px-5 py-4">
        <Logo />
        <button
          onClick={onClose}
          className="rounded-lg p-1.5 text-muted hover:bg-surface hover:text-ink lg:hidden"
          aria-label="Close navigation"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      <nav className="no-scrollbar flex-1 space-y-1.5 overflow-y-auto px-3.5 py-4">
        {nav.map((item) => (
          <NavItem key={item.to} item={item} onNavigate={onClose} />
        ))}
      </nav>

      <div className="space-y-3 border-t border-line px-4 py-4">
        <div className="rounded-xl border border-line bg-surface/60 p-3.5">
          <div className="mb-2 flex items-center gap-2 text-[11px] font-bold uppercase tracking-wider text-muted">
            <Cpu className="h-3.5 w-3.5" /> Engine Status
          </div>
          <Badge tone={modelReady ? 'green' : 'amber'} pulse={modelReady}>
            {modelReady ? 'Model ready' : 'Pipeline mode'}
          </Badge>
          <div className="mt-3 space-y-1.5 text-[11px] text-muted">
            <div className="flex justify-between">
              <span>Framework</span>
              <span className="font-semibold text-ink">Ultralytics</span>
            </div>
            <div className="flex justify-between">
              <span>Tracker</span>
              <span className="font-semibold text-ink">ByteTrack</span>
            </div>
            <div className="flex justify-between">
              <span>Classes</span>
              <span className="font-semibold text-light">8 postures</span>
            </div>
          </div>
        </div>
        <p className="px-1 text-[10.5px] leading-relaxed text-muted/80">
          Visual activity estimates for educational research. No facial recognition. No automated
          grading.
        </p>
      </div>
    </div>
  )

  return (
    <>
      {/* Desktop */}
      <aside className="hidden w-72 shrink-0 border-r border-line bg-surface/50 backdrop-blur-xl lg:block">
        <div className="sticky top-0 h-screen">{content}</div>
      </aside>

      {/* Mobile drawer */}
      {open && (
        <div className="fixed inset-0 z-[60] lg:hidden">
          <motion.div
            className="absolute inset-0 bg-black/70 backdrop-blur-sm"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onClose}
          />
          <motion.aside
            initial={{ x: '-100%' }}
            animate={{ x: 0 }}
            exit={{ x: '-100%' }}
            transition={{ type: 'spring', stiffness: 320, damping: 34 }}
            className="relative h-full w-72 border-r border-line bg-surface"
          >
            {content}
          </motion.aside>
        </div>
      )}
    </>
  )
}
