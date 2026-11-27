import { Eye, Github, Linkedin, Twitter, Mail } from 'lucide-react'
import { Link } from 'react-router-dom'
import { APP_NAME } from '../../utils/constants.js'

const COLUMNS = [
  {
    title: 'Platform',
    links: [
      { label: 'Dashboard', to: '/dashboard' },
      { label: 'Live Camera', to: '/dashboard/live' },
      { label: 'Analytics', to: '/dashboard/analytics' },
      { label: 'Session History', to: '/dashboard/history' },
    ],
  },
  {
    title: 'Resources',
    links: [
      { label: 'Features', to: '/#features' },
      { label: 'How It Works', to: '/#how-it-works' },
      { label: 'Model Lab', to: '/dashboard/model' },
      { label: 'Get Started', to: '/register' },
    ],
  },
  {
    title: 'Account',
    links: [
      { label: 'Sign In', to: '/login' },
      { label: 'Create Account', to: '/register' },
      { label: 'Reset Password', to: '/forgot-password' },
      { label: 'Profile', to: '/dashboard/profile' },
    ],
  },
]

export default function Footer() {
  return (
    <footer id="contact" className="border-t border-line bg-surface/40">
      <div className="section-pad grid gap-10 py-14 md:grid-cols-2 lg:grid-cols-5">
        <div className="lg:col-span-2">
          <div className="flex items-center gap-3">
            <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-primary via-emerald to-light text-[#04120A] shadow-glow-sm">
              <Eye className="h-5 w-5" strokeWidth={2.4} />
            </span>
            <span className="font-display text-lg font-800 text-ink">
              Classroom<span className="text-emerald">AI</span>
            </span>
          </div>
          <p className="mt-4 max-w-sm text-sm leading-relaxed text-muted">
            AI-powered real-time classroom activity analytics. Multi-student tracking, engagement
            insights and zero-biometric privacy — engineered for responsible educational research.
          </p>
          <div className="mt-5 flex items-center gap-3">
            {[Twitter, Linkedin, Github, Mail].map((Icon, i) => (
              <a
                key={i}
                href="#contact"
                className="flex h-9 w-9 items-center justify-center rounded-lg border border-line bg-card text-muted transition-all hover:border-emerald/40 hover:text-emerald"
                aria-label="Social link"
              >
                <Icon className="h-4 w-4" />
              </a>
            ))}
          </div>
        </div>

        {COLUMNS.map((col) => (
          <div key={col.title}>
            <h4 className="text-sm font-bold text-ink">{col.title}</h4>
            <ul className="mt-4 space-y-2.5">
              {col.links.map((link) => (
                <li key={link.label}>
                  <Link
                    to={link.to}
                    className="text-sm text-muted transition-colors hover:text-emerald"
                  >
                    {link.label}
                  </Link>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>

      <div className="border-t border-line">
        <div className="section-pad flex flex-col items-center justify-between gap-3 py-5 text-xs text-muted sm:flex-row">
          <p>© {new Date().getFullYear()} {APP_NAME}. For authorised educational research use.</p>
          <p>No facial recognition · No automated grading · On-premise data only.</p>
        </div>
      </div>
    </footer>
  )
}
