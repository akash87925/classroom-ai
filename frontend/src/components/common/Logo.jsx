import { Link } from 'react-router-dom'
import { Eye } from 'lucide-react'

/**
 * Brand mark used in the navbar, footer, sidebar and auth pages.
 */
export default function Logo({ to = '/', showText = true, subtitle = 'CLASSROOM ACTIVITY RESEARCH', size = 'md' }) {
  const sizes = { sm: 'h-9 w-9', md: 'h-10 w-10', lg: 'h-12 w-12' }
  return (
    <Link to={to} className="group inline-flex items-center gap-3">
      <span
        className={`${sizes[size]} flex items-center justify-center rounded-xl border border-emerald/40 bg-gradient-to-br from-primary via-emerald to-light text-[#04120A] shadow-glow-sm transition-transform duration-300 group-hover:scale-105`}
      >
        <Eye className="h-5 w-5" strokeWidth={2.4} />
      </span>
      {showText && (
        <span className="flex flex-col leading-none">
          <span className="font-display text-[1rem] font-800 text-ink">
            Classroom<span className="text-emerald">AI</span>
          </span>
          <span className="mt-0.5 text-[9px] font-bold tracking-[0.16em] text-light/80">
            {subtitle}
          </span>
        </span>
      )}
    </Link>
  )
}
