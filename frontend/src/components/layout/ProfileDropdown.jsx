import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { motion, AnimatePresence } from 'framer-motion'
import { LogOut, User as UserIcon, Settings as SettingsIcon, ChevronDown } from 'lucide-react'
import { useAuth } from '../../context/AuthContext.jsx'
import { initials } from '../../utils/format.js'

const ROLE_LABELS = {
  admin: 'Administrator',
  researcher: 'Researcher',
  instructor: 'Instructor',
  auditor: 'Auditor',
}

export default function ProfileDropdown() {
  const { user, logout } = useAuth()
  const [open, setOpen] = useState(false)
  const ref = useRef(null)

  useEffect(() => {
    const onClick = (e) => {
      if (ref.current && !ref.current.contains(e.target)) setOpen(false)
    }
    document.addEventListener('mousedown', onClick)
    return () => document.removeEventListener('mousedown', onClick)
  }, [])

  if (!user) return null

  return (
    <div className="relative" ref={ref}>
      <button
        onClick={() => setOpen((o) => !o)}
        className="flex items-center gap-2.5 rounded-xl border border-line bg-surface/70 px-2.5 py-1.5 transition-colors hover:border-emerald/40"
        aria-haspopup="menu"
        aria-expanded={open}
      >
        <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-primary to-emerald text-xs font-800 text-[#04120A]">
          {initials(user.full_name, user.email)}
        </span>
        <span className="hidden text-left sm:block">
          <span className="block text-xs font-semibold leading-tight text-ink">
            {user.full_name || user.email}
          </span>
          <span className="block text-[10px] leading-tight text-light/80">
            {ROLE_LABELS[user.role] || 'Researcher'}
          </span>
        </span>
        <ChevronDown className={`h-3.5 w-3.5 text-muted transition-transform ${open ? 'rotate-180' : ''}`} />
      </button>

      <AnimatePresence>
        {open && (
          <motion.div
            initial={{ opacity: 0, y: 8, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 6, scale: 0.98 }}
            transition={{ duration: 0.15 }}
            className="absolute right-0 mt-2 w-60 overflow-hidden rounded-xl border border-line bg-card shadow-card"
            role="menu"
          >
            <div className="border-b border-line px-4 py-3">
              <p className="truncate text-sm font-semibold text-ink">{user.full_name || 'Researcher'}</p>
              <p className="truncate text-xs text-muted">{user.email}</p>
            </div>
            <div className="py-1.5">
              <Link
                to="/dashboard/profile"
                onClick={() => setOpen(false)}
                className="flex items-center gap-2.5 px-4 py-2.5 text-sm text-muted transition-colors hover:bg-surface hover:text-ink"
                role="menuitem"
              >
                <UserIcon className="h-4 w-4" /> My Profile
              </Link>
              <Link
                to="/dashboard/settings"
                onClick={() => setOpen(false)}
                className="flex items-center gap-2.5 px-4 py-2.5 text-sm text-muted transition-colors hover:bg-surface hover:text-ink"
                role="menuitem"
              >
                <SettingsIcon className="h-4 w-4" /> Settings
              </Link>
            </div>
            <div className="border-t border-line py-1.5">
              <button
                onClick={() => {
                  setOpen(false)
                  logout()
                }}
                className="flex w-full items-center gap-2.5 px-4 py-2.5 text-sm text-red-400 transition-colors hover:bg-red-500/10"
                role="menuitem"
              >
                <LogOut className="h-4 w-4" /> Sign out
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
