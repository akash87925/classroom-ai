import { Menu, Search } from 'lucide-react'
import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import ProfileDropdown from './ProfileDropdown.jsx'
import NotificationMenu from './NotificationMenu.jsx'
import PwaInstallButton from '../common/PwaInstallButton.jsx'

export default function Topbar({ onMenu, title = 'Overview' }) {
  const [query, setQuery] = useState('')
  const navigate = useNavigate()

  const submit = (e) => {
    e.preventDefault()
    const q = query.trim()
    navigate(q ? `/dashboard/history?search=${encodeURIComponent(q)}` : '/dashboard/history')
  }

  return (
    <header className="sticky top-0 z-40 border-b border-line bg-base/80 backdrop-blur-xl">
      <div className="flex items-center gap-3 px-4 py-3 sm:px-6">
        <button
          onClick={onMenu}
          className="rounded-xl border border-line bg-surface/70 p-2.5 text-muted transition-colors hover:text-ink lg:hidden"
          aria-label="Open navigation"
        >
          <Menu className="h-5 w-5" />
        </button>

        <h1 className="hidden text-lg font-bold text-ink md:block">{title}</h1>

        <form onSubmit={submit} className="relative ml-auto w-full max-w-xs sm:max-w-sm">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search sessions…"
            className="input pl-9"
            aria-label="Search sessions"
          />
        </form>

        <div className="flex items-center gap-2.5">
          <PwaInstallButton className="hidden sm:inline-flex" />
          <NotificationMenu />
          <ProfileDropdown />
        </div>
      </div>
    </header>
  )
}
