import { useState } from 'react'
import { Outlet, useLocation } from 'react-router-dom'
import Sidebar from './Sidebar.jsx'
import Topbar from './Topbar.jsx'

const TITLES = {
  '/dashboard': 'Executive Overview',
  '/dashboard/live': 'Live Camera Vision',
  '/dashboard/video': 'Video Review & Pipeline',
  '/dashboard/analytics': 'Behaviour Analytics',
  '/dashboard/history': 'Telemetry Vault',
  '/dashboard/model': 'Model Lab',
  '/dashboard/settings': 'System & Governance',
  '/dashboard/profile': 'My Profile',
  '/dashboard/admin': 'Admin Console',
}

export default function DashboardLayout() {
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const { pathname } = useLocation()
  const title = TITLES[pathname] || 'Dashboard'

  return (
    <div className="flex min-h-screen bg-base">
      <Sidebar open={sidebarOpen} onClose={() => setSidebarOpen(false)} />
      <div className="flex min-w-0 flex-1 flex-col">
        <Topbar onMenu={() => setSidebarOpen(true)} title={title} />
        <main className="flex-1 px-4 py-6 sm:px-6 lg:px-8">
          <div className="mx-auto w-full max-w-7xl">
            <Outlet />
          </div>
        </main>
        <footer className="border-t border-line px-6 py-4 text-center text-xs text-muted">
          Classroom AI · visual activity estimates for authorised educational research.
        </footer>
      </div>
    </div>
  )
}
