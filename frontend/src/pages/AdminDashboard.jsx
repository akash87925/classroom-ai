import { Users, ShieldCheck, RefreshCw, UserCog } from 'lucide-react'
import DataTable from '../components/dashboard/DataTable.jsx'
import StatCard from '../components/dashboard/StatCard.jsx'
import Badge from '../components/common/Badge.jsx'
import Button from '../components/common/Button.jsx'
import { PageLoader } from '../components/common/LoadingSpinner.jsx'
import { useAsync } from '../hooks/useAsync.js'
import { authApi } from '../services/api.js'
import { initials, formatDateTime } from '../utils/format.js'

const ROLE_TONE = {
  admin: 'amber',
  researcher: 'green',
  instructor: 'cyan',
  auditor: 'slate',
}

export default function AdminDashboard() {
  const { data: users, loading, reload } = useAsync(() => authApi.users().then((r) => r.data), [])

  if (loading && !users) return <PageLoader label="Loading users…" />

  const list = users || []
  const admins = list.filter((u) => u.role === 'admin').length
  const active = list.filter((u) => u.is_active).length

  const columns = [
    {
      key: 'full_name',
      header: 'Researcher',
      render: (row) => (
        <div className="flex items-center gap-3">
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-primary to-emerald text-[11px] font-800 text-[#04120A]">
            {initials(row.full_name, row.email)}
          </span>
          <div className="min-w-0">
            <p className="truncate text-sm font-medium text-ink">{row.full_name || '—'}</p>
            <p className="truncate text-xs text-muted">{row.email}</p>
          </div>
        </div>
      ),
    },
    {
      key: 'institution',
      header: 'Institution',
      render: (row) => <span className="text-xs">{row.institution || '—'}</span>,
    },
    {
      key: 'role',
      header: 'Role',
      render: (row) => <Badge tone={ROLE_TONE[row.role] || 'slate'}>{row.role}</Badge>,
    },
    {
      key: 'is_active',
      header: 'Status',
      render: (row) => (
        <Badge tone={row.is_active ? 'green' : 'red'}>{row.is_active ? 'Active' : 'Disabled'}</Badge>
      ),
    },
    {
      key: 'last_login',
      header: 'Last login',
      render: (row) => <span className="text-xs">{formatDateTime(row.last_login)}</span>,
    },
  ]

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-800 text-ink">Admin Console</h2>
          <p className="mt-1 text-sm text-muted">
            Manage researcher accounts and access roles across the platform.
          </p>
        </div>
        <Button variant="secondary" icon={RefreshCw} onClick={reload} loading={loading}>
          Refresh
        </Button>
      </div>

      <div className="grid gap-4 sm:grid-cols-3">
        <StatCard label="Total Accounts" value={list.length} icon={Users} index={0} />
        <StatCard label="Administrators" value={admins} icon={ShieldCheck} accent="amber" index={1} />
        <StatCard label="Active Accounts" value={active} icon={UserCog} accent="cyan" index={2} />
      </div>

      <DataTable
        columns={columns}
        rows={list.map((u, i) => ({ ...u, id: u.user_id || i }))}
        searchKeys={['full_name', 'email', 'institution', 'role']}
        emptyTitle="No accounts yet"
        emptyDescription="Researcher accounts will appear here as they register."
        pageSize={10}
      />
    </div>
  )
}
