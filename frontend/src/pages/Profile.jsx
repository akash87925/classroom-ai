import { useState } from 'react'
import toast from 'react-hot-toast'
import { User, Building2, GraduationCap, Save, KeyRound, Copy, Check, ShieldCheck, Mail } from 'lucide-react'
import InputField from '../components/common/InputField.jsx'
import Button from '../components/common/Button.jsx'
import Badge from '../components/common/Badge.jsx'
import { useAuth } from '../context/AuthContext.jsx'
import { authApi } from '../services/api.js'
import { initials, formatDateTime } from '../utils/format.js'

const ROLE_LABELS = {
  admin: 'Administrator',
  researcher: 'Lead Researcher',
  instructor: 'Classroom Instructor',
  auditor: 'Institutional Auditor',
}

export default function Profile() {
  const { user, updateProfile } = useAuth()
  const [form, setForm] = useState({
    full_name: user?.full_name || '',
    institution: user?.institution || '',
    department: user?.department || '',
  })
  const [pwd, setPwd] = useState({ current_password: '', new_password: '', confirm: '' })
  const [savingProfile, setSavingProfile] = useState(false)
  const [savingPwd, setSavingPwd] = useState(false)
  const [copied, setCopied] = useState(false)

  const set = (key) => (e) => setForm((f) => ({ ...f, [key]: e.target.value }))
  const setP = (key) => (e) => setPwd((f) => ({ ...f, [key]: e.target.value }))

  const saveProfile = async (e) => {
    e.preventDefault()
    setSavingProfile(true)
    try {
      await updateProfile(form)
      toast.success('Profile updated.')
    } catch (err) {
      toast.error(err.message)
    } finally {
      setSavingProfile(false)
    }
  }

  const changePassword = async (e) => {
    e.preventDefault()
    if (pwd.new_password.length < 6) {
      toast.error('New password must be at least 6 characters.')
      return
    }
    if (pwd.new_password !== pwd.confirm) {
      toast.error('New passwords do not match.')
      return
    }
    setSavingPwd(true)
    try {
      const { data } = await authApi.changePassword({
        current_password: pwd.current_password,
        new_password: pwd.new_password,
      })
      toast.success(data.message)
      setPwd({ current_password: '', new_password: '', confirm: '' })
    } catch (err) {
      toast.error(err.message)
    } finally {
      setSavingPwd(false)
    }
  }

  const copyKey = async () => {
    try {
      await navigator.clipboard.writeText(user?.api_key || '')
      setCopied(true)
      toast.success('API key copied.')
      setTimeout(() => setCopied(false), 2000)
    } catch {
      toast.error('Clipboard unavailable.')
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-800 text-ink">My Profile</h2>
        <p className="mt-1 text-sm text-muted">
          Manage your researcher identity, credentials and workstation access.
        </p>
      </div>

      <div className="grid gap-5 lg:grid-cols-3">
        {/* Identity card */}
        <div className="card p-6 text-center lg:col-span-1">
          <div className="mx-auto flex h-20 w-20 items-center justify-center rounded-2xl bg-gradient-to-br from-primary via-emerald to-light font-display text-2xl font-800 text-[#04120A] shadow-glow-sm">
            {initials(user?.full_name, user?.email)}
          </div>
          <h3 className="mt-4 text-lg font-bold text-ink">{user?.full_name || 'Researcher'}</h3>
          <p className="text-sm text-light">{ROLE_LABELS[user?.role] || 'Researcher'}</p>
          <div className="mt-3 flex justify-center">
            <Badge tone="green" pulse icon={ShieldCheck}>
              Verified Account
            </Badge>
          </div>
          <div className="mt-6 space-y-3 text-left">
            <MetaRow icon={Mail} label="Email" value={user?.email} />
            <MetaRow icon={Building2} label="Institution" value={user?.institution || '—'} />
            <MetaRow icon={GraduationCap} label="Department" value={user?.department || '—'} />
            <MetaRow icon={ShieldCheck} label="Last login" value={formatDateTime(user?.last_login)} />
          </div>
        </div>

        <div className="space-y-5 lg:col-span-2">
          {/* Edit profile */}
          <form onSubmit={saveProfile} className="card p-5">
            <h3 className="flex items-center gap-2 text-sm font-bold text-ink">
              <User className="h-4 w-4 text-emerald" /> Profile Details
            </h3>
            <div className="mt-4 grid gap-4 sm:grid-cols-2">
              <InputField
                label="Full name"
                icon={User}
                value={form.full_name}
                onChange={set('full_name')}
                placeholder="Dr. Jane Doe"
              />
              <InputField
                label="Institution"
                icon={Building2}
                value={form.institution}
                onChange={set('institution')}
                placeholder="State University"
              />
              <InputField
                label="Department"
                icon={GraduationCap}
                value={form.department}
                onChange={set('department')}
                placeholder="Education Sciences"
                className="sm:col-span-2"
              />
            </div>
            <div className="mt-5 flex justify-end">
              <Button type="submit" variant="primary" icon={Save} loading={savingProfile}>
                Save Changes
              </Button>
            </div>
          </form>

          {/* Change password */}
          <form onSubmit={changePassword} className="card p-5">
            <h3 className="flex items-center gap-2 text-sm font-bold text-ink">
              <KeyRound className="h-4 w-4 text-emerald" /> Change Password
            </h3>
            <div className="mt-4 grid gap-4 sm:grid-cols-3">
              <InputField
                label="Current password"
                type="password"
                value={pwd.current_password}
                onChange={setP('current_password')}
                required
              />
              <InputField
                label="New password"
                type="password"
                value={pwd.new_password}
                onChange={setP('new_password')}
                required
              />
              <InputField
                label="Confirm new"
                type="password"
                value={pwd.confirm}
                onChange={setP('confirm')}
                required
              />
            </div>
            <div className="mt-5 flex justify-end">
              <Button type="submit" variant="primary" icon={KeyRound} loading={savingPwd}>
                Update Password
              </Button>
            </div>
          </form>

          {/* API key */}
          <div className="card p-5">
            <h3 className="text-sm font-bold text-ink">Workstation API Key</h3>
            <p className="mt-1.5 text-xs text-muted">
              Use this key to authenticate automated reporting against the REST API.
            </p>
            <div className="mt-4 flex items-center gap-3">
              <code className="flex-1 truncate rounded-xl border border-line bg-base/70 px-4 py-2.5 font-mono text-sm text-light">
                {user?.api_key || '—'}
              </code>
              <Button variant="secondary" icon={copied ? Check : Copy} onClick={copyKey}>
                {copied ? 'Copied' : 'Copy'}
              </Button>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

function MetaRow({ icon: Icon, label, value }) {
  return (
    <div className="flex items-start gap-3 rounded-xl border border-line bg-surface/50 p-3">
      <Icon className="mt-0.5 h-4 w-4 shrink-0 text-emerald" />
      <div className="min-w-0">
        <p className="text-[11px] uppercase tracking-wider text-muted">{label}</p>
        <p className="truncate text-sm font-medium text-ink">{value}</p>
      </div>
    </div>
  )
}
