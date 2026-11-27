import { useState } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import toast from 'react-hot-toast'
import { Mail, Lock, LogIn, Info } from 'lucide-react'
import AuthLayout from '../layouts/AuthLayout.jsx'
import InputField from '../components/common/InputField.jsx'
import Button from '../components/common/Button.jsx'
import { useAuth } from '../context/AuthContext.jsx'

export default function Login() {
  const { login } = useAuth()
  const navigate = useNavigate()
  const location = useLocation()
  const [form, setForm] = useState({ email: '', password: '', remember: true })
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const update = (key) => (e) => setForm((f) => ({ ...f, [key]: e.target.value }))

  const onSubmit = async (e) => {
    e.preventDefault()
    setError('')
    if (!form.email || !form.password) {
      setError('Please enter your email and password.')
      return
    }
    setLoading(true)
    try {
      const user = await login(form.email.trim(), form.password)
      toast.success(`Welcome back, ${user.full_name || user.email}!`)
      navigate(location.state?.from || '/dashboard', { replace: true })
    } catch (err) {
      setError(err.message || 'Unable to sign in.')
      toast.error(err.message || 'Unable to sign in.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <AuthLayout
      title="Sign in to your workspace"
      subtitle="Access live classroom telemetry and historical session analytics."
      footer={
        <>
          Don&apos;t have an account?{' '}
          <Link to="/register" className="font-semibold text-emerald hover:text-light">
            Create one
          </Link>
        </>
      }
    >
      <form onSubmit={onSubmit} className="space-y-5">
        <InputField
          label="Institutional email"
          type="email"
          icon={Mail}
          placeholder="researcher@university.edu"
          value={form.email}
          onChange={update('email')}
          autoComplete="email"
          required
        />
        <InputField
          label="Password"
          type="password"
          icon={Lock}
          placeholder="Enter your password"
          value={form.password}
          onChange={update('password')}
          autoComplete="current-password"
          error={error}
          required
        />

        <div className="flex items-center justify-between">
          <label className="flex items-center gap-2 text-sm text-muted">
            <input
              type="checkbox"
              checked={form.remember}
              onChange={(e) => setForm((f) => ({ ...f, remember: e.target.checked }))}
              className="h-4 w-4 rounded border-line bg-base text-emerald focus:ring-emerald/40"
            />
            Remember this workstation
          </label>
          <Link to="/forgot-password" className="text-sm font-medium text-emerald hover:text-light">
            Forgot password?
          </Link>
        </div>

        <Button type="submit" variant="primary" size="lg" icon={LogIn} loading={loading} fullWidth>
          Sign In Securely
        </Button>
      </form>

      <div className="mt-6 flex items-start gap-2.5 rounded-xl border border-line bg-surface/60 p-3.5 text-xs text-muted">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-emerald" />
        <span>
          First run? A default administrator is provisioned automatically:
          <span className="ml-1 font-semibold text-ink">admin@classroom.ai</span> /{' '}
          <span className="font-semibold text-ink">Admin@12345</span>. Change it after signing in.
        </span>
      </div>
    </AuthLayout>
  )
}
