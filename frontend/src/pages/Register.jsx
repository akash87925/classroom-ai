import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import toast from 'react-hot-toast'
import { Mail, Lock, User, Building2, GraduationCap, UserPlus } from 'lucide-react'
import AuthLayout from '../layouts/AuthLayout.jsx'
import InputField from '../components/common/InputField.jsx'
import Button from '../components/common/Button.jsx'
import { useAuth } from '../context/AuthContext.jsx'
import { ROLES } from '../utils/constants.js'

export default function Register() {
  const { register } = useAuth()
  const navigate = useNavigate()
  const [form, setForm] = useState({
    full_name: '',
    email: '',
    institution: '',
    department: '',
    password: '',
    confirm: '',
    role: 'researcher',
    agree: false,
  })
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const update = (key) => (e) => setForm((f) => ({ ...f, [key]: e.target.value }))

  const onSubmit = async (e) => {
    e.preventDefault()
    setError('')
    if (!form.email || !form.password) {
      setError('Email and password are required.')
      return
    }
    if (form.password.length < 6) {
      setError('Password must be at least 6 characters.')
      return
    }
    if (form.password !== form.confirm) {
      setError('Passwords do not match.')
      return
    }
    if (!form.agree) {
      setError('Please accept the research ethics statement.')
      return
    }
    setLoading(true)
    try {
      const user = await register({
        email: form.email.trim(),
        password: form.password,
        full_name: form.full_name,
        institution: form.institution,
        department: form.department,
        role: form.role,
      })
      toast.success(`Account created. Welcome, ${user.full_name || user.email}!`)
      navigate('/dashboard', { replace: true })
    } catch (err) {
      setError(err.message || 'Unable to create account.')
      toast.error(err.message || 'Unable to create account.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <AuthLayout
      title="Create your account"
      subtitle="Provision access for faculty, teaching assistants or research teams."
      footer={
        <>
          Already registered?{' '}
          <Link to="/login" className="font-semibold text-emerald hover:text-light">
            Sign in
          </Link>
        </>
      }
    >
      <form onSubmit={onSubmit} className="space-y-4">
        <InputField
          label="Full name"
          icon={User}
          placeholder="Dr. Jane Doe"
          value={form.full_name}
          onChange={update('full_name')}
        />
        <InputField
          label="Work email"
          type="email"
          icon={Mail}
          placeholder="jane.doe@university.edu"
          value={form.email}
          onChange={update('email')}
          autoComplete="email"
          required
        />
        <div className="grid gap-4 sm:grid-cols-2">
          <InputField
            label="Institution"
            icon={Building2}
            placeholder="State University"
            value={form.institution}
            onChange={update('institution')}
          />
          <InputField
            label="Department"
            icon={GraduationCap}
            placeholder="Education Sciences"
            value={form.department}
            onChange={update('department')}
          />
        </div>

        <div>
          <label className="label">Access permission level</label>
          <select value={form.role} onChange={update('role')} className="input">
            {ROLES.map((r) => (
              <option key={r.value} value={r.value}>
                {r.label}
              </option>
            ))}
          </select>
        </div>

        <div className="grid gap-4 sm:grid-cols-2">
          <InputField
            label="Create password"
            type="password"
            icon={Lock}
            placeholder="Minimum 6 characters"
            value={form.password}
            onChange={update('password')}
            autoComplete="new-password"
            required
          />
          <InputField
            label="Confirm password"
            type="password"
            icon={Lock}
            placeholder="Repeat password"
            value={form.confirm}
            onChange={update('confirm')}
            autoComplete="new-password"
            required
          />
        </div>

        <label className="flex items-start gap-2.5 text-xs leading-relaxed text-muted">
          <input
            type="checkbox"
            checked={form.agree}
            onChange={(e) => setForm((f) => ({ ...f, agree: e.target.checked }))}
            className="mt-0.5 h-4 w-4 rounded border-line bg-base text-emerald focus:ring-emerald/40"
          />
          I agree to uphold non-invasive educational observation ethics without facial tracking.
        </label>

        {error && (
          <p className="rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs font-medium text-red-300">
            {error}
          </p>
        )}

        <Button type="submit" variant="primary" size="lg" icon={UserPlus} loading={loading} fullWidth>
          Create Account
        </Button>
      </form>
    </AuthLayout>
  )
}
