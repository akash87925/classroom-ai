import { useState } from 'react'
import { Link } from 'react-router-dom'
import toast from 'react-hot-toast'
import { Mail, KeyRound, Lock, ArrowLeft, ShieldCheck } from 'lucide-react'
import AuthLayout from '../layouts/AuthLayout.jsx'
import InputField from '../components/common/InputField.jsx'
import Button from '../components/common/Button.jsx'
import { authApi } from '../services/api.js'

export default function ForgotPassword() {
  const [step, setStep] = useState('request')
  const [email, setEmail] = useState('')
  const [token, setToken] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [hint, setHint] = useState('')

  const requestToken = async (e) => {
    e.preventDefault()
    setError('')
    setLoading(true)
    try {
      const { data } = await authApi.forgotPassword(email.trim())
      toast.success(data.message)
      if (data?.detail?.token) {
        setToken(data.detail.token)
        setHint(`Recovery token generated: ${data.detail.token} (valid ${data.detail.ttl_minutes} min).`)
      } else {
        setHint('If that email is registered, a recovery token has been generated.')
      }
      setStep('reset')
    } catch (err) {
      setError(err.message || 'Unable to generate a recovery token.')
    } finally {
      setLoading(false)
    }
  }

  const resetPassword = async (e) => {
    e.preventDefault()
    setError('')
    if (newPassword.length < 6) {
      setError('Password must be at least 6 characters.')
      return
    }
    setLoading(true)
    try {
      const { data } = await authApi.resetPassword({
        email: email.trim(),
        token: token.trim(),
        new_password: newPassword,
      })
      toast.success(data.message)
      setStep('done')
    } catch (err) {
      setError(err.message || 'Unable to reset password.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <AuthLayout
      title="Recover your credentials"
      subtitle="Generate a recovery token and set a new password for your account."
      footer={
        <Link
          to="/login"
          className="inline-flex items-center gap-1.5 font-semibold text-emerald hover:text-light"
        >
          <ArrowLeft className="h-3.5 w-3.5" /> Back to sign in
        </Link>
      }
    >
      {step === 'request' && (
        <form onSubmit={requestToken} className="space-y-5">
          <InputField
            label="Registered email"
            type="email"
            icon={Mail}
            placeholder="researcher@university.edu"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            error={error}
            required
          />
          <Button type="submit" variant="primary" size="lg" icon={KeyRound} loading={loading} fullWidth>
            Send Recovery Token
          </Button>
        </form>
      )}

      {step === 'reset' && (
        <form onSubmit={resetPassword} className="space-y-5">
          {hint && (
            <p className="flex items-start gap-2 rounded-xl border border-emerald/30 bg-emerald/10 px-3.5 py-3 text-xs text-light">
              <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0" />
              {hint}
            </p>
          )}
          <InputField
            label="Recovery token"
            icon={KeyRound}
            placeholder="6-digit token"
            value={token}
            onChange={(e) => setToken(e.target.value)}
            maxLength={6}
            required
          />
          <InputField
            label="New password"
            type="password"
            icon={Lock}
            placeholder="Minimum 6 characters"
            value={newPassword}
            onChange={(e) => setNewPassword(e.target.value)}
            error={error}
            required
          />
          <Button type="submit" variant="primary" size="lg" icon={Lock} loading={loading} fullWidth>
            Update Password
          </Button>
        </form>
      )}

      {step === 'done' && (
        <div className="space-y-5 text-center">
          <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl border border-emerald/30 bg-emerald/10 text-emerald">
            <ShieldCheck className="h-7 w-7" />
          </div>
          <p className="text-sm text-muted">
            Your password has been updated successfully. You can now sign in with your new
            credentials.
          </p>
          <Link to="/login">
            <Button variant="primary" size="lg" fullWidth>
              Continue to Sign In
            </Button>
          </Link>
        </div>
      )}
    </AuthLayout>
  )
}
