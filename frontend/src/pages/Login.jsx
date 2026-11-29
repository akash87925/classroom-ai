import { useState, useEffect } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import toast from 'react-hot-toast'
import { Mail, Lock, LogIn, Info, KeyRound, ExternalLink } from 'lucide-react'
import AuthLayout from '../layouts/AuthLayout.jsx'
import InputField from '../components/common/InputField.jsx'
import Button from '../components/common/Button.jsx'
import { useAuth } from '../context/AuthContext.jsx'

export default function Login() {
  const { login, googleLogin } = useAuth()
  const navigate = useNavigate()
  const location = useLocation()
  const [form, setForm] = useState({ email: '', password: '', remember: true })
  const [loading, setLoading] = useState(false)
  const [googleLoading, setGoogleLoading] = useState(false)
  const [showGoogleModal, setShowGoogleModal] = useState(false)
  const [gmailInput, setGmailInput] = useState('')
  const [clientIdInput, setClientIdInput] = useState('')
  const [clientId, setClientId] = useState(() => {
    return import.meta.env.VITE_GOOGLE_CLIENT_ID || localStorage.getItem('google_client_id') || ''
  })
  const [error, setError] = useState('')

  useEffect(() => {
    if (!window.google?.accounts?.id || !clientId) return
    try {
      window.google.accounts.id.initialize({
        client_id: clientId,
        callback: async (res) => {
          if (res?.credential) {
            setGoogleLoading(true)
            try {
              const user = await googleLogin(res.credential)
              toast.success(`Signed in as ${user.full_name || user.email}!`)
              navigate('/dashboard/live', { replace: true })
            } catch (err) {
              toast.error('Google Sign-In failed')
            } finally {
              setGoogleLoading(false)
            }
          }
        },
      })

      const container = document.getElementById('gsi-button-container')
      if (container) {
        container.innerHTML = ''
        window.google.accounts.id.renderButton(container, {
          theme: 'outline',
          size: 'large',
          text: 'signin_with',
          shape: 'rectangular',
          width: '100%',
        })
      }
    } catch (e) {
      console.warn('Google Identity Services init error:', e)
    }
  }, [clientId, googleLogin, navigate])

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

  const handleSaveClientId = (e) => {
    e.preventDefault()
    if (!clientIdInput.trim()) {
      toast.error('Please enter a valid Google Client ID.')
      return
    }
    const clean = clientIdInput.trim()
    localStorage.setItem('google_client_id', clean)
    setClientId(clean)
    toast.success('Google Client ID connected! Initializing Google Account chooser...')
    setShowGoogleModal(false)
  }

  const handleGoogleSubmit = async (e) => {
    if (e) e.preventDefault()
    const targetGmail = (gmailInput || form.email || 'akash@gmail.com').trim()
    if (!targetGmail.includes('@')) {
      toast.error('Please enter a valid Gmail address.')
      return
    }
    setGoogleLoading(true)
    try {
      const user = await googleLogin(targetGmail)
      toast.success(`Signed in with Google as ${user.email}!`)
      setShowGoogleModal(false)
      navigate('/dashboard/live', { replace: true })
    } catch (err) {
      toast.error('Google Sign-In failed. Please try again.')
    } finally {
      setGoogleLoading(false)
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
      {/* Google / Gmail Sign-In Section */}
      <div className="mb-5 space-y-3">
        {clientId ? (
          <div className="flex flex-col items-center justify-center">
            <div id="gsi-button-container" className="w-full flex justify-center min-h-[44px]" />
          </div>
        ) : (
          <button
            type="button"
            onClick={() => setShowGoogleModal(true)}
            className="flex w-full items-center justify-center gap-3 rounded-xl border border-line bg-surface/80 hover:bg-surface px-4 py-3 text-sm font-semibold text-ink transition-all shadow-sm hover:border-emerald/40 hover:shadow-md"
          >
            <svg className="h-5 w-5 shrink-0" viewBox="0 0 24 24">
              <path
                fill="#4285F4"
                d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"
              />
              <path
                fill="#34A853"
                d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"
              />
              <path
                fill="#FBBC05"
                d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.06H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.94l2.85-2.22.81-.63z"
              />
              <path
                fill="#EA4335"
                d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.06l3.66 2.84c.87-2.6 3.3-4.52 6.16-4.52z"
              />
            </svg>
            Continue with Google / Gmail
          </button>
        )}

        <div className="relative flex items-center justify-center">
          <div className="w-full border-t border-line/60" />
          <span className="absolute bg-base px-3 text-xs uppercase text-muted tracking-wider">
            or sign in with email
          </span>
        </div>
      </div>

      <form onSubmit={onSubmit} className="space-y-5">
        <InputField
          label="Institutional or Personal Gmail / Email"
          type="email"
          icon={Mail}
          placeholder="yourname@gmail.com"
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

      {/* Google / Gmail Sign-In Modal */}
      {showGoogleModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-md">
          <div className="w-full max-w-lg rounded-2xl border border-line bg-surface p-6 shadow-2xl animate-in fade-in zoom-in-95 duration-200">
            <div className="flex items-center gap-3 border-b border-line pb-4">
              <svg className="h-7 w-7 shrink-0" viewBox="0 0 24 24">
                <path fill="#4285F4" d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z" />
                <path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z" />
                <path fill="#FBBC05" d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.06H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.94l2.85-2.22.81-.63z" />
                <path fill="#EA4335" d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.06l3.66 2.84c.87-2.6 3.3-4.52 6.16-4.52z" />
              </svg>
              <div>
                <h3 className="text-base font-bold text-ink">Original Google Sign-In Setup</h3>
                <p className="text-xs text-muted">Connect your official Google OAuth 2.0 Account</p>
              </div>
            </div>

            <div className="mt-4 space-y-4">
              <div className="rounded-xl border border-emerald/20 bg-emerald/5 p-3.5 text-xs text-muted leading-relaxed">
                <span className="font-semibold text-emerald block mb-1">How Google OAuth 2.0 Works:</span>
                Google requires any deployed web application to register an authorized <strong>Google Cloud OAuth Client ID</strong> to open the official <code className="text-ink">accounts.google.com</code> account chooser popup.
              </div>

              {/* Option 1: Official Google OAuth Client ID */}
              <form onSubmit={handleSaveClientId} className="space-y-3 rounded-xl border border-line bg-base/50 p-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-ink flex items-center gap-1.5">
                    <KeyRound className="h-3.5 w-3.5 text-emerald" />
                    Enter Google Cloud Client ID
                  </span>
                  <a
                    href="https://console.cloud.google.com/apis/credentials"
                    target="_blank"
                    rel="noreferrer"
                    className="text-[11px] text-emerald hover:underline flex items-center gap-1"
                  >
                    Console <ExternalLink className="h-2.5 w-2.5" />
                  </a>
                </div>
                <InputField
                  placeholder="e.g. 123456789-xxx.apps.googleusercontent.com"
                  value={clientIdInput}
                  onChange={(e) => setClientIdInput(e.target.value)}
                />
                <Button type="submit" variant="primary" size="sm" fullWidth>
                  Enable Official Google Account Chooser
                </Button>
              </form>

              {/* Option 2: Instant Direct Gmail Login */}
              <form onSubmit={handleGoogleSubmit} className="space-y-3 rounded-xl border border-line bg-base/50 p-4">
                <span className="text-xs font-semibold text-ink flex items-center gap-1.5">
                  <Mail className="h-3.5 w-3.5 text-blue-400" />
                  Or Sign In Directly With Your Original Gmail
                </span>
                <InputField
                  type="email"
                  placeholder="yourname@gmail.com"
                  value={gmailInput}
                  onChange={(e) => setGmailInput(e.target.value)}
                />
                <Button type="submit" variant="secondary" size="sm" loading={googleLoading} fullWidth>
                  Continue with this Gmail Account
                </Button>
              </form>

              <div className="flex justify-end pt-2">
                <Button variant="ghost" size="sm" type="button" onClick={() => setShowGoogleModal(false)}>
                  Close
                </Button>
              </div>
            </div>
          </div>
        </div>
      )}
    </AuthLayout>
  )
}
