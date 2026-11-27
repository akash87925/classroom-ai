import { Navigate, useLocation } from 'react-router-dom'
import { useAuth } from '../../context/AuthContext.jsx'
import { PageLoader } from '../common/LoadingSpinner.jsx'

/**
 * Route guard: redirects unauthenticated users to the login page and keeps the
 * intended destination so we can return there after signing in.
 */
export default function ProtectedRoute({ children, roles }) {
  const { isAuthenticated, initializing, user } = useAuth()
  const location = useLocation()

  if (initializing) return <PageLoader label="Verifying session…" />

  if (!isAuthenticated) {
    return <Navigate to="/login" state={{ from: location.pathname }} replace />
  }

  if (roles && roles.length && !roles.includes(user?.role)) {
    return <Navigate to="/dashboard" replace />
  }

  return children
}
