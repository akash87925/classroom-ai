import axios from 'axios'

// Base URL comes from the environment (see .env / .env.example).
// In native Android apps (Capacitor/WebView) window.location.origin is 'capacitor://localhost'
// or 'http://localhost'. In that case, we fall back to the stored server URL or the configured production domain.
const getDefaultBaseUrl = () => {
  if (import.meta.env.VITE_API_URL) {
    return import.meta.env.VITE_API_URL
  }
  // Check if user set a custom server endpoint in mobile settings/storage
  const customServer = localStorage.getItem('cbd_server_url')
  if (customServer) {
    return customServer.endsWith('/') ? `${customServer}api` : `${customServer}/api`
  }
  // If running inside Capacitor mobile shell without a custom server configured
  const isCapacitor = window.Capacitor !== undefined || window.location.protocol === 'capacitor:'
  if (isCapacitor) {
    return 'http://10.0.2.2:8000/api' // Android emulator loopback / default local dev
  }
  return '/api'
}

const BASE_URL = getDefaultBaseUrl()

const TOKEN_KEY = 'cbd_token'

export const api = axios.create({
  baseURL: BASE_URL,
  timeout: 10000,
})

// Attach the stored JWT to every request.
api.interceptors.request.use((config) => {
  const token = localStorage.getItem(TOKEN_KEY)
  if (token) {
    config.headers.Authorization = `Bearer ${token}`
  }
  return config
})

// Normalise errors and handle expired sessions globally.
api.interceptors.response.use(
  (response) => response,
  (error) => {
    const status = error?.response?.status

    if (status === 401) {
      // Token expired / invalid — clear session so the UI can redirect to login.
      localStorage.removeItem(TOKEN_KEY)
      localStorage.removeItem('cbd_user')
      if (!window.location.pathname.startsWith('/login')) {
        window.dispatchEvent(new CustomEvent('cbd:unauthorized'))
      }
    }

    // Network-level failure (no HTTP response at all): the backend is offline,
    // unreachable, or the request was blocked by CORS / the network. Surface an
    // actionable message instead of a generic "something went wrong".
    if (!error?.response) {
      const isTimeout =
        error?.code === 'ECONNABORTED' || /timeout/i.test(error?.message || '')
      return Promise.reject({
        status: 0,
        message: isTimeout
          ? 'The AI service did not respond in time. It may still be starting up — please retry in a moment.'
          : 'Cannot reach the AI service. The backend may be offline or not accepting requests from this site (CORS/URL misconfiguration).',
        raw: error,
      })
    }

    const detail =
      error?.response?.data?.detail ||
      error?.message ||
      'Something went wrong. Please try again.'

    return Promise.reject({
      status: status || 0,
      message: typeof detail === 'string' ? detail : 'Request failed.',
      raw: error,
    })
  },
)

export const tokenStore = {
  get: () => localStorage.getItem(TOKEN_KEY),
  set: (token) => localStorage.setItem(TOKEN_KEY, token),
  clear: () => localStorage.removeItem(TOKEN_KEY),
}

// ---------------------------------------------------------------------------
// Typed endpoint helpers
// ---------------------------------------------------------------------------
export const authApi = {
  login: (email, password) => api.post('/auth/login', { email, password }),
  register: (payload) => api.post('/auth/register', payload),
  me: () => api.get('/auth/me'),
  updateMe: (payload) => api.put('/auth/me', payload),
  changePassword: (payload) => api.post('/auth/change-password', payload),
  forgotPassword: (email) => api.post('/auth/forgot-password', { email }),
  resetPassword: (payload) => api.post('/auth/reset-password', payload),
  users: () => api.get('/auth/users'),
}

export const sessionApi = {
  list: (params) => api.get('/sessions', { params }),
  get: (id) => api.get(`/sessions/${id}`),
  summaries: (id) => api.get(`/sessions/${id}/summaries`),
  detections: (id, limit = 2000) => api.get(`/sessions/${id}/detections`, { params: { limit } }),
  remove: (id) => api.delete(`/sessions/${id}`),
  purge: (days) => api.post('/sessions/purge', null, { params: { days } }),
  clearAll: (confirm) => api.post('/sessions/clear-all', null, { params: { confirm } }),
}

export const analyticsApi = {
  overview: () => api.get('/analytics/overview'),
  overallDistribution: () => api.get('/analytics/overall-distribution'),
  sessionsSummary: (limit = 200) => api.get('/analytics/sessions-summary', { params: { limit } }),
  byHour: () => api.get('/analytics/by-hour'),
  kpis: (id) => api.get(`/analytics/session/${id}/kpis`),
  distribution: (id) => api.get(`/analytics/session/${id}/distribution`),
  groups: (id) => api.get(`/analytics/session/${id}/groups`),
  timeline: (id, bins = 30) => api.get(`/analytics/session/${id}/timeline`, { params: { bins } }),
  overTime: (id, granularity = 'minute') =>
    api.get(`/analytics/session/${id}/over-time`, { params: { granularity } }),
}

export const systemApi = {
  health: () => api.get('/health'),
  classes: () => api.get('/system/classes'),
  modelStatus: () => api.get('/system/model-status'),
  environment: () => api.get('/system/environment'),
  dbStats: () => api.get('/system/db-stats'),
  getSettings: () => api.get('/settings'),
  updateSettings: (patch) => api.put('/settings', patch),
  resetSettings: () => api.post('/settings/reset'),
}

export const inferenceApi = {
  status: () => api.get('/inference/status'),
  // `temporal` enables the backend's consecutive-frame confirmation and
  // stale-track removal. Live camera passes true; a one-off photo passes false,
  // because unconfirmed detections on a single frame would otherwise be dropped.
  detect: (blob, frameNumber = 0, temporal = null, streamId = null) => {
    const form = new FormData()
    form.append('file', blob, 'frame.jpg')
    const params = { frame_number: frameNumber }
    if (temporal !== null) params.temporal = temporal
    if (streamId) params.stream_id = streamId
    return api.post('/inference/detect', form, {
      params,
      headers: { 'Content-Type': 'multipart/form-data' },
      // The very first call may also load the YOLO weights on the backend
      // (CPU-bound, can take well over the default 30s). Allow a long
      // cold-start window so the request isn't aborted before it completes.
      timeout: 180000,
    })
  },
  reset: async () => {
    let lastError
    for (let attempt = 0; attempt < 2; attempt += 1) {
      try {
        return await api.post('/inference/reset', null, { timeout: 45000 })
      } catch (error) {
        lastError = error
        const status = error?.status || error?.raw?.response?.status
        const canRetry = status === 0 || [502, 503, 504].includes(status)
        if (!canRetry || attempt === 1) throw error
        await new Promise((resolve) => setTimeout(resolve, 1500))
      }
    }
    throw lastError
  },
}

export default api
