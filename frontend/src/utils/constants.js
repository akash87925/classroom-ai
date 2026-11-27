// Shared constants for the frontend.

export const APP_NAME = 'Classroom AI'
export const APP_TAGLINE = 'Real-Time Classroom Intelligence'

export const LANDING_NAV = [
  { label: 'Home', href: '#home' },
  { label: 'About', href: '#about' },
  { label: 'Features', href: '#features' },
  { label: 'Services', href: '#services' },
  { label: 'Contact', href: '#contact' },
]

export const DASHBOARD_NAV = [
  { label: 'Overview', to: '/dashboard', icon: 'gauge' },
  { label: 'Live Camera', to: '/dashboard/live', icon: 'camera' },
  { label: 'Video Review', to: '/dashboard/video', icon: 'video' },
  { label: 'Analytics', to: '/dashboard/analytics', icon: 'chart' },
  { label: 'Session History', to: '/dashboard/history', icon: 'database' },
  { label: 'Model Lab', to: '/dashboard/model', icon: 'brain' },
  { label: 'Settings', to: '/dashboard/settings', icon: 'settings' },
  { label: 'Profile', to: '/dashboard/profile', icon: 'user' },
]

export const ADMIN_NAV = { label: 'Admin Console', to: '/dashboard/admin', icon: 'shield' }

export const ROLES = [
  { value: 'researcher', label: 'Researcher — full telemetry access' },
  { value: 'instructor', label: 'Instructor — live camera & video review' },
  { value: 'auditor', label: 'Auditor — compliance & history (read only)' },
]

export const KPI_LABELS = {
  attentive: 'ATTENTIVE',
  reading: 'READING',
  writing: 'WRITING',
  watching_phone: 'WATCHING MOBILE',
  sleeping: 'SLEEPING',
  talking: 'TALKING',
  standing: 'STANDING',
  bowed_down: 'BOWED DOWN',
  looking_away: 'LOOKING AWAY',
  unknown: 'UNKNOWN',
}

// Fallback colours used before the taxonomy loads from the API.
// These must match config.py CLASS_COLORS (10-class canonical taxonomy).
export const CLASS_COLORS = {
  // Canonical UPPERCASE (primary)
  READING: '#10B981',
  WRITING: '#06B6D4',
  SLEEPING: '#8B5CF6',
  ATTENTIVE: '#0EA5E9',
  'WATCHING MOBILE': '#F59E0B',
  STANDING: '#84CC16',
  TALKING: '#EAB308',
  'BOWED DOWN': '#F43F5E',
  'LOOKING AWAY': '#D946EF',
  UNKNOWN: '#64748B',
  // Legacy aliases for compatibility with older API responses
  Attentive: '#0EA5E9',
  Reading: '#10B981',
  Writing: '#06B6D4',
  'Using Phone': '#F59E0B',
  'Watching Phone': '#F59E0B',
  Sleeping: '#8B5CF6',
  Talking: '#EAB308',
  Distracted: '#D946EF',
  'Bowed Down': '#F43F5E',
  Standing: '#84CC16',
  Absent: '#64748B',
  Unknown: '#64748B',
}

export const CHART_COLORS = [
  '#10B981',
  '#06B6D4',
  '#0EA5E9',
  '#F59E0B',
  '#8B5CF6',
  '#84CC16',
  '#EAB308',
  '#F43F5E',
  '#D946EF',
  '#64748B',
]
