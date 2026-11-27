import { lazy } from 'react'
import { Navigate, Route, Routes } from 'react-router-dom'
import DashboardLayout from '../components/layout/DashboardLayout.jsx'
import ProtectedRoute from '../components/layout/ProtectedRoute.jsx'

// Public
const Home = lazy(() => import('../pages/Home.jsx'))
const Login = lazy(() => import('../pages/Login.jsx'))
const Register = lazy(() => import('../pages/Register.jsx'))
const ForgotPassword = lazy(() => import('../pages/ForgotPassword.jsx'))
const NotFound = lazy(() => import('../pages/NotFound.jsx'))

// Protected
const Dashboard = lazy(() => import('../pages/Dashboard.jsx'))
const LiveCamera = lazy(() => import('../pages/LiveCamera.jsx'))
const VideoReview = lazy(() => import('../pages/VideoReview.jsx'))
const Analytics = lazy(() => import('../pages/Analytics.jsx'))
const History = lazy(() => import('../pages/History.jsx'))
const ModelEvaluation = lazy(() => import('../pages/ModelEvaluation.jsx'))
const Settings = lazy(() => import('../pages/Settings.jsx'))
const Profile = lazy(() => import('../pages/Profile.jsx'))
const AdminDashboard = lazy(() => import('../pages/AdminDashboard.jsx'))

export default function AppRoutes() {
  return (
    <Routes>
      <Route path="/" element={<Home />} />
      <Route path="/login" element={<Login />} />
      <Route path="/register" element={<Register />} />
      <Route path="/forgot-password" element={<ForgotPassword />} />

      <Route
        path="/dashboard"
        element={
          <ProtectedRoute>
            <DashboardLayout />
          </ProtectedRoute>
        }
      >
        <Route index element={<Dashboard />} />
        <Route path="live" element={<LiveCamera />} />
        <Route path="video" element={<VideoReview />} />
        <Route path="analytics" element={<Analytics />} />
        <Route path="history" element={<History />} />
        <Route path="model" element={<ModelEvaluation />} />
        <Route path="settings" element={<Settings />} />
        <Route path="profile" element={<Profile />} />
        <Route
          path="admin"
          element={
            <ProtectedRoute roles={['admin']}>
              <AdminDashboard />
            </ProtectedRoute>
          }
        />
      </Route>

      <Route path="/app" element={<Navigate to="/dashboard" replace />} />
      <Route path="*" element={<NotFound />} />
    </Routes>
  )
}
