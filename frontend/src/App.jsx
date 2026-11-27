import { Suspense } from 'react'
import AppRoutes from './routes/AppRoutes.jsx'
import LoadingSpinner from './components/common/LoadingSpinner.jsx'

export default function App() {
  return (
    <Suspense
      fallback={
        <div className="flex min-h-screen items-center justify-center bg-base">
          <LoadingSpinner label="Loading Classroom AI…" />
        </div>
      }
    >
      <AppRoutes />
    </Suspense>
  )
}
