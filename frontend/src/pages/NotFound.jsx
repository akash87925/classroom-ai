import { Link } from 'react-router-dom'
import { motion } from 'framer-motion'
import { Home as HomeIcon } from 'lucide-react'
import Button from '../components/common/Button.jsx'

export default function NotFound() {
  return (
    <div className="flex min-h-screen flex-col items-center justify-center bg-base px-6 text-center">
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.4 }}
      >
        <p className="font-display text-7xl font-800 text-gradient sm:text-9xl">404</p>
        <h1 className="mt-4 text-2xl font-bold text-ink">Page not found</h1>
        <p className="mx-auto mt-2 max-w-sm text-sm text-muted">
          The page you are looking for does not exist or has been moved.
        </p>
        <div className="mt-8 flex flex-col items-center justify-center gap-3 sm:flex-row">
          <Link to="/">
            <Button variant="primary" icon={HomeIcon}>
              Back to Home
            </Button>
          </Link>
          <Link to="/dashboard">
            <Button variant="secondary">Open Dashboard</Button>
          </Link>
        </div>
      </motion.div>
    </div>
  )
}
