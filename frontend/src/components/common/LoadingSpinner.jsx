import { Loader2 } from 'lucide-react'

export default function LoadingSpinner({ label = 'Loading…', size = 'md', className = '' }) {
  const sizes = { sm: 'h-4 w-4', md: 'h-7 w-7', lg: 'h-10 w-10' }
  return (
    <div className={`flex flex-col items-center justify-center gap-3 ${className}`}>
      <Loader2 className={`${sizes[size]} animate-spin text-emerald`} />
      {label && <p className="text-sm text-muted">{label}</p>}
    </div>
  )
}

export function PageLoader({ label = 'Loading…' }) {
  return (
    <div className="flex min-h-[60vh] items-center justify-center">
      <LoadingSpinner label={label} size="lg" />
    </div>
  )
}
