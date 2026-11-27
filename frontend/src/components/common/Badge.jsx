const TONES = {
  green: 'border-emerald/35 bg-emerald/12 text-light',
  amber: 'border-amber-400/35 bg-amber-400/12 text-amber-300',
  red: 'border-red-500/35 bg-red-500/12 text-red-300',
  slate: 'border-line bg-surface text-muted',
  cyan: 'border-cyan-400/35 bg-cyan-400/12 text-cyan-300',
}

export default function Badge({ children, tone = 'green', pulse = false, className = '', icon: Icon }) {
  return (
    <span className={`badge ${TONES[tone] || TONES.green} ${className}`}>
      {pulse && (
        <span className="relative flex h-1.5 w-1.5">
          <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-current opacity-75" />
          <span className="relative inline-flex h-1.5 w-1.5 rounded-full bg-current" />
        </span>
      )}
      {Icon && <Icon className="h-3.5 w-3.5" />}
      {children}
    </span>
  )
}
