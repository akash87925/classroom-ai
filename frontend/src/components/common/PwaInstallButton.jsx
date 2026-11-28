import { useState, useEffect } from 'react'
import { Download, Smartphone, Check } from 'lucide-react'

export default function PwaInstallButton({ className = '' }) {
  const [deferredPrompt, setDeferredPrompt] = useState(null)
  const [isInstalled, setIsInstalled] = useState(false)
  const [isIOS, setIsIOS] = useState(false)
  const [showIosGuide, setShowIosGuide] = useState(false)

  useEffect(() => {
    // Check if already in standalone PWA mode
    if (
      window.matchMedia('(display-mode: standalone)').matches ||
      window.navigator.standalone === true
    ) {
      setIsInstalled(true)
      return
    }

    // Check if running on iOS Safari
    const userAgent = window.navigator.userAgent.toLowerCase()
    const isAppleDevice = /iphone|ipad|ipod/.test(userAgent)
    if (isAppleDevice && !window.MSStream) {
      setIsIOS(true)
    }

    // Capture standard PWA install prompt event
    const handler = (e) => {
      e.preventDefault()
      setDeferredPrompt(e)
    }
    window.addEventListener('beforeinstallprompt', handler)

    const appInstalledHandler = () => {
      setIsInstalled(true)
      setDeferredPrompt(null)
    }
    window.addEventListener('appinstalled', appInstalledHandler)

    return () => {
      window.removeEventListener('beforeinstallprompt', handler)
      window.removeEventListener('appinstalled', appInstalledHandler)
    }
  }, [])

  const handleInstallClick = async () => {
    if (isIOS) {
      setShowIosGuide(!showIosGuide)
      return
    }
    if (!deferredPrompt) return

    deferredPrompt.prompt()
    const { outcome } = await deferredPrompt.userChoice
    if (outcome === 'accepted') {
      setIsInstalled(true)
    }
    setDeferredPrompt(null)
  }

  if (isInstalled) {
    return (
      <div className={`flex items-center gap-1.5 text-xs text-emerald font-medium ${className}`}>
        <Check className="h-4 w-4" />
        <span>Installed</span>
      </div>
    )
  }

  // Show if prompt is ready or if on iOS
  if (!deferredPrompt && !isIOS) {
    return null
  }

  return (
    <div className="relative inline-block">
      <button
        onClick={handleInstallClick}
        className={`inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-emerald/20 to-primary/20 px-3.5 py-1.5 text-xs font-semibold text-emerald hover:text-light border border-emerald/30 shadow-glow-sm transition-all duration-200 active:scale-95 ${className}`}
        title="Install Classroom AI as a native desktop or mobile app"
      >
        <Download className="h-3.5 w-3.5" />
        <span>Install App</span>
      </button>

      {showIosGuide && (
        <div className="absolute right-0 top-full mt-2 w-64 rounded-xl border border-line bg-surface p-3.5 text-xs text-ink shadow-2xl z-50 animate-fadeIn">
          <p className="font-semibold text-light mb-1">Install on iPhone / iPad:</p>
          <ol className="list-decimal pl-4 space-y-1 text-muted">
            <li>Tap the <span className="text-light font-medium">Share button</span> (square with arrow) at the bottom.</li>
            <li>Scroll down and tap <span className="text-light font-medium">&apos;Add to Home Screen&apos;</span>.</li>
            <li>Tap <span className="text-light font-medium">Add</span> in the top right.</li>
          </ol>
        </div>
      )}
    </div>
  )
}
