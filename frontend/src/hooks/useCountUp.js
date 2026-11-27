import { useEffect, useRef, useState } from 'react'

/**
 * Animate a number from 0 to `target` when it becomes visible.
 */
export function useCountUp(target = 0, duration = 1400) {
  const [value, setValue] = useState(0)
  const ref = useRef(null)
  const started = useRef(false)

  useEffect(() => {
    const node = ref.current
    const numeric = Number(target) || 0

    const run = () => {
      if (started.current) return
      started.current = true
      const start = performance.now()
      const step = (now) => {
        const progress = Math.min((now - start) / duration, 1)
        // easeOutCubic
        const eased = 1 - Math.pow(1 - progress, 3)
        setValue(numeric * eased)
        if (progress < 1) requestAnimationFrame(step)
        else setValue(numeric)
      }
      requestAnimationFrame(step)
    }

    if (!node || typeof IntersectionObserver === 'undefined') {
      run()
      return
    }

    const observer = new IntersectionObserver(
      (entries) => entries.forEach((entry) => entry.isIntersecting && run()),
      { threshold: 0.25 },
    )
    observer.observe(node)
    return () => observer.disconnect()
  }, [target, duration])

  return { value, ref }
}
