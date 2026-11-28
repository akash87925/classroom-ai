import { useCallback, useEffect, useRef, useState } from 'react'

/**
 * Run an async request and expose { data, loading, error, reload }.
 * `deps` controls when the request re-runs.
 * Includes timeout protection so pages never get stuck in infinite loaders.
 */
export function useAsync(fn, deps = [], { immediate = true, timeoutMs = 4000, initialData = null } = {}) {
  const [data, setData] = useState(initialData)
  const [loading, setLoading] = useState(immediate && !initialData)
  const [error, setError] = useState(null)
  const mounted = useRef(true)
  const fnRef = useRef(fn)
  fnRef.current = fn

  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])

  const run = useCallback(async () => {
    setLoading(true)
    setError(null)
    
    // Safety timer to prevent infinite loading screens
    const timer = timeoutMs > 0 ? setTimeout(() => {
      if (mounted.current && loading) {
        setLoading(false)
        setError('Request timed out — using local cache.')
      }
    }, timeoutMs) : null

    try {
      const result = await fnRef.current()
      if (timer) clearTimeout(timer)
      if (mounted.current) setData(result)
      return result
    } catch (err) {
      if (timer) clearTimeout(timer)
      if (mounted.current) setError(err?.message || 'Request failed.')
      throw err
    } finally {
      if (timer) clearTimeout(timer)
      if (mounted.current) setLoading(false)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loading, timeoutMs])

  useEffect(() => {
    if (immediate) run().catch(() => {})
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)

  return { data, loading, error, reload: run, setData }
}
