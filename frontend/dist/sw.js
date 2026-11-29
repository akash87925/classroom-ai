// Classroom AI Progressive Web App Service Worker - v2
const CACHE_NAME = 'classroom-ai-v2'
const STATIC_ASSETS = [
  '/manifest.webmanifest',
  '/favicon.svg',
  '/icon-192.png',
  '/icon-512.png',
  '/apple-touch-icon.png',
  '/maskable-icon-512.png',
]

// Install event: pre-cache static assets and skip waiting immediately
self.addEventListener('install', (event) => {
  self.skipWaiting()
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => {
      return cache.addAll(STATIC_ASSETS).catch((err) => {
        console.warn('PWA assets pre-cache note:', err)
      })
    }),
  )
})

// Activate event: clean up all outdated caches and claim clients immediately
self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) => {
      return Promise.all(
        keys.filter((key) => key !== CACHE_NAME).map((key) => caches.delete(key)),
      )
    }),
  )
  self.clients.claim()
})

// Fetch event: Network-first for HTML / navigation / API; Cache-first for fingerprinted assets
self.addEventListener('fetch', (event) => {
  const url = new URL(event.request.url)

  // Skip non-GET requests and API calls (go directly to network)
  if (event.request.method !== 'GET' || url.pathname.startsWith('/api')) {
    return
  }

  // Network-first for HTML pages & navigation so users always get the latest deployed version
  if (event.request.mode === 'navigate' || url.pathname === '/' || url.pathname.endsWith('.html')) {
    event.respondWith(
      fetch(event.request)
        .then((networkResponse) => {
          if (networkResponse && networkResponse.status === 200) {
            const copy = networkResponse.clone()
            caches.open(CACHE_NAME).then((cache) => cache.put(event.request, copy))
          }
          return networkResponse
        })
        .catch(() => caches.match(event.request)),
    )
    return
  }

  // Cache-first with network fallback for static fingerprinted assets (/assets/*)
  event.respondWith(
    caches.match(event.request).then((cachedResponse) => {
      if (cachedResponse) {
        return cachedResponse
      }
      return fetch(event.request).then((networkResponse) => {
        if (!networkResponse || networkResponse.status !== 200 || networkResponse.type !== 'basic') {
          return networkResponse
        }
        const copy = networkResponse.clone()
        caches.open(CACHE_NAME).then((cache) => cache.put(event.request, copy))
        return networkResponse
      })
    }),
  )
})
