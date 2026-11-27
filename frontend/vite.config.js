import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// React + Vite configuration.
// The dev server proxies `/api` to the FastAPI backend so local development
// works without CORS friction.
export default defineConfig({
  plugins: [react()],
  server: {
    // Bind to 0.0.0.0 so phones/tablets on the same Wi-Fi can open the dev
    // server at http://<your-computer-ip>:5173 during mobile testing.
    host: true,
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
  preview: {
    // Same bind + proxy for `npm run preview` (the built app), so testing the
    // production bundle on a phone reaches the backend the same way.
    host: true,
    port: 4173,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: false,
  },
})
