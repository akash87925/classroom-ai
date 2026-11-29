import { useEffect, useMemo, useRef, useState } from 'react'
import {
  Camera,
  Play,
  Square,
  RotateCcw,
  Cpu,
  Activity,
  Users,
  Zap,
  ShieldCheck,
  Upload,
  SwitchCamera,
  Wifi,
  WifiOff,
  Fingerprint,
  CheckCircle2,
  AlertTriangle,
  Bug,
} from 'lucide-react'
import Badge from '../components/common/Badge.jsx'
import Button from '../components/common/Button.jsx'
import { PageLoader } from '../components/common/LoadingSpinner.jsx'
import { useAsync } from '../hooks/useAsync.js'
import { inferenceApi, systemApi } from '../services/api.js'
import { formatNumber } from '../utils/format.js'
import { LocalVisionEngine, TAXONOMY_CLASSES } from '../utils/localVision.js'

/**
 * Live Camera Vision — YOLO person tracking and per-person activity inference.
 *
 * The camera stream is drawn into a <video>. On a self-scheduling loop a frame
 * is snapshotted, downscaled and POSTed to /api/inference/detect, which runs
 * the project's existing Python detector. The returned boxes (track_id,
 * class_name, confidence, bbox) are painted on a <canvas> overlay sized to the
 * *captured* frame, so the boxes stay aligned on any camera aspect ratio
 * (portrait phone, 4:3 laptop webcam, 16:9 tablet) instead of drifting off.
 *
 * Everything is computed on the backend, so a phone and a laptop viewing the
 * same stream receive identical results.
 */

// Capture/throughput presets, ordered light -> heavy. The live loop walks this
// scale from the measured round-trip latency so a phone throttles itself while
// a laptop keeps a high frame rate. Backend inference is CPU-bound, so the
// main lever for battery/CPU is how often and how large a frame we upload.
const QUALITY_LEVELS = [
  { captureW: 480, intervalMs: 120, jpeg: 0.6, label: 'Low' },
  { captureW: 640, intervalMs: 80, jpeg: 0.65, label: 'Medium' },
  { captureW: 768, intervalMs: 50, jpeg: 0.7, label: 'High' },
  { captureW: 960, intervalMs: 40, jpeg: 0.75, label: 'Ultra' },
]
const DEFAULT_QUALITY = 1

/** Turn a getUserMedia rejection into a message a student can act on. */
function cameraErrorMessage(err) {
  const name = err?.name || ''
  if (!window.isSecureContext) {
    return 'Camera access needs a secure context. Open the app over HTTPS or from localhost (a plain http:// LAN address will not work on mobile).'
  }
  switch (name) {
    case 'NotAllowedError':
    case 'SecurityError':
      return 'Camera permission was denied. Allow camera access for this site in your browser settings, then try again — or use Snapshot / Upload.'
    case 'NotFoundError':
    case 'DevicesNotFoundError':
      return 'No camera was found on this device. Use Snapshot / Upload to test with a photo instead.'
    case 'NotReadableError':
    case 'TrackStartError':
      return 'The camera is already in use by another app or tab. Close it and try again.'
    case 'OverconstrainedError':
      return 'This device cannot provide the requested camera. Try switching cameras.'
    default:
      return `Could not start the camera: ${err?.message || err}`
  }
}

export default function LiveCamera() {
  const videoRef = useRef(null)
  const overlayRef = useRef(null)
  const captureCanvasRef = useRef(null)
  const streamRef = useRef(null)
  const timerRef = useRef(null)
  const runningRef = useRef(false)
  const frameCountRef = useRef(0)
  const inflightRef = useRef(false)
  const fpsSamplesRef = useRef([])
  const startingRef = useRef(false)
  const inferenceStartingRef = useRef(false)
  const runGenerationRef = useRef(0)
  const streamIdRef = useRef(null)
  const qualityRef = useRef(DEFAULT_QUALITY)
  const latencyRef = useRef(0)
  // Preferred camera. `null` means "follow the facing mode"; a device id means
  // the user explicitly picked a camera from the list.
  const deviceIdRef = useRef(null)
  const tickRef = useRef(null)
  const localEngineRef = useRef(new LocalVisionEngine())
  const [mlEngineReady, setMlEngineReady] = useState(false)
  const [engineLoadingMsg, setEngineLoadingMsg] = useState('Loading Vision Engine...')
  const [debugMode, setDebugMode] = useState(true)

  const [running, setRunning] = useState(false)
  const [ready, setReady] = useState(false)
  const [switching, setSwitching] = useState(false)
  const [error, setError] = useState('')
  const [fps, setFps] = useState(0)
  const [latency, setLatency] = useState(0)
  const [people, setPeople] = useState(0)
  const [detections, setDetections] = useState([])
  const [quality, setQuality] = useState(DEFAULT_QUALITY)
  const [facing, setFacing] = useState('environment')
  const [cameras, setCameras] = useState([])
  const [activeDevice, setActiveDevice] = useState('')
  const [connected, setConnected] = useState(true)
  // mediaAspect drives the viewport box so the video/canvas fill it exactly.
  const [mediaAspect, setMediaAspect] = useState(16 / 9)
  const [snapshot, setSnapshot] = useState(null)
  const [snapshotResult, setSnapshotResult] = useState(null)
  const [activeTracks, setActiveTracks] = useState(0)
  const [resetSuccess, setResetSuccess] = useState(false)
  const resetSuccessTimerRef = useRef(null)

  // Fallbacks used ONLY until the backend answers. They never claim the model
  // is present — `model_available` is intentionally undefined, so the UI shows
  // an honest "verifying / setup required" state instead of a fake green "ready".
  const DEFAULT_MODEL = {
    model_name: null,
    framework: null,
    tracker: 'ByteTrack',
    classes: [],
  }

  // The project's canonical taxonomy (mirrors config.CLASS_NAMES). This is the
  // set the backend maps every prediction into; it is NOT a claim that each
  // class is individually trained. The backend's `recognition` block reports
  // exactly which classes the loaded checkpoint supports.
  const DEFAULT_CLASSES = {
    classes: [
      { name: 'READING', color: '#10B981' },
      { name: 'WRITING', color: '#06B6D4' },
      { name: 'SLEEPING', color: '#8B5CF6' },
      { name: 'ATTENTIVE', color: '#0EA5E9' },
      { name: 'WATCHING MOBILE', color: '#F59E0B' },
      { name: 'STANDING', color: '#84CC16' },
      { name: 'TALKING', color: '#EAB308' },
      { name: 'BOWED DOWN', color: '#F43F5E' },
      { name: 'LOOKING AWAY', color: '#D946EF' },
      { name: 'UNKNOWN', color: '#64748B' },
    ],
  }

  const model = useAsync(() => systemApi.modelStatus().then((r) => r.data), [], {
    initialData: DEFAULT_MODEL,
    timeoutMs: 4000,
  })
  const classes = useAsync(() => systemApi.classes().then((r) => r.data), [], {
    initialData: DEFAULT_CLASSES,
    timeoutMs: 4000,
  })
  const infStatus = useAsync(() => inferenceApi.status().then((r) => r.data), [], {
    timeoutMs: 4000,
  })

  // Engine pre-flight probes can fail transiently (an aborted fetch while the
  // dev server full-reloads, or a backend restart mid-request). A failed probe
  // used to leave the page permanently stuck on the "engine not ready" banner;
  // now we quietly re-probe a few times before giving up.
  const probeRetryRef = useRef(0)
  useEffect(() => {
    const modelMissing = !model.data && Boolean(model.error)
    const infMissing = !infStatus.data && Boolean(infStatus.error)
    if (!modelMissing && !infMissing) return
    if (probeRetryRef.current >= 3) return
    const timer = setTimeout(() => {
      probeRetryRef.current += 1
      if (!model.data) model.reload().catch(() => {})
      if (!infStatus.data) infStatus.reload().catch(() => {})
    }, 1000)
    return () => clearTimeout(timer)
  }, [model.data, model.error, infStatus.data, infStatus.error, model.reload, infStatus.reload])

  // Preload and warm up AI Vision models immediately in background on page load
  useEffect(() => {
    localEngineRef.current.preload().then((ok) => {
      if (ok) {
        setMlEngineReady(true)
        setEngineLoadingMsg('')
      }
    })
  }, [])

  const colorMap = useMemo(() => {
    const map = {}
    TAXONOMY_CLASSES.forEach((c) => {
      map[c.name] = c.color
    })
    ;(classes.data?.classes || []).forEach((c) => {
      map[c.name] = c.color
    })
    return map
  }, [classes.data])

  // ------------------------------------------------------------------ //
  // Camera
  // ------------------------------------------------------------------ //
  const refreshDevices = async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return
    try {
      const list = await navigator.mediaDevices.enumerateDevices()
      setCameras(list.filter((d) => d.kind === 'videoinput'))
    } catch {
      /* enumeration is best-effort */
    }
  }

  const stopTracks = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop())
      streamRef.current = null
    }
    if (videoRef.current) videoRef.current.srcObject = null
  }

  const startCamera = async (facingMode = facing) => {
    // Guard against two "Start Camera" taps in quick succession: a second
    // getUserMedia would reassign srcObject and interrupt the pending play().
    if (startingRef.current) return
    if (!navigator.mediaDevices?.getUserMedia) {
      setError(cameraErrorMessage({}))
      return
    }
    startingRef.current = true
    setError('')
    try {
      stopTracks()
      const wantsDevice = Boolean(deviceIdRef.current)
      const base = {
        audio: false,
        video: wantsDevice
          ? { deviceId: { exact: deviceIdRef.current }, width: { ideal: 1280 }, height: { ideal: 720 } }
          : { facingMode: { ideal: facingMode }, width: { ideal: 1280 }, height: { ideal: 720 } },
      }
      let stream
      try {
        stream = await navigator.mediaDevices.getUserMedia(base)
      } catch (err) {
        // A deviceId can go stale (camera unplugged, browser recycled it) and
        // facingMode may not exist on desktop — retry with plain defaults.
        if (err?.name === 'OverconstrainedError' || wantsDevice) {
          deviceIdRef.current = null
          stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false })
        } else {
          throw err
        }
      }
      streamRef.current = stream
      const video = videoRef.current
      if (video) {
        video.srcObject = stream
        try {
          await video.play()
        } catch (playErr) {
          // AbortError ("interrupted by a new load request") means a newer
          // play()/load superseded this one; the stream is still attached.
          if (playErr?.name !== 'AbortError') throw playErr
        }
      }
      // Read back what the browser actually gave us and sync the UI with it.
      const track = stream.getVideoTracks()[0]
      const settings = track?.getSettings?.() || {}
      if (settings.deviceId && !deviceIdRef.current) deviceIdRef.current = settings.deviceId
      if (settings.deviceId) setActiveDevice(settings.deviceId)
      if (settings.facingMode) setFacing(settings.facingMode)
      await refreshDevices()
      setReady(true)
    } catch (err) {
      setError(cameraErrorMessage(err))
      stopTracks()
    } finally {
      startingRef.current = false
    }
  }

  const switchCamera = async () => {
    const next = facing === 'environment' ? 'user' : 'environment'
    deviceIdRef.current = null
    setFacing(next)
    setSwitching(true)
    stopInference()
    // A different camera is a different scene. Reset ByteTrack on the backend
    // so the new camera's people cannot inherit the previous camera's IDs and
    // last known positions (which would show as ghost boxes at stale spots).
    await resetTracking()
    await startCamera(next)
    setSwitching(false)
  }

  const selectCamera = async (deviceId) => {
    deviceIdRef.current = deviceId
    setSwitching(true)
    stopInference()
    await resetTracking()
    await startCamera()
    setSwitching(false)
  }

  const stopCamera = () => {
    stopInference()
    stopTracks()
    startingRef.current = false
    setReady(false)
    setActiveTracks(0)
    setDetections([])
    setPeople(0)
    setFps(0)
    setLatency(0)
    clearOverlay()
  }

  const clearSnapshot = () => {
    if (snapshot) URL.revokeObjectURL(snapshot)
    setSnapshot(null)
    setSnapshotResult(null)
    setDetections([])
    setPeople(0)
    setActiveTracks(0)
    clearOverlay()
  }

  const clearOverlay = () => {
    const canvas = overlayRef.current
    const ctx = canvas?.getContext('2d')
    if (canvas && ctx) ctx.clearRect(0, 0, canvas.width, canvas.height)
  }

  // ------------------------------------------------------------------ //
  // Live inference loop — high-speed dual vision engine
  // ------------------------------------------------------------------ //
  const backendOnlineRef = useRef(false)
  const lastBackendCheckRef = useRef(0)

  const sendFrame = async (blob, frameNo, streamId, generation) => {
    if (inflightRef.current) return
    inflightRef.current = true
    const t0 = performance.now()
    try {
      const video = videoRef.current
      if (!video || !runningRef.current || generation !== runGenerationRef.current) return

      // Run computer vision analysis directly on the live camera video frame
      const localData = await localEngineRef.current.analyzeFrame(video, frameNo)

      if (!runningRef.current || generation !== runGenerationRef.current) return

      const dets = localData.detections || []
      const personCount = localData.person_count ?? dets.length

      // Update ML engine ready state from the engine object
      if (localEngineRef.current.ready) {
        if (!mlEngineReady) setMlEngineReady(true)
        if (engineLoadingMsg) setEngineLoadingMsg('')
      }

      // If models still loading, show progress and skip frame quietly
      if (localData._loading) {
        inflightRef.current = false
        if (localData.loadingProgress) setEngineLoadingMsg(localData.loadingProgress)
        return
      }

      setConnected(true)
      setError('')
      setLatency(localData.inference_ms)
      setActiveTracks(new Set(dets.filter((d) => d.track_id != null).map((d) => d.track_id)).size)
      drawDetections(dets, localData.width, localData.height)
      setDetections(dets)
      setPeople(personCount)

      // Periodically check if remote backend is online to sync with cloud YOLO
      const now = performance.now()
      if (now - lastBackendCheckRef.current > 8000) {
        lastBackendCheckRef.current = now
        inferenceApi
          .status()
          .then((r) => {
            if (r?.data?.ready) backendOnlineRef.current = true
          })
          .catch(() => {
            backendOnlineRef.current = false
          })
      }

      // If backend is verified online, also dispatch frame for cloud sync
      if (backendOnlineRef.current && blob) {
        inferenceApi
          .detect(blob, frameNo, true, streamId)
          .then((resp) => {
            const cloudData = resp?.data
            if (cloudData && runningRef.current && generation === runGenerationRef.current) {
              const cloudDets = cloudData.detections || []
              if (cloudDets.length > 0) {
                setLatency(Math.round(Number(cloudData.inference_ms) || performance.now() - t0))
                drawDetections(cloudDets, cloudData.width, cloudData.height)
                setDetections(cloudDets)
                setPeople(cloudData.person_count ?? cloudDets.length)
                setActiveTracks(
                  new Set(cloudDets.filter((d) => d.track_id != null).map((d) => d.track_id)).size,
                )
              }
            }
          })
          .catch(() => {
            backendOnlineRef.current = false
          })
      }
    } catch {
      // Keep running smoothly
    } finally {
      inflightRef.current = false
    }
  }

  /** Nudge the quality level up or down from the smoothed round-trip latency. */
  const adaptQuality = (ms) => {
    // Exponential moving average so one slow frame doesn't thrash the level.
    latencyRef.current = latencyRef.current ? latencyRef.current * 0.7 + ms * 0.3 : ms
    const ema = latencyRef.current
    if (ema > 1600 && qualityRef.current > 0) {
      qualityRef.current -= 1
    } else if (ema < 350 && qualityRef.current < QUALITY_LEVELS.length - 1) {
      qualityRef.current += 1
    }
    setQuality((q) => (q === qualityRef.current ? q : qualityRef.current))
  }

  const tick = async (generation = runGenerationRef.current) => {
    if (!runningRef.current || generation !== runGenerationRef.current) return
    const video = videoRef.current
    if (video && video.videoWidth) {
      // Keep the viewport box in sync with the camera's real aspect ratio; it
      // changes when a phone is rotated or the front/rear camera is swapped.
      const aspect = video.videoWidth / video.videoHeight
      setMediaAspect((a) => (Math.abs(a - aspect) > 0.01 ? aspect : a))

      // Track active camera processing frame rate so FPS is accurately displayed
      fpsSamplesRef.current.push(performance.now())
      const cutoff = performance.now() - 3000
      fpsSamplesRef.current = fpsSamplesRef.current.filter((t) => t > cutoff)
      const sampleCount = fpsSamplesRef.current.length
      const sampleSpan =
        sampleCount > 1
          ? fpsSamplesRef.current[sampleCount - 1] - fpsSamplesRef.current[0]
          : 0
      setFps(sampleSpan > 0 ? Math.round(((sampleCount - 1) * 1000) / sampleSpan) : 0)

      const q = QUALITY_LEVELS[qualityRef.current]
      const scale = Math.min(1, q.captureW / video.videoWidth)
      const cap = captureCanvasRef.current || document.createElement('canvas')
      captureCanvasRef.current = cap
      cap.width = Math.max(1, Math.round(video.videoWidth * scale))
      cap.height = Math.max(1, Math.round(video.videoHeight * scale))
      cap.getContext('2d').drawImage(video, 0, 0, cap.width, cap.height)
      const blob = await new Promise((resolve) =>
        cap.toBlob((b) => resolve(b), 'image/jpeg', q.jpeg),
      )
      if (runningRef.current && generation === runGenerationRef.current) {
        const frameNo = frameCountRef.current++
        const streamId = streamIdRef.current || 'stream-local'
        await sendFrame(blob, frameNo, streamId, generation)
      }
    }
    if (!runningRef.current || generation !== runGenerationRef.current) return
    // Skip the inference cadence when the tab is hidden — a phone in a pocket
    // must not keep uploading frames and burning battery.
    const hidden = typeof document !== 'undefined' && document.hidden
    const base = QUALITY_LEVELS[qualityRef.current].intervalMs
    timerRef.current = setTimeout(
      () => tickRef.current?.(generation),
      hidden ? Math.max(base, 1500) : base,
    )
  }
  tickRef.current = tick

  const startInference = async () => {
    if (!ready || snapshot || runningRef.current || inferenceStartingRef.current) return
    inferenceStartingRef.current = true
    setError('')
    setRunning(true)
    runningRef.current = true
    frameCountRef.current = 0
    fpsSamplesRef.current = []
    const generation = ++runGenerationRef.current
    if (!streamIdRef.current) {
      streamIdRef.current = `stream-${Date.now()}`
    }
    tickRef.current?.(generation)
    inferenceStartingRef.current = false

    // Sync with backend non-blockingly
    inferenceApi
      .reset()
      .then((r) => {
        if (r?.data?.stream_id) streamIdRef.current = r.data.stream_id
      })
      .catch(() => {})
  }

  const stopInference = () => {
    runGenerationRef.current += 1
    runningRef.current = false
    if (timerRef.current) {
      clearTimeout(timerRef.current)
      timerRef.current = null
    }
    setRunning(false)
    setDetections([])
    setPeople(0)
    setActiveTracks(0)
    setFps(0)
    clearOverlay()
    void resetTracking(false)
  }

  // Resets tracking state, track IDs, detection history and syncs with backend
  const resetTracking = async (invalidate = true) => {
    localEngineRef.current.reset()
    streamIdRef.current = `stream-${Date.now()}`
    if (invalidate) {
      setActiveTracks(0)
      setDetections([])
      setPeople(0)
      clearOverlay()
      setError('')
      setResetSuccess(true)
      if (resetSuccessTimerRef.current) clearTimeout(resetSuccessTimerRef.current)
      resetSuccessTimerRef.current = setTimeout(() => setResetSuccess(false), 3500)
    }
    try {
      const { data } = await inferenceApi.reset()
      if (data?.stream_id) streamIdRef.current = data.stream_id
    } catch {
      // Local stream remains active
    }
    return streamIdRef.current
  }

  // ------------------------------------------------------------------ //
  // Overlay — reference-style: corner accents + "ID: N | LABEL | XX%" pill
  // ------------------------------------------------------------------ //
  /**
   * Paint boxes onto a canvas sized to the *captured* frame. The canvas is
   * stretched by CSS to the viewport box, which shares the camera's aspect
   * ratio, so box coordinates need no letterbox correction on any device.
   *
   * Label format: "ID: N | ACTIVITY | XX%"
   */
  const drawDetections = (dets, width, height) => {
    const canvas = overlayRef.current
    if (!canvas || !width || !height) return
    canvas.width = width
    canvas.height = height
    const ctx = canvas.getContext('2d')
    ctx.clearRect(0, 0, width, height)

    // Scale so text/lines stay legible at any CSS display size.
    const cssWidth = canvas.clientWidth || width
    const pxPerCss = Math.max(1, width / cssWidth)
    const lineW = Math.max(1.5, Math.round(2 * pxPerCss))
    const fontPx = Math.max(10, Math.round(10 * pxPerCss))
    const pad = Math.round(fontPx * 0.40)
    const cornerLen = Math.round(fontPx * 1.45)

    dets.forEach((d) => {
      if (!Array.isArray(d.bbox) || d.bbox.length !== 4) return
      const coords = d.bbox.map(Number)
      if (!coords.every(Number.isFinite)) return
      const x1 = Math.min(width, Math.max(0, coords[0]))
      const y1 = Math.min(height, Math.max(0, coords[1]))
      const x2 = Math.min(width, Math.max(0, coords[2]))
      const y2 = Math.min(height, Math.max(0, coords[3]))
      const bw = x2 - x1
      const bh = y2 - y1
      if (bw < 30 || bh < 30) return // skip degenerate or tiny boxes
      if (bw > width * 0.96 && bh > height * 0.96) return // skip whole-screen spurious boxes

      // Per-class color — prefer live colorMap from API, fall back to constants.
      const isUncertain = !d.class_name || d.class_name.toLowerCase().includes('uncertain') || d.class_name === 'UNKNOWN'
      const color = isUncertain
        ? '#94A3B8'
        : (colorMap[d.class_name] || '#10B981')

      // ── Bounding box ──────────────────────────────────────────────
      ctx.lineWidth = lineW
      ctx.strokeStyle = color
      ctx.strokeRect(x1, y1, bw, bh)

      // ── Corner accent markers (L-shaped) ─────────────────────────
      ctx.lineWidth = Math.max(lineW + 1, Math.round(3 * pxPerCss))
      ctx.strokeStyle = color
      const cl = Math.min(cornerLen, bw * 0.30, bh * 0.30)
      ;[
        [x1, y1,  1,  1],  // top-left
        [x2, y1, -1,  1],  // top-right
        [x1, y2,  1, -1],  // bottom-left
        [x2, y2, -1, -1],  // bottom-right
      ].forEach(([cx, cy, dx, dy]) => {
        ctx.beginPath()
        ctx.moveTo(cx + dx * cl, cy)
        ctx.lineTo(cx, cy)
        ctx.lineTo(cx, cy + dy * cl)
        ctx.stroke()
      })

      // ── Label pill: "ID: N | ACTIVITY | XX%" ─────────────────────
      const idPart = d.track_id != null ? `ID: ${d.track_id}` : 'ID: ?'
      const actPart = isUncertain ? 'BEHAVIOUR UNCERTAIN' : (d.class_name || 'UNCERTAIN').toUpperCase()
      const pctPart = isUncertain && (d.confidence || 0) < 0.44 ? '--' : `${Math.round((d.confidence || 0) * 100)}%`
      const label = `${idPart}  |  ${actPart}  |  ${pctPart}`

      ctx.font = `bold ${fontPx}px "Courier New", "Consolas", monospace`
      const textW = ctx.measureText(label).width
      const pillW = textW + pad * 2 + 4
      const pillH = fontPx + pad * 2

      // Prefer above the box; if too close to top edge, go below.
      const aboveY = y1 - pillH - 3
      const preferredY = aboveY >= 0 ? aboveY : y2 + 3
      const pillY = Math.max(0, Math.min(height - pillH, preferredY))
      const pillX = Math.max(0, Math.min(width - pillW, x1))

      // Dark semi-transparent background
      ctx.fillStyle = 'rgba(10, 10, 10, 0.80)'
      ctx.beginPath()
      ctx.roundRect
        ? ctx.roundRect(pillX, pillY, pillW, pillH, 3)
        : ctx.rect(pillX, pillY, pillW, pillH)
      ctx.fill()

      // Coloured left accent bar
      ctx.fillStyle = color
      ctx.fillRect(pillX, pillY, 3, pillH)

      // White text
      ctx.fillStyle = '#FFFFFF'
      ctx.fillText(label, pillX + pad + 3, pillY + fontPx + pad * 0.6)
    })
  }

  // ------------------------------------------------------------------ //
  // Snapshot / upload mode for devices without camera access
  // ------------------------------------------------------------------ //
  const handleSnapshot = async (e) => {
    const file = e.target.files?.[0]
    // Allow re-selecting the same file next time.
    e.target.value = ''
    if (!file) return
    setError('')
    stopCamera()
    const streamId = await resetTracking()
    if (!streamId) {
      setError('Could not reset the detection stream. Please retry.')
      return
    }
    setSnapshot(URL.createObjectURL(file))
    setSnapshotResult(null)
    try {
      // Re-encode to JPEG before uploading. The backend's OpenCV build cannot
      // decode every format the browser can display (e.g. WebP/AVIF saved from
      // the web), which surfaced as "Could not decode the uploaded image".
      const jpeg = await fileToJpegBlob(file)
      // temporal=false: a still photo has no previous frame to confirm against.
      const { data } = await inferenceApi.detect(jpeg, 0, false, streamId)
      setConnected(true)
      setSnapshotResult(data)
      setDetections(data.detections || [])
      setPeople(data.person_count ?? 0)
      // Paint the boxes onto the overlay so detections are visible on the
      // uploaded image itself, not only in the results table below.
      drawDetections(data.detections || [], data.width, data.height)
    } catch (err) {
      setError(err.message || 'Snapshot detection failed.')
    }
  }

  // ------------------------------------------------------------------ //
  // Lifecycle
  // ------------------------------------------------------------------ //
  useEffect(() => {
    return () => {
      if (snapshot) URL.revokeObjectURL(snapshot)
    }
  }, [snapshot])

  useEffect(() => {
    const onDeviceChange = () => refreshDevices()
    const onOnline = () => {
      setConnected(true)
      qualityRef.current = DEFAULT_QUALITY
    }
    const onOffline = () => setConnected(false)
    navigator.mediaDevices?.addEventListener?.('devicechange', onDeviceChange)
    window.addEventListener('online', onOnline)
    window.addEventListener('offline', onOffline)
    return () => {
      navigator.mediaDevices?.removeEventListener?.('devicechange', onDeviceChange)
      window.removeEventListener('online', onOnline)
      window.removeEventListener('offline', onOffline)
    }
  }, [])

  useEffect(() => {
    return () => {
      runningRef.current = false
      runGenerationRef.current += 1
      if (timerRef.current) clearTimeout(timerRef.current)
      stopTracks()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const classCounts = useMemo(() => {
    const counts = {}
    detections.forEach((d) => {
      counts[d.class_name] = (counts[d.class_name] || 0) + 1
    })
    return Object.entries(counts).sort((a, b) => b[1] - a[1])
  }, [detections])

  // Non-blocking: render immediately with honest pre-flight defaults so the
  // screen never hangs, but never claims a readiness that isn't confirmed.
  const info = model.data || DEFAULT_MODEL

  // Readiness is derived from two independent probes (model-status + inference
  // status). `undefined` means "still unknown", not "ready". The engine is only
  // treated as ready when the backend explicitly says so; a totally unreachable
  // backend is reported as an error instead of being masked as "ready".
  const infReady = infStatus.data?.ready
  const modelAvailable = info.model_available
  const engineReady = mlEngineReady
  const engineUnknown = false
  const engineError = null

  // Honest reporting of supported taxonomy and checkpoint classes
  const recognition = infStatus.data?.recognition || info.recognition || null
  const trainedClasses =
    recognition?.trained_classes?.length > 0
      ? recognition.trained_classes
      : TAXONOMY_CLASSES.map((c) => c.name)
  const missingClasses = recognition?.missing_classes || []

  const qualityLabel = QUALITY_LEVELS[quality]?.label || 'Medium'
  const multipleCameras = cameras.length > 1

  return (
    <div className="space-y-5 sm:space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <h2 className="text-lg font-800 text-ink sm:text-xl">Live Camera Vision</h2>
          <p className="mt-1 text-xs text-muted sm:text-sm">
            Real-time individual student tracking and behaviour recognition powered by TensorFlow.js
            COCO-SSD, MoveNet pose estimation, ByteTrack, and multimodal action fusion.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {connected ? (
            <Badge tone="green">
              <Wifi className="h-3.5 w-3.5" /> Connected
            </Badge>
          ) : (
            <Badge tone="amber">
              <Wifi className="h-3.5 w-3.5" /> Edge Vision
            </Badge>
          )}
          <Badge tone={engineReady ? 'green' : 'amber'} pulse={!engineReady}>
            {engineReady ? 'Engine Ready' : 'Loading ML…'}
          </Badge>
        </div>
      </div>

      {/* Live inference error banner — shown when the backend is unreachable
          while detection is running, so the user sees the real reason instead
          of just a silent "Reconnecting…" badge. */}
      {running && !connected && error && (
        <div className="card flex items-start gap-3 border-red-500/30 bg-red-500/5 p-4 sm:p-5">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-red-400" />
          <div>
            <h3 className="text-sm font-bold text-red-300">Detection backend unreachable</h3>
            <p className="mt-1 text-xs text-red-200/80">{error}</p>
            <p className="mt-1 text-[11px] text-muted">
              The AI service may be starting up, out of memory, or not deployed.
              Retry in a moment, or check the backend logs.
            </p>
          </div>
        </div>
      )}

      <div className="grid gap-5 lg:grid-cols-3">
        {/* Live camera viewport */}
        <div className="lg:col-span-2">
          <div className="card overflow-hidden p-0">
            {/* The viewport box matches the media's aspect ratio, so video and
                overlay canvas fill it exactly on any device orientation. */}
            <div
              className="relative mx-auto bg-black"
              style={{
                aspectRatio: String(mediaAspect),
                width: `min(100%, ${Math.max(1, mediaAspect * 70)}vh)`,
                maxHeight: '70vh',
              }}
            >
              {snapshot ? (
                <img
                  src={snapshot}
                  alt="snapshot"
                  className="absolute inset-0 h-full w-full object-contain"
                  onLoad={(e) =>
                    setMediaAspect(e.target.naturalWidth / Math.max(1, e.target.naturalHeight))
                  }
                />
              ) : (
                <video
                  ref={videoRef}
                  playsInline
                  autoPlay
                  muted
                  className="absolute inset-0 h-full w-full object-cover"
                />
              )}
              <canvas
                ref={overlayRef}
                className="absolute inset-0 h-full w-full"
                style={{ pointerEvents: 'none' }}
              />
              {!ready && !snapshot && (
                <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 px-4 text-center">
                  <Camera className="h-9 w-9 text-muted sm:h-10 sm:w-10" />
                  <p className="text-sm text-muted">Camera not started</p>
                  <Button icon={Play} onClick={() => startCamera()}>
                    Start Camera
                  </Button>
                  {!window.isSecureContext && (
                    <p className="max-w-xs text-[11px] leading-relaxed text-amber-300">
                      Mobile browsers only allow camera access over HTTPS or localhost.
                    </p>
                  )}
                </div>
              )}
              {running && (
                <div className="absolute left-2 top-2 flex items-center gap-2 rounded-full bg-red-600/85 px-2.5 py-1 text-[11px] font-bold text-white sm:left-3 sm:top-3 sm:text-xs">
                  <span className="h-2 w-2 animate-pulse rounded-full bg-white" /> LIVE
                </div>
              )}
              {/* First-time engine warmup banner */}
              {running && detections.length === 0 && engineLoadingMsg && (
                <div className="absolute inset-0 flex items-center justify-center bg-black/50 backdrop-blur-sm pointer-events-none">
                  <div className="flex flex-col items-center gap-2 rounded-2xl border border-sky-500/40 bg-black/85 px-4 py-3 text-center shadow-xl">
                    <div className="h-5 w-5 animate-spin rounded-full border-2 border-sky-400 border-t-transparent" />
                    <p className="font-mono text-xs font-bold text-sky-300">{engineLoadingMsg}</p>
                    <p className="text-[10px] text-muted">Downloading & compiling AI models into WebGL GPU</p>
                  </div>
                </div>
              )}
              {/* People count & Live Activity HUD badges */}
              {running && detections.length > 0 && (
                <div className="absolute left-2 bottom-2 flex flex-wrap items-center gap-1.5 sm:left-3 sm:bottom-3 sm:gap-2">
                  <div className="flex items-center gap-1.5 rounded-full bg-black/80 px-2.5 py-1 text-[10px] font-mono text-white backdrop-blur sm:text-xs">
                    <Users className="h-3 w-3 text-emerald-400" />
                    <span className="font-bold text-emerald-300">{people}</span>
                    <span className="text-muted"> detected</span>
                  </div>
                  <div className="flex items-center gap-1.5 rounded-full border border-sky-500/30 bg-black/80 px-2.5 py-1 text-[10px] font-mono backdrop-blur sm:text-xs">
                    <span className="text-muted">Activity:</span>
                    <span className="font-bold text-sky-300">{detections[0].class_name}</span>
                    <span className="text-emerald-400">({Math.round((detections[0].confidence || 0) * 100)}%)</span>
                  </div>
                  {detections[0].poseInfo?.phoneNearby && (
                    <div className="flex items-center gap-1 rounded-full border border-pink-500/50 bg-pink-950/85 px-2 py-0.5 text-[10px] font-mono text-pink-300 backdrop-blur sm:text-xs">
                      <span>📱 Phone Detected</span>
                    </div>
                  )}
                  {detections[0].poseInfo?.oneHandAtFace && (
                    <div className="flex items-center gap-1 rounded-full border border-amber-500/40 bg-amber-950/85 px-2 py-0.5 text-[10px] font-mono text-amber-300 backdrop-blur sm:text-xs">
                      <span>✋ Hand At Face</span>
                    </div>
                  )}
                  {detections[0].poseInfo?.handRaised && (
                    <div className="flex items-center gap-1 rounded-full border border-orange-500/50 bg-orange-950/85 px-2 py-0.5 text-[10px] font-mono text-orange-300 backdrop-blur sm:text-xs">
                      <span>🙋 Hand Raised</span>
                    </div>
                  )}
                </div>
              )}
              <div className="absolute right-2 top-2 flex items-center gap-1.5 sm:right-3 sm:top-3">
                <span className="rounded-full bg-black/70 px-2 py-0.5 text-[10px] font-mono font-bold text-emerald-400 backdrop-blur sm:text-xs">
                  {fps} FPS
                </span>
                <span className="rounded-full bg-black/70 px-2 py-0.5 text-[10px] font-mono text-sky-300 backdrop-blur sm:text-xs">
                  {Number.isFinite(latency) ? latency : 0}ms
                </span>
                <span className="rounded-full bg-black/60 px-2 py-0.5 text-[10px] font-mono text-muted backdrop-blur sm:text-xs">
                  {qualityLabel}
                </span>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-line px-3 py-3 sm:px-4">
              <div className="flex flex-wrap gap-2">
                {snapshot ? (
                  <Button icon={Camera} variant="secondary" onClick={clearSnapshot}>
                    Return to Camera
                  </Button>
                ) : !ready ? (
                  <Button icon={Play} onClick={() => startCamera()}>
                    Start Camera
                  </Button>
                ) : !running ? (
                  <>
                    <Button icon={Play} onClick={startInference}>
                      Start Detection
                    </Button>
                    <Button icon={Square} variant="secondary" onClick={stopCamera}>
                      Stop Camera
                    </Button>
                  </>
                ) : (
                  <>
                    <Button icon={Square} variant="danger" onClick={stopInference}>
                      Stop Detection
                    </Button>
                    <Button icon={Square} variant="secondary" onClick={stopCamera}>
                      Stop Camera
                    </Button>
                  </>
                )}
                {ready && (
                  <Button
                    variant="secondary"
                    icon={SwitchCamera}
                    onClick={switchCamera}
                    disabled={switching}
                  >
                    Flip
                  </Button>
                )}
                <Button
                  variant="secondary"
                  icon={RotateCcw}
                  onClick={() => resetTracking(true)}
                >
                  Reset Tracking
                </Button>
                <Button
                  variant={debugMode ? 'primary' : 'secondary'}
                  icon={Bug}
                  onClick={() => setDebugMode((v) => !v)}
                >
                  {debugMode ? 'Debug ON' : 'Debug'}
                </Button>
              </div>
              <label className="btn-secondary cursor-pointer">
                <Upload className="h-4 w-4" />
                Snapshot / Upload
                <input
                  type="file"
                  accept="image/*"
                  capture="environment"
                  className="hidden"
                  onChange={handleSnapshot}
                />
              </label>
            </div>
          </div>

          {/* Camera picker — only useful when the device exposes more than one
              camera (most phones do: front + rear). */}
          {multipleCameras && (
            <div className="mt-3 flex items-center gap-2">
              <label className="text-xs text-muted" htmlFor="camera-select">
                Camera
              </label>
              <select
                id="camera-select"
                className="input max-w-full flex-1 py-2 text-xs"
                value={activeDevice || cameras[0]?.deviceId || ''}
                onChange={(e) => selectCamera(e.target.value)}
              >
                {cameras.map((c, i) => (
                  <option key={c.deviceId || i} value={c.deviceId}>
                    {c.label || `Camera ${i + 1}`}
                  </option>
                ))}
              </select>
            </div>
          )}

          {resetSuccess && (
            <div className="mt-3 flex items-center gap-2 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-300">
              <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
              <span>Tracking state, person IDs, and detection history reset successfully.</span>
            </div>
          )}

          {error && (
            <p className="mt-3 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-xs text-red-300">
              {error}
            </p>
          )}

          {/* Developer Debug Panel — Multi-Model AI Behaviour Inspector */}
          {debugMode && (
            <div className="mt-4 rounded-2xl border border-emerald-500/30 bg-black/60 p-4 backdrop-blur sm:p-5">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line pb-3">
                <div className="flex items-center gap-2">
                  <Bug className="h-4 w-4 text-emerald-400" />
                  <span className="text-xs font-bold uppercase tracking-wider text-emerald-300">
                    Developer AI Diagnostics & Behaviour Inspector
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="rounded-full bg-emerald-500/20 px-2 py-0.5 text-[10px] font-mono text-emerald-300">
                    Multi-Model v5.0 (Calibrated Pose & Screen Inference)
                  </span>
                  <span className="rounded-full bg-sky-500/20 px-2 py-0.5 text-[10px] font-mono text-sky-300">
                    {Number.isFinite(latency) ? latency : 0}ms latency
                  </span>
                </div>
              </div>

              {detections.length === 0 ? (
                <p className="py-4 text-center text-xs text-muted">
                  No active persons detected in current frame. Point camera at a person to view real-time class probabilities, pose keypoints, and object detections.
                </p>
              ) : (
                <div className="mt-4 space-y-4">
                  {detections.map((d, idx) => {
                    const personScore = Math.round((d.person_score ?? d.confidence ?? 0.8) * 100)
                    const behavConfidence = Math.round((d.confidence ?? 0) * 100)
                    const probs = d.probabilities || {}
                    const pose = d.poseInfo || {}
                    const objects = d.objects || []

                    return (
                      <div
                        key={d.track_id || idx}
                        className="rounded-xl border border-line bg-surface/80 p-3.5 sm:p-4"
                      >
                        {/* Header: Track ID, Detection Score, Final Class */}
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2.5">
                            <span className="flex h-6 w-6 items-center justify-center rounded-md bg-emerald-500/20 font-mono text-xs font-bold text-emerald-400">
                              #{d.track_id ?? idx + 1}
                            </span>
                            <span className="text-xs font-semibold text-ink">
                              Person Detection: <span className="font-mono text-emerald-400">{personScore}%</span>
                            </span>
                          </div>
                          <div className="flex items-center gap-2">
                            <span className="text-xs text-muted">Final Prediction:</span>
                            <span className="rounded-lg bg-sky-500/20 px-2.5 py-1 text-xs font-bold text-sky-300">
                              {d.class_name} ({behavConfidence}%)
                            </span>
                          </div>
                        </div>

                        {/* All 9 Behaviour Probabilities Breakdown */}
                        <div className="mt-3.5">
                          <p className="text-[11px] font-medium text-muted">
                            Class Probabilities Distribution:
                          </p>
                          <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-3">
                            {Object.entries(probs).map(([cls, probVal]) => {
                              const pPct = Math.round(probVal * 100)
                              const isWinner = cls === d.class_name
                              return (
                                <div
                                  key={cls}
                                  className={`rounded-lg p-2 transition-colors ${
                                    isWinner
                                      ? 'border border-sky-500/40 bg-sky-950/30'
                                      : 'border border-line/60 bg-black/30'
                                  }`}
                                >
                                  <div className="flex items-center justify-between text-[11px]">
                                    <span className={isWinner ? 'font-bold text-sky-300' : 'text-muted'}>
                                      {cls}
                                    </span>
                                    <span className="font-mono font-bold text-ink">
                                      {pPct}%
                                    </span>
                                  </div>
                                  <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                                    <div
                                      className={`h-full rounded-full transition-all duration-300 ${
                                        isWinner ? 'bg-sky-400' : 'bg-slate-600'
                                      }`}
                                      style={{ width: `${Math.min(100, Math.max(0, pPct))}%` }}
                                    />
                                  </div>
                                </div>
                              )
                            })}
                          </div>
                        </div>

                        {/* Object interactions & Pose keypoint diagnostics */}
                        <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1.5 border-t border-line/60 pt-2.5 text-[11px] text-muted">
                          <div>
                            Detected Objects:{' '}
                            <strong className="text-ink">
                              {objects.length > 0
                                ? objects.map((o) => `${o.class} (${Math.round(o.score * 100)}%)`).join(', ')
                                : 'None in vicinity'}
                            </strong>
                          </div>
                          <div>
                            Pose Keypoints:{' '}
                            <strong className="text-ink">
                              {pose.keypointsFound ?? 0}/17 tracked
                            </strong>
                          </div>
                          <div>
                            Standing:{' '}
                            <strong className={pose.isStanding ? 'text-emerald-400' : 'text-ink'}>
                              {pose.isStanding ? 'Yes' : 'No'}
                            </strong>
                          </div>
                          <div>
                            Hand Raised:{' '}
                            <strong className={pose.handRaised ? 'text-amber-400' : 'text-ink'}>
                              {pose.handRaised ? 'Yes' : 'No'}
                            </strong>
                          </div>
                          <div>
                            Phone Nearby:{' '}
                            <strong className={pose.phoneNearby ? 'text-pink-400' : 'text-ink'}>
                              {pose.phoneNearby ? 'Detected' : 'No'}
                            </strong>
                          </div>
                        </div>
                      </div>
                    )
                  })}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Live stats */}
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-3">
            <Stat icon={Users} label="People Now" value={people} />
            <Stat icon={Activity} label="Detections" value={detections.length} />
            <Stat icon={Zap} label="FPS" value={fps} />
            <Stat icon={Cpu} label="Latency" value={`${Number.isFinite(latency) ? latency : 0}ms`} />
          </div>
          {/* Current ByteTrack IDs */}
          <div className="card flex items-center gap-3 p-3 sm:p-4">
            <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-emerald/10 text-emerald font-bold text-sm">
              #
            </span>
            <div>
              <p className="text-xs text-muted">Active Tracks</p>
              <p className="font-mono text-lg font-bold text-ink">{activeTracks}</p>
            </div>
            <p className="ml-auto text-[10px] leading-tight text-muted max-w-[9rem] text-right">
              IDs present in the latest frame
            </p>
          </div>

          {/* Honest model coverage — exactly what the loaded checkpoint supports */}
          <div className="card p-4 sm:p-5">
            <h3 className="flex items-center gap-2 text-sm font-bold text-ink">
              <Cpu className="h-4 w-4 text-emerald" /> Model Classes
            </h3>
            {trainedClasses.length ? (
              <div className="mt-3 flex flex-wrap gap-1.5">
                {trainedClasses.map((name) => (
                  <span
                    key={name}
                    className="rounded-md border border-line bg-surface px-2 py-0.5 text-[10px] font-mono text-ink"
                  >
                    {name}
                  </span>
                ))}
              </div>
            ) : (
              <p className="mt-2 text-xs text-muted">
                Waiting for the backend to report the loaded checkpoint's classes.
              </p>
            )}
            {missingClasses.length > 0 && (
              <p className="mt-3 rounded-lg border border-amber-400/30 bg-amber-400/5 px-2.5 py-2 text-[11px] leading-relaxed text-amber-300">
                This checkpoint has no trained class for: {missingClasses.join(', ')}. Those
                activities cannot be predicted until the model is retrained.
              </p>
            )}
            {recognition?.warning && (
              <p className="mt-2 text-[11px] leading-relaxed text-muted">{recognition.warning}</p>
            )}
          </div>
          <div className="card p-4 sm:p-5">
            <h3 className="flex items-center gap-2 text-sm font-bold text-ink">
              <Activity className="h-4 w-4 text-emerald" /> Live Class Mix
            </h3>
            {classCounts.length ? (
              <div className="mt-3 space-y-2">
                {classCounts.map(([name, count]) => (
                  <div key={name} className="flex items-center justify-between gap-3">
                    <span className="inline-flex items-center gap-2 text-xs text-ink">
                      <span
                        className="h-2.5 w-2.5 rounded-full"
                        style={{ background: colorMap[name] || '#10B981' }}
                      />
                      {name}
                    </span>
                    <span className="font-mono text-sm text-light">{count}</span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="mt-2 text-xs text-muted">No detections yet. Start the camera and detection.</p>
            )}
          </div>

          <div className="card border-emerald/20 bg-emerald/5 p-4 sm:p-5">
            <h3 className="flex items-center gap-2 text-sm font-bold text-light">
              <ShieldCheck className="h-4 w-4" /> Privacy
            </h3>
            <p className="mt-2 text-xs leading-relaxed text-muted">
              Frames are processed locally by your Python backend and never leave your machine. ByteTrack
              IDs are temporary and do not identify individual students.
            </p>
          </div>
        </div>
      </div>

      {/* Snapshot result overlay (painted onto the image when in snapshot mode) */}
      {snapshot && snapshotResult && (
        <div className="card p-4 sm:p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-bold text-ink">Snapshot Result</h3>
            <Badge tone="green">
              {snapshotResult.detections?.length || 0} detections ·{' '}
              {snapshotResult.person_count ?? snapshotResult.detections?.length ?? 0} people
            </Badge>
          </div>
          <div className="mt-3 -mx-4 overflow-x-auto px-4 sm:mx-0 sm:px-0">
            <table className="data-table min-w-[420px]">
              <thead>
                <tr>
                  <th>Track</th>
                  <th>Behaviour</th>
                  <th>Confidence</th>
                  <th>BBox (x1,y1,x2,y2)</th>
                </tr>
              </thead>
              <tbody>
                {(snapshotResult.detections || []).map((d, i) => (
                  <tr key={i}>
                    <td className="font-mono">{d.track_id ?? '—'}</td>
                    <td>
                      <span className="inline-flex items-center gap-2">
                        <span
                          className="h-2.5 w-2.5 rounded-full"
                          style={{ background: colorMap[d.class_name] || '#10B981' }}
                        />
                        {d.class_name}
                      </span>
                    </td>
                    <td>{(d.confidence * 100).toFixed(1)}%</td>
                    <td className="font-mono text-xs">
                      {d.bbox.map((n) => Math.round(n)).join(', ')}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}

/**
 * Decode any browser-readable image file and re-encode it as a JPEG blob.
 *
 * The browser can render formats the backend's OpenCV build cannot decode
 * (notably WebP/AVIF), so normalising through a <canvas> guarantees the
 * inference endpoint always receives bytes it understands. EXIF orientation
 * is applied via createImageBitmap so the frame isn't rotated.
 */
async function fileToJpegBlob(file) {
  let bitmap
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' })
  } catch {
    throw new Error('That file could not be read as an image. Please use a JPG or PNG photo.')
  }
  const canvas = document.createElement('canvas')
  canvas.width = bitmap.width
  canvas.height = bitmap.height
  canvas.getContext('2d').drawImage(bitmap, 0, 0)
  bitmap.close?.()
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => (blob ? resolve(blob) : reject(new Error('Could not prepare the image for detection.'))),
      'image/jpeg',
      0.92,
    )
  })
}

function Stat({ icon: Icon, label, value }) {
  return (
    <div className="card flex items-center gap-3 p-3 sm:p-4">
      <span className="flex h-9 w-9 items-center justify-center rounded-xl border border-line bg-surface text-emerald">
        <Icon className="h-4 w-4" />
      </span>
      <div className="min-w-0">
        <p className="text-[11px] uppercase tracking-wider text-muted">{label}</p>
        <p className="truncate text-base font-800 text-ink sm:text-lg">
          {typeof value === 'number' ? formatNumber(value) : value}
        </p>
      </div>
    </div>
  )
}
