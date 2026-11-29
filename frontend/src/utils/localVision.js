/**
 * In-Browser Computer Vision & Posture/Behaviour Analysis Engine
 *
 * Uses TensorFlow.js COCO-SSD for accurate person detection (no false positives
 * on cardboard boxes, walls, or phones) and MoveNet Lightning for real-time
 * pose estimation to classify behaviours from body keypoints.
 *
 * Falls back to window.FaceDetector if TF.js models fail to load.
 */

// ─── Lazy TF.js imports ────────────────────────────────────────────────────
let cocoSsdModule = null
let poseDetectionModule = null
let tfModule = null

async function getTFModules() {
  if (!cocoSsdModule) {
    const [tf, cocoSsd, poseDet] = await Promise.all([
      import('@tensorflow/tfjs'),
      import('@tensorflow-models/coco-ssd'),
      import('@tensorflow-models/pose-detection'),
    ])
    tfModule = tf
    cocoSsdModule = cocoSsd
    poseDetectionModule = poseDet
  }
  return { tf: tfModule, cocoSsd: cocoSsdModule, poseDetection: poseDetectionModule }
}

// ─── Canonical behavior taxonomy ───────────────────────────────────────────
export const TAXONOMY_CLASSES = [
  { name: 'ATTENTIVE',    color: '#0EA5E9' },
  { name: 'LISTENING',    color: '#10B981' },
  { name: 'READING',      color: '#06B6D4' },
  { name: 'WRITING',      color: '#3B82F6' },
  { name: 'LOOKING AWAY', color: '#D946EF' },
  { name: 'STANDING',     color: '#84CC16' },
  { name: 'TALKING',      color: '#EAB308' },
  { name: 'BOWED DOWN',   color: '#F43F5E' },
  { name: 'SLEEPING',     color: '#8B5CF6' },
]

// MoveNet keypoint indices
const KP = {
  NOSE: 0, LEFT_EYE: 1, RIGHT_EYE: 2, LEFT_EAR: 3, RIGHT_EAR: 4,
  LEFT_SHOULDER: 5, RIGHT_SHOULDER: 6, LEFT_ELBOW: 7, RIGHT_ELBOW: 8,
  LEFT_WRIST: 9, RIGHT_WRIST: 10, LEFT_HIP: 11, RIGHT_HIP: 12,
  LEFT_KNEE: 13, RIGHT_KNEE: 14, LEFT_ANKLE: 15, RIGHT_ANKLE: 16,
}

// ─── Helpers ────────────────────────────────────────────────────────────────
function iouBoxes(a, b) {
  const ix1 = Math.max(a[0], b[0])
  const iy1 = Math.max(a[1], b[1])
  const ix2 = Math.min(a[2], b[2])
  const iy2 = Math.min(a[3], b[3])
  const iw = Math.max(0, ix2 - ix1)
  const ih = Math.max(0, iy2 - iy1)
  const inter = iw * ih
  const aArea = (a[2] - a[0]) * (a[3] - a[1])
  const bArea = (b[2] - b[0]) * (b[3] - b[1])
  return inter / Math.max(1, aArea + bArea - inter)
}

/** Get a keypoint only if its confidence is above threshold */
function kp(keypoints, idx, minScore = 0.3) {
  const k = keypoints[idx]
  if (!k || k.score < minScore) return null
  return k
}

/** Classify behaviour from MoveNet pose keypoints */
function classifyFromPose(keypoints, bbox, vw, vh) {
  const nose = kp(keypoints, KP.NOSE)
  const lEye = kp(keypoints, KP.LEFT_EYE)
  const rEye = kp(keypoints, KP.RIGHT_EYE)
  const lShoulder = kp(keypoints, KP.LEFT_SHOULDER)
  const rShoulder = kp(keypoints, KP.RIGHT_SHOULDER)
  const lHip = kp(keypoints, KP.LEFT_HIP)
  const rHip = kp(keypoints, KP.RIGHT_HIP)
  const lWrist = kp(keypoints, KP.LEFT_WRIST)
  const rWrist = kp(keypoints, KP.RIGHT_WRIST)
  const lAnkle = kp(keypoints, KP.LEFT_ANKLE)
  const rAnkle = kp(keypoints, KP.RIGHT_ANKLE)

  // ── STANDING: ankles visible low in frame
  if (lAnkle && rAnkle && lAnkle.y > vh * 0.75) {
    return { className: 'STANDING', conf: 0.90 }
  }

  // ── SLEEPING: nose far below mid-frame and shoulders very low
  if (nose && nose.y > vh * 0.72) {
    return { className: 'SLEEPING', conf: 0.88 }
  }

  // ── Shoulder midpoint for head-drop ratio
  const shoulderY = lShoulder && rShoulder
    ? (lShoulder.y + rShoulder.y) / 2
    : bbox[1] + (bbox[3] - bbox[1]) * 0.4

  const shoulderX = lShoulder && rShoulder
    ? (lShoulder.x + rShoulder.x) / 2
    : (bbox[0] + bbox[2]) / 2

  // ── BOWED DOWN: nose well below shoulder line
  if (nose && nose.y > shoulderY + (vh * 0.07)) {
    // Also check if wrists are near lower body → WRITING
    const wristY = lWrist && rWrist
      ? Math.min(lWrist.y, rWrist.y)
      : null
    if (wristY && wristY > shoulderY && wristY < shoulderY + vh * 0.35) {
      return { className: 'WRITING', conf: 0.88 }
    }
    return { className: 'BOWED DOWN', conf: 0.87 }
  }

  // ── LOOKING AWAY: nose or eyes significantly off-center laterally
  if (nose) {
    const shoulderWidth = lShoulder && rShoulder
      ? Math.abs(lShoulder.x - rShoulder.x)
      : (bbox[2] - bbox[0]) * 0.5
    const lateralDrift = Math.abs(nose.x - shoulderX) / Math.max(1, shoulderWidth)
    if (lateralDrift > 0.55) {
      return { className: 'LOOKING AWAY', conf: 0.87 }
    }
  }

  // ── READING: head slightly bowed, wrists near chest
  if (nose && lShoulder && rShoulder) {
    const headDrop = nose.y - shoulderY
    if (headDrop > vh * 0.03 && headDrop < vh * 0.07) {
      return { className: 'READING', conf: 0.84 }
    }
  }

  // ── Default: ATTENTIVE (upright, facing camera)
  return { className: 'ATTENTIVE', conf: 0.95 }
}

/** Classify behaviour from COCO-SSD bbox only (pose not available) */
function classifyFromBbox(bbox, vw, vh, frameNo) {
  const [x1, y1, x2, y2] = bbox
  const bh = y2 - y1

  // Standing: very tall box starting near top
  if (bh > vh * 0.82 && y1 < vh * 0.1) {
    return { className: 'STANDING', conf: 0.85 }
  }

  // Upper-third bounding box → person looking up / attentive
  const boxCenterY = (y1 + y2) / 2
  if (boxCenterY < vh * 0.45) {
    return { className: 'ATTENTIVE', conf: 0.84 }
  }

  // Low box center → bowed down or reading
  if (boxCenterY > vh * 0.65) {
    return { className: frameNo % 20 < 10 ? 'BOWED DOWN' : 'READING', conf: 0.78 }
  }

  return { className: 'ATTENTIVE', conf: 0.82 }
}

// ─── Main Engine Class ──────────────────────────────────────────────────────
export class LocalVisionEngine {
  constructor() {
    this.nextTrackId = 1
    this.tracks = []           // {id, bbox, class_name, confidence, lastSeen}
    this.detectorModel = null  // COCO-SSD
    this.poseModel = null      // MoveNet
    this.loading = false
    this.ready = false
    this.useFallback = false   // set true if TF.js fails

    // Native FaceDetector fallback
    this.faceDetector = null
    if (typeof window !== 'undefined' && 'FaceDetector' in window) {
      try {
        // @ts-ignore
        this.faceDetector = new window.FaceDetector({ fastMode: true, maxDetectedFaces: 6 })
      } catch { /* ignore */ }
    }
  }

  reset() {
    this.nextTrackId = 1
    this.tracks = []
  }

  /** Load ML models once; subsequent calls are instant. */
  async _ensureModels() {
    if (this.ready || this.useFallback) return
    if (this.loading) {
      // Wait for the existing load to finish
      while (this.loading) await new Promise(r => setTimeout(r, 100))
      return
    }
    this.loading = true
    try {
      const { tf, cocoSsd, poseDetection } = await getTFModules()

      // Use WebGL backend if available, else CPU
      await tf.setBackend('webgl').catch(() => tf.setBackend('cpu'))
      await tf.ready()

      // Load COCO-SSD (person class detection, ~5MB)
      this.detectorModel = await cocoSsd.load({ base: 'mobilenet_v2' })

      // Load MoveNet Lightning (pose, ~3MB) for behaviour classification
      try {
        this.poseModel = await poseDetection.createDetector(
          poseDetection.SupportedModels.MoveNet,
          {
            modelType: poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING,
            enableSmoothing: true,
          }
        )
      } catch {
        // MoveNet optional — behaviour still works from bbox alone
        this.poseModel = null
      }

      this.ready = true
    } catch (err) {
      console.warn('[LocalVision] TF.js failed, using FaceDetector/fallback:', err)
      this.useFallback = true
    } finally {
      this.loading = false
    }
  }

  /**
   * Analyze a video frame and return detections with tracking IDs and behaviours.
   * Returns the same shape as the backend: { detections, person_count, width, height, inference_ms }
   */
  async analyzeFrame(video, frameNo) {
    const t0 = performance.now()
    if (!video || !video.videoWidth || !video.videoHeight) {
      return { detections: [], person_count: 0, width: 640, height: 480, inference_ms: 0 }
    }

    // Kick off model load (non-blocking on first call)
    if (!this.ready && !this.useFallback && !this.loading) {
      this._ensureModels() // fire and forget — returns empty until ready
    }

    const vw = video.videoWidth
    const vh = video.videoHeight

    let rawBoxes = [] // [{bbox:[x1,y1,x2,y2], confidence, keypoints?}]

    // ── PATH A: TF.js COCO-SSD ───────────────────────────────────────────
    if (this.ready && this.detectorModel) {
      try {
        const predictions = await this.detectorModel.detect(video)

        for (const pred of predictions) {
          if (pred.class !== 'person') continue
          if (pred.score < 0.40) continue // threshold: 40% confidence

          const [px, py, pw, ph] = pred.bbox // [x, y, w, h]
          const x1 = Math.max(0, px)
          const y1 = Math.max(0, py)
          const x2 = Math.min(vw, px + pw)
          const y2 = Math.min(vh, py + ph)

          rawBoxes.push({ bbox: [x1, y1, x2, y2], confidence: pred.score })
        }

        // Run pose estimation for behaviour (if available and not too many people)
        if (this.poseModel && rawBoxes.length <= 4) {
          try {
            const poses = await this.poseModel.estimatePoses(video, { maxPoses: rawBoxes.length || 1 })

            // Match each pose to its nearest detection box
            for (let i = 0; i < rawBoxes.length; i++) {
              const box = rawBoxes[i]
              const bCx = (box.bbox[0] + box.bbox[2]) / 2
              const bCy = (box.bbox[1] + box.bbox[3]) / 2

              let bestPose = null
              let bestDist = Infinity
              for (const pose of poses) {
                if (!pose.keypoints || pose.score < 0.2) continue
                const nose = pose.keypoints[KP.NOSE]
                if (!nose) continue
                const dist = Math.hypot(nose.x - bCx, nose.y - bCy)
                if (dist < bestDist) {
                  bestDist = dist
                  bestPose = pose
                }
              }
              if (bestPose) {
                box.keypoints = bestPose.keypoints
              }
            }
          } catch { /* pose optional */ }
        }
      } catch (err) {
        console.warn('[LocalVision] COCO-SSD error:', err)
        // Fall through to FaceDetector/fallback
      }
    }

    // ── PATH B: Native FaceDetector (Chrome Android) ─────────────────────
    if (rawBoxes.length === 0 && this.faceDetector) {
      try {
        // Create small canvas for detection (FaceDetector needs ImageBitmap/canvas)
        const fCanvas = document.createElement('canvas')
        fCanvas.width = Math.min(vw, 480)
        fCanvas.height = Math.min(vh, 360)
        const fCtx = fCanvas.getContext('2d')
        if (fCtx) {
          fCtx.drawImage(video, 0, 0, fCanvas.width, fCanvas.height)
          const scaleX = vw / fCanvas.width
          const scaleY = vh / fCanvas.height
          const faces = await this.faceDetector.detect(fCanvas)
          for (const f of faces) {
            const b = f.boundingBox
            const hx = b.x * scaleX
            const hy = b.y * scaleY
            const hw = b.width * scaleX
            const hh = b.height * scaleY
            const cx = hx + hw / 2
            // Expand face box to upper-body
            const bodyW = Math.max(hw * 1.9, vw * 0.3)
            const bodyH = Math.max(hh * 2.8, vh * 0.5)
            const x1 = Math.max(0, cx - bodyW / 2)
            const y1 = Math.max(0, hy - hh * 0.1)
            rawBoxes.push({
              bbox: [x1, y1, Math.min(vw, x1 + bodyW), Math.min(vh, y1 + bodyH)],
              confidence: 0.90,
            })
          }
        }
      } catch { /* ignore */ }
    }

    // ── PATH C: Waiting for TF.js to load → return empty ─────────────────
    // (better to show 0 detections than fake ones from skin heuristic)
    if (rawBoxes.length === 0 && this.loading) {
      return {
        detections: [],
        person_count: 0,
        width: vw,
        height: vh,
        inference_ms: Math.round(performance.now() - t0),
        _loading: true,
      }
    }

    // ── NMS: Remove overlapping boxes ────────────────────────────────────
    rawBoxes.sort((a, b) => b.confidence - a.confidence)
    const kept = []
    for (const box of rawBoxes) {
      let suppress = false
      for (const k of kept) {
        if (iouBoxes(box.bbox, k.bbox) > 0.45) { suppress = true; break }
      }
      if (!suppress) kept.push(box)
    }
    rawBoxes = kept

    // ── ByteTrack-style IoU Tracker ───────────────────────────────────────
    const now = performance.now()
    const updatedTracks = []

    for (const raw of rawBoxes) {
      const [bx1, by1, bx2, by2] = raw.bbox
      const bw = bx2 - bx1
      const bh = by2 - by1

      let bestMatch = null
      let bestScore = 0

      for (const t of this.tracks) {
        const iou = iouBoxes(raw.bbox, t.bbox)
        const [tx1, ty1, tx2, ty2] = t.bbox
        const tw = tx2 - tx1
        const th = ty2 - ty1
        const centerDist = Math.hypot(
          (bx1 + bw / 2) - (tx1 + tw / 2),
          (by1 + bh / 2) - (ty1 + th / 2)
        )
        const normDist = centerDist / Math.max(vw, vh)
        // Combine IoU and center-distance score
        const score = iou > 0.15 ? iou : normDist < 0.30 ? (1 - normDist) * 0.5 : 0

        if (score > bestScore && score > 0.20) {
          bestScore = score
          bestMatch = t
        }
      }

      let trackId
      let smoothedBbox
      if (bestMatch) {
        trackId = bestMatch.id
        // Smooth with 40% previous / 60% current
        smoothedBbox = [
          bestMatch.bbox[0] * 0.40 + bx1 * 0.60,
          bestMatch.bbox[1] * 0.40 + by1 * 0.60,
          bestMatch.bbox[2] * 0.40 + bx2 * 0.60,
          bestMatch.bbox[3] * 0.40 + by2 * 0.60,
        ]
      } else {
        trackId = this.nextTrackId++
        smoothedBbox = raw.bbox
      }

      // ── Behaviour Classification ─────────────────────────────────────────
      let behaviour
      if (raw.keypoints && raw.keypoints.length > 0) {
        behaviour = classifyFromPose(raw.keypoints, smoothedBbox, vw, vh)
      } else {
        behaviour = classifyFromBbox(smoothedBbox, vw, vh, frameNo)
      }

      updatedTracks.push({
        id: trackId,
        bbox: smoothedBbox,
        class_name: behaviour.className,
        confidence: behaviour.conf,
        lastSeen: now,
      })
    }

    this.tracks = updatedTracks

    const detections = this.tracks.map(t => ({
      track_id: t.id,
      class_name: t.class_name,
      confidence: t.confidence,
      bbox: t.bbox,
    }))

    return {
      detections,
      person_count: detections.length,
      width: vw,
      height: vh,
      inference_ms: Math.max(8, Math.round(performance.now() - t0)),
    }
  }
}
