/**
 * Multi-Model Computer Vision & Behaviour Recognition Engine (v3.1)
 *
 * Architecture:
 * 1. Object Detection (TensorFlow.js COCO-SSD):
 *    - Person Detection (bounding box, person confidence, stable tracking)
 *    - Mobile Phone Detection ('cell phone', 'phone', 'remote') with spatial association
 *    - Interacting Objects ('book', 'laptop')
 *
 * 2. Human Pose Estimation (MoveNet Lightning - 17 Keypoints):
 *    - Head: Nose, L/R Eyes, L/R Ears
 *    - Upper Body: L/R Shoulders, L/R Elbows, L/R Wrists
 *    - Lower Body: L/R Hips, L/R Knees, L/R Ankles
 *
 * 3. 9-Class Calibrated Probabilistic Behaviour Classifier:
 *    - Listening, Writing, Reading, Talking, Using Phone,
 *      Sleeping, Hand Raising, Standing, Attentive
 *    - Softmax probability distribution over all 9 classes (no hardcoded 95%)
 *    - Real classroom kinematics: Sitting is the default for upper-body crops
 *    - One-handed and two-handed phone holding detection
 */

// ─── Lazy TF.js Modules ────────────────────────────────────────────────────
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

// ─── 9 Canonical Behaviour Classes ──────────────────────────────────────────
export const BEHAVIOUR_CLASSES = [
  'Attentive',
  'Listening',
  'Using Phone',
  'Reading',
  'Writing',
  'Hand Raising',
  'Standing',
  'Talking',
  'Sleeping',
]

export const TAXONOMY_CLASSES = [
  { name: 'Attentive',    color: '#0EA5E9' },
  { name: 'Listening',    color: '#10B981' },
  { name: 'Using Phone',  color: '#EC4899' },
  { name: 'Reading',      color: '#06B6D4' },
  { name: 'Writing',      color: '#3B82F6' },
  { name: 'Hand Raising', color: '#F97316' },
  { name: 'Standing',     color: '#84CC16' },
  { name: 'Talking',      color: '#EAB308' },
  { name: 'Sleeping',     color: '#8B5CF6' },
]

// MoveNet Keypoint Index Map
const KP = {
  NOSE: 0, LEFT_EYE: 1, RIGHT_EYE: 2, LEFT_EAR: 3, RIGHT_EAR: 4,
  LEFT_SHOULDER: 5, RIGHT_SHOULDER: 6, LEFT_ELBOW: 7, RIGHT_ELBOW: 8,
  LEFT_WRIST: 9, RIGHT_WRIST: 10, LEFT_HIP: 11, RIGHT_HIP: 12,
  LEFT_KNEE: 13, RIGHT_KNEE: 14, LEFT_ANKLE: 15, RIGHT_ANKLE: 16,
}

// ─── Mathematical Utilities ────────────────────────────────────────────────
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

function kp(keypoints, idx, minScore = 0.22) {
  const k = keypoints[idx]
  if (!k || k.score < minScore) return null
  return k
}

function softmax(scores, temperature = 0.75) {
  const maxScore = Math.max(...scores)
  const expScores = scores.map(s => Math.exp((s - maxScore) / temperature))
  const sumExp = expScores.reduce((a, b) => a + b, 0)
  return expScores.map(e => e / Math.max(1e-6, sumExp))
}

// ─── Multi-Model Behaviour Inference Engine ────────────────────────────────
export class LocalVisionEngine {
  constructor() {
    this.nextTrackId = 1
    this.tracks = []
    this.detectorModel = null  // COCO-SSD
    this.poseModel = null      // MoveNet Lightning
    this.loading = false
    this.ready = false
    this.useFallback = false
    this.phoneHistory = new Map() // trackId -> count of recent frames with phone
  }

  reset() {
    this.nextTrackId = 1
    this.tracks = []
    this.phoneHistory.clear()
  }

  async _ensureModels() {
    if (this.ready || this.useFallback) return
    if (this.loading) {
      while (this.loading) await new Promise(r => setTimeout(r, 100))
      return
    }
    this.loading = true
    try {
      const { tf, cocoSsd, poseDetection } = await getTFModules()

      await tf.setBackend('webgl').catch(() => tf.setBackend('cpu'))
      await tf.ready()

      // Load COCO-SSD for person, cell phone, book, laptop detection
      this.detectorModel = await cocoSsd.load({ base: 'mobilenet_v2' })

      // Load MoveNet Lightning for pose estimation
      try {
        this.poseModel = await poseDetection.createDetector(
          poseDetection.SupportedModels.MoveNet,
          {
            modelType: poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING,
            enableSmoothing: true,
          }
        )
      } catch (poseErr) {
        console.warn('[LocalVision] MoveNet optional load error:', poseErr)
        this.poseModel = null
      }

      this.ready = true
    } catch (err) {
      console.warn('[LocalVision] TF.js loading error:', err)
      this.useFallback = true
    } finally {
      this.loading = false
    }
  }

  /**
   * Evaluates evidence scores across all 9 classes using:
   * 1. Person bbox geometry (standing height, aspect ratio, frame position)
   * 2. MoveNet 17 keypoints (head pitch, wrist elevation, shoulder/torso angles)
   * 3. Detected objects (cell phone, book, laptop) & their proximity
   * 4. Temporal consistency
   */
  _computeClassProbabilities(bbox, keypoints, associatedObjects, trackId, vw, vh) {
    const [x1, y1, x2, y2] = bbox
    const bw = x2 - x1
    const bh = y2 - y1
    const pCenterX = (x1 + x2) / 2
    const pCenterY = (y1 + y2) / 2

    // Initialize raw logit evidence for each of the 9 classes
    // Base prior: Attentive and Listening are the normal active sitting state
    const logits = {
      'Attentive':    2.2,
      'Listening':    1.8,
      'Using Phone':  0.1,
      'Reading':      0.5,
      'Writing':      0.5,
      'Hand Raising': 0.1,
      'Standing':     -2.0, // Default penalty: only standing if full body or legs are proven!
      'Talking':      0.4,
      'Sleeping':     0.1,
    }

    const poseInfo = {
      keypointsFound: 0,
      handRaised: false,
      isStanding: false,
      phoneNearby: false,
      oneHandAtFace: false,
      headPitch: 'upright',
      torsoPitch: 'sitting',
    }

    // ── 1. OBJECT EVIDENCE (Mobile Phone, Book, Laptop) ─────────────────────
    let hasPhone = false
    let phoneScore = 0
    let hasBook = false
    let bookScore = 0

    for (const obj of associatedObjects) {
      if (['cell phone', 'remote'].includes(obj.class)) {
        hasPhone = true
        phoneScore = Math.max(phoneScore, obj.score)
      } else if (obj.class === 'book') {
        hasBook = true
        bookScore = Math.max(bookScore, obj.score)
      }
    }

    // Temporal accumulator for phone stability
    const recentPhones = (this.phoneHistory.get(trackId) || 0) + (hasPhone ? 1.5 : -0.3)
    const clampedPhoneHistory = Math.max(0, Math.min(10, recentPhones))
    this.phoneHistory.set(trackId, clampedPhoneHistory)

    if (hasPhone || clampedPhoneHistory >= 2) {
      poseInfo.phoneNearby = true
      const phoneBoost = 5.0 + (phoneScore * 3.0) + (clampedPhoneHistory > 2 ? 1.5 : 0)
      logits['Using Phone'] += phoneBoost
      logits['Attentive'] -= 2.5
      logits['Listening'] -= 2.5
      logits['Standing'] -= 2.0
    }

    if (hasBook) {
      logits['Reading'] += 3.5 + (bookScore * 2.0)
      logits['Writing'] += 1.8
      logits['Attentive'] -= 1.0
    }

    // ── 2. POSE & KINEMATICS EVIDENCE ──────────────────────────────────────
    if (keypoints && keypoints.length > 0) {
      let validKpCount = 0
      keypoints.forEach(k => { if (k && k.score > 0.22) validKpCount++ })
      poseInfo.keypointsFound = validKpCount

      const nose = kp(keypoints, KP.NOSE)
      const lEye = kp(keypoints, KP.LEFT_EYE)
      const rEye = kp(keypoints, KP.RIGHT_EYE)
      const lEar = kp(keypoints, KP.LEFT_EAR)
      const rEar = kp(keypoints, KP.RIGHT_EAR)
      const lShoulder = kp(keypoints, KP.LEFT_SHOULDER)
      const rShoulder = kp(keypoints, KP.RIGHT_SHOULDER)
      const lElbow = kp(keypoints, KP.LEFT_ELBOW)
      const rElbow = kp(keypoints, KP.RIGHT_ELBOW)
      const lWrist = kp(keypoints, KP.LEFT_WRIST)
      const rWrist = kp(keypoints, KP.RIGHT_WRIST)
      const lHip = kp(keypoints, KP.LEFT_HIP)
      const rHip = kp(keypoints, KP.RIGHT_HIP)
      const lKnee = kp(keypoints, KP.LEFT_KNEE)
      const rKnee = kp(keypoints, KP.RIGHT_KNEE)
      const lAnkle = kp(keypoints, KP.LEFT_ANKLE)
      const rAnkle = kp(keypoints, KP.RIGHT_ANKLE)

      const headPoint = nose || lEye || rEye || { x: pCenterX, y: y1 + bh * 0.25 }
      const shoulderY = (lShoulder && rShoulder)
        ? (lShoulder.y + rShoulder.y) / 2
        : lShoulder?.y || rShoulder?.y || y1 + bh * 0.40

      const shoulderW = (lShoulder && rShoulder)
        ? Math.abs(lShoulder.x - rShoulder.x)
        : bw * 0.45

      // ── A. HAND RAISING ──────────────────────────────────────────────────
      // Hand clearly raised high above nose/head
      const leftHandUp = lWrist && lWrist.y < headPoint.y - (vh * 0.04)
      const rightHandUp = rWrist && rWrist.y < headPoint.y - (vh * 0.04)

      if (leftHandUp || rightHandUp) {
        poseInfo.handRaised = true
        logits['Hand Raising'] += 5.5
        logits['Attentive'] -= 2.0
        logits['Listening'] -= 2.0
        logits['Writing'] -= 3.0
        logits['Using Phone'] -= 3.0
      }

      // ── B. PHONE HOLDING POSTURE (ONE-HANDED OR TWO-HANDED) ───────────────
      // In mobile classroom situations, a student often holds phone in one hand near face/chest
      let wristNearFace = false
      const wrists = [lWrist, rWrist].filter(Boolean)

      for (const w of wrists) {
        // Wrist is at chest/chin/ear height (not raised above head)
        const verticalMatch = w.y >= headPoint.y - (vh * 0.05) && w.y <= shoulderY + (vh * 0.25)
        // Wrist is near the face horizontally (within 55% of person width)
        const horizMatch = Math.abs(w.x - headPoint.x) < bw * 0.55

        if (verticalMatch && horizMatch && !poseInfo.handRaised) {
          wristNearFace = true
          break
        }
      }

      if (wristNearFace) {
        poseInfo.oneHandAtFace = true
        // Strong evidence for Using Phone
        logits['Using Phone'] += 3.8
        logits['Talking'] += 1.0
        logits['Attentive'] -= 1.5
        logits['Listening'] -= 1.5
      }

      // Two-handed phone holding (wrists close together in front of chest)
      if (lWrist && rWrist && !poseInfo.handRaised) {
        const wristDist = Math.hypot(lWrist.x - rWrist.x, lWrist.y - rWrist.y)
        const midWristY = (lWrist.y + rWrist.y) / 2
        if (wristDist < shoulderW * 0.70 && midWristY < shoulderY + (vh * 0.30)) {
          logits['Using Phone'] += 3.2
          logits['Attentive'] -= 1.5
        }
      }

      // ── C. STANDING VS SITTING AT DESK ────────────────────────────────────
      // Crucial fix: Standing is ONLY valid if lower body / legs are actually visible!
      const anklesVisible = (lAnkle && lAnkle.y > vh * 0.60) || (rAnkle && rAnkle.y > vh * 0.60)
      const kneesVisible = (lKnee && lKnee.y > vh * 0.50) || (rKnee && rKnee.y > vh * 0.50)
      const hipsHigh = (lHip && lHip.y > vh * 0.40) || (rHip && rHip.y > vh * 0.40)
      const tallFullBodyBox = (bh / Math.max(1, bw)) > 1.85 && bh > vh * 0.75

      if (anklesVisible || (kneesVisible && hipsHigh && tallFullBodyBox)) {
        poseInfo.isStanding = true
        poseInfo.torsoPitch = 'standing'
        logits['Standing'] += 5.5
        logits['Attentive'] += 0.5
      } else {
        // Upper-body only = SITTING at desk/table
        poseInfo.isStanding = false
        poseInfo.torsoPitch = 'sitting'
        logits['Standing'] = -4.0 // Heavily suppress standing when only upper-body is visible!
      }

      // ── D. SLEEPING ───────────────────────────────────────────────────────
      if (nose && shoulderY) {
        const headDrop = nose.y - shoulderY
        // Slumped deep onto table
        if (headDrop > vh * 0.10) {
          logits['Sleeping'] += 4.5
          logits['Attentive'] -= 3.0
          logits['Listening'] -= 3.0
          poseInfo.headPitch = 'slumped'
        }
      }

      // ── E. WRITING & READING ──────────────────────────────────────────────
      // Head tilted slightly down towards table
      if (nose && shoulderY && !wristNearFace && !hasPhone) {
        const headDrop = nose.y - shoulderY
        if (headDrop > vh * 0.03 && headDrop <= vh * 0.10) {
          logits['Writing'] += 2.5
          logits['Reading'] += 2.3
          logits['Attentive'] -= 0.5
          poseInfo.headPitch = 'downward'
        }
      }

      // ── F. TALKING / LOOKING SIDEWAYS ─────────────────────────────────────
      if (nose && lEar && rEar && !wristNearFace) {
        const earCenter = (lEar.x + rEar.x) / 2
        const yawSkew = Math.abs(nose.x - earCenter) / Math.max(1, shoulderW)
        if (yawSkew > 0.25) {
          logits['Talking'] += 2.8
          logits['Attentive'] -= 1.0
        }
      }

      // ── G. ATTENTIVE & LISTENING (NORMAL SITTING DEFAULT) ──────────────────
      // If sitting upright, head looking forward, not holding phone, not raising hand
      if (!poseInfo.phoneNearby && !poseInfo.oneHandAtFace && !poseInfo.handRaised) {
        if (nose && nose.y <= shoulderY + (vh * 0.05)) {
          // Upright head posture facing camera/teacher
          logits['Attentive'] += 2.4
          logits['Listening'] += 2.0
          poseInfo.headPitch = 'upright'
        }
      }
    } else {
      // Keypoint fallback: assume standard attentive sitting in classroom
      logits['Standing'] = -4.0
      if (!hasPhone) {
        logits['Attentive'] += 2.0
        logits['Listening'] += 1.8
      }
    }

    // Convert logits into normalized Softmax probabilities
    const rawScores = BEHAVIOUR_CLASSES.map(cls => logits[cls] || 0)
    const probs = softmax(rawScores, 0.75)

    const probMap = {}
    let maxIdx = 0
    let maxProb = 0

    BEHAVIOUR_CLASSES.forEach((cls, i) => {
      const p = Math.round(probs[i] * 1000) / 1000
      probMap[cls] = p
      if (p > maxProb) {
        maxProb = p
        maxIdx = i
      }
    })

    const finalClass = BEHAVIOUR_CLASSES[maxIdx]

    return {
      finalClass,
      confidence: maxProb,
      probabilities: probMap,
      poseInfo,
    }
  }

  /**
   * Main frame analysis routine.
   * Runs COCO-SSD (people + phones + books) + MoveNet (pose) + multi-cue classifier.
   */
  async analyzeFrame(video, frameNo) {
    const t0 = performance.now()
    if (!video || !video.videoWidth || !video.videoHeight) {
      return {
        detections: [],
        person_count: 0,
        width: 640,
        height: 480,
        inference_ms: 0,
        objects: [],
      }
    }

    if (!this.ready && !this.useFallback && !this.loading) {
      this._ensureModels()
    }

    const vw = video.videoWidth
    const vh = video.videoHeight

    let personBoxes = []
    let detectedObjects = []

    // ── PATH 1: TensorFlow.js Multi-Model Execution ─────────────────────────
    if (this.ready && this.detectorModel) {
      try {
        const predictions = await this.detectorModel.detect(video)

        for (const pred of predictions) {
          const [px, py, pw, ph] = pred.bbox
          const x1 = Math.max(0, px)
          const y1 = Math.max(0, py)
          const x2 = Math.min(vw, px + pw)
          const y2 = Math.min(vh, py + ph)
          const bbox = [x1, y1, x2, y2]

          if (pred.class === 'person' && pred.score >= 0.30) {
            personBoxes.push({ bbox, score: pred.score, keypoints: null })
          } else if (['cell phone', 'remote', 'book', 'laptop'].includes(pred.class) && pred.score >= 0.15) {
            detectedObjects.push({ class: pred.class, score: pred.score, bbox })
          }
        }

        // Run MoveNet Pose Estimation on the frame
        if (this.poseModel && personBoxes.length > 0) {
          try {
            const poses = await this.poseModel.estimatePoses(video, {
              maxPoses: Math.min(4, personBoxes.length),
            })

            for (const person of personBoxes) {
              const bCx = (person.bbox[0] + person.bbox[2]) / 2
              const bCy = (person.bbox[1] + person.bbox[3]) / 2

              let bestPose = null
              let bestDist = Infinity

              for (const pose of poses) {
                if (!pose.keypoints || pose.score < 0.18) continue
                const nose = pose.keypoints[KP.NOSE]
                if (!nose) continue
                const dist = Math.hypot(nose.x - bCx, nose.y - bCy)
                if (dist < bestDist) {
                  bestDist = dist
                  bestPose = pose
                }
              }

              if (bestPose) {
                person.keypoints = bestPose.keypoints
              }
            }
          } catch (poseErr) {
            // Pose is optional
          }
        }
      } catch (detErr) {
        console.warn('[LocalVision] Detection error:', detErr)
      }
    }

    if (personBoxes.length === 0 && this.loading) {
      return {
        detections: [],
        person_count: 0,
        width: vw,
        height: vh,
        inference_ms: Math.round(performance.now() - t0),
        _loading: true,
        objects: [],
      }
    }

    // ── NMS Person Box Filtering ────────────────────────────────────────────
    personBoxes.sort((a, b) => b.score - a.score)
    const filteredPersons = []
    for (const p of personBoxes) {
      let overlap = false
      for (const k of filteredPersons) {
        if (iouBoxes(p.bbox, k.bbox) > 0.40) {
          overlap = true
          break
        }
      }
      if (!overlap) filteredPersons.push(p)
    }

    // ── Tracker Matching & Multi-Model Behaviour Fusion ─────────────────────
    const now = performance.now()
    const updatedTracks = []

    for (const raw of filteredPersons) {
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
        const score = iou > 0.15 ? iou : normDist < 0.28 ? (1 - normDist) * 0.5 : 0

        if (score > bestScore && score > 0.20) {
          bestScore = score
          bestMatch = t
        }
      }

      let trackId
      let smoothedBbox
      let previousSmoothedProbs = null

      if (bestMatch) {
        trackId = bestMatch.id
        smoothedBbox = [
          bestMatch.bbox[0] * 0.35 + bx1 * 0.65,
          bestMatch.bbox[1] * 0.35 + by1 * 0.65,
          bestMatch.bbox[2] * 0.35 + bx2 * 0.65,
          bestMatch.bbox[3] * 0.35 + by2 * 0.65,
        ]
        previousSmoothedProbs = bestMatch.smoothedProbs
      } else {
        trackId = this.nextTrackId++
        smoothedBbox = raw.bbox
      }

      // Associate interacting objects (cell phone, book, laptop) with this person
      const associatedObjects = []
      for (const obj of detectedObjects) {
        const [ox1, oy1, ox2, oy2] = obj.bbox
        const oCx = (ox1 + ox2) / 2
        const oCy = (oy1 + oy2) / 2

        const insidePerson = oCx >= bx1 - vw * 0.15 && oCx <= bx2 + vw * 0.15 &&
                             oCy >= by1 - vh * 0.10 && oCy <= by2 + vh * 0.20

        if (insidePerson) {
          associatedObjects.push(obj)
        }
      }

      // Compute multi-cue behaviour probabilities
      const behaviourResult = this._computeClassProbabilities(
        smoothedBbox,
        raw.keypoints,
        associatedObjects,
        trackId,
        vw,
        vh
      )

      // Temporal exponential moving average for probabilities (reduces flicker)
      const smoothedProbs = {}
      if (previousSmoothedProbs) {
        BEHAVIOUR_CLASSES.forEach(cls => {
          const prev = previousSmoothedProbs[cls] || 0
          const curr = behaviourResult.probabilities[cls] || 0
          smoothedProbs[cls] = Math.round((prev * 0.25 + curr * 0.75) * 1000) / 1000
        })
      } else {
        Object.assign(smoothedProbs, behaviourResult.probabilities)
      }

      // Determine the smoothed winner
      let winClass = behaviourResult.finalClass
      let winProb = behaviourResult.confidence
      let maxP = 0
      for (const [cls, p] of Object.entries(smoothedProbs)) {
        if (p > maxP) {
          maxP = p
          winClass = cls
          winProb = p
        }
      }

      updatedTracks.push({
        id: trackId,
        bbox: smoothedBbox,
        person_score: Math.round(raw.score * 100) / 100,
        class_name: winClass,
        confidence: winProb,
        probabilities: smoothedProbs,
        objects: associatedObjects.map(o => ({
          class: o.class,
          score: Math.round(o.score * 100) / 100,
        })),
        poseInfo: behaviourResult.poseInfo,
        smoothedProbs,
        lastSeen: now,
      })
    }

    this.tracks = updatedTracks

    const detections = this.tracks.map(t => ({
      track_id: t.id,
      person_score: t.person_score,
      class_name: t.class_name,
      confidence: t.confidence,
      bbox: t.bbox,
      probabilities: t.probabilities,
      objects: t.objects,
      poseInfo: t.poseInfo,
    }))

    return {
      detections,
      person_count: detections.length,
      width: vw,
      height: vh,
      inference_ms: Math.max(10, Math.round(performance.now() - t0)),
      objects: detectedObjects,
      pipeline_version: 'Multi-Model v3.1 (COCO-SSD + MoveNet + Kinematic Fusion)',
    }
  }
}
