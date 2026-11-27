import { motion } from 'framer-motion'
import {
  ScanEye,
  Users,
  BarChart3,
  ShieldCheck,
  Cpu,
  Video,
} from 'lucide-react'
import SectionHeading from '../common/SectionHeading.jsx'

const FEATURES = [
  {
    icon: ScanEye,
    title: 'Real-Time Detection',
    body: 'A person detector and ByteTrack assign temporary IDs; the trained activity head supplies a raw score or abstains as UNKNOWN.',
  },
  {
    icon: Users,
    title: 'Multi-Student Tracking',
    body: 'ByteTrack associates both high and low confidence boxes across frames, keeping stable identities through brief occlusions.',
  },
  {
    icon: BarChart3,
    title: 'Executive Analytics',
    body: 'Distribution, group and time-series charts derived from stored observations — exportable and always backed by real data.',
  },
  {
    icon: Video,
    title: 'Video Pipeline',
    body: 'Upload recordings in MP4, AVI, MOV, MKV or WEBM, control frame sampling and review annotated playback.',
  },
  {
    icon: Cpu,
    title: 'Model Lab',
    body: 'Inspect the real PyTorch, CUDA and Ultralytics environment plus validation metrics read directly from disk.',
  },
  {
    icon: ShieldCheck,
    title: 'Privacy by Design',
    body: 'No facial recognition, no identity matching. Only anonymised technical metadata is ever persisted.',
  },
]

export default function Features() {
  return (
    <section id="features" className="section-pad scroll-mt-24 py-20">
      <SectionHeading
        eyebrow="Capabilities"
        title="A practical classroom vision workflow"
        description="A research prototype for local person tracking, cautious activity estimates and reviewable analytics."
      />

      <div className="mt-12 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
        {FEATURES.map((feature, i) => (
          <motion.article
            key={feature.title}
            initial={{ opacity: 0, y: 24 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, amount: 0.25 }}
            transition={{ duration: 0.4, delay: i * 0.06 }}
            className="card group relative overflow-hidden p-6 transition-all duration-300 hover:-translate-y-1 hover:border-emerald/45 hover:shadow-glow-sm"
          >
            <div className="pointer-events-none absolute -right-10 -top-10 h-28 w-28 rounded-full bg-emerald/10 blur-2xl transition-opacity group-hover:opacity-100 sm:opacity-0" />
            <span className="relative flex h-12 w-12 items-center justify-center rounded-xl border border-emerald/30 bg-gradient-to-br from-primary/20 to-emerald/5 text-emerald">
              <feature.icon className="h-5.5 w-5.5" />
            </span>
            <h3 className="relative mt-5 text-lg font-bold text-ink">{feature.title}</h3>
            <p className="relative mt-2 text-sm leading-relaxed text-muted">{feature.body}</p>
          </motion.article>
        ))}
      </div>
    </section>
  )
}
