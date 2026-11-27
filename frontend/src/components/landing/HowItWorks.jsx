import { motion } from 'framer-motion'
import SectionHeading from '../common/SectionHeading.jsx'

const STEPS = [
  {
    step: '01',
    title: 'Capture',
    body: 'Connect a webcam for live monitoring or upload a recorded lecture file. Raw video is processed in memory.',
  },
  {
    step: '02',
    title: 'Detect & Track',
    body: 'Person detections are associated by ByteTrack; IDs are temporary technical identifiers, not student identities.',
  },
  {
    step: '03',
    title: 'Classify',
    body: 'The available trained classes are smoothed per track. Unsupported or low-score predictions are shown as UNKNOWN.',
  },
  {
    step: '04',
    title: 'Analyse & Govern',
    body: 'Observations are stored as anonymised metadata and surfaced as live KPIs, charts and reports.',
  },
]

export default function HowItWorks() {
  return (
    <section id="how-it-works" className="section-pad scroll-mt-24 py-20">
      <SectionHeading
        eyebrow="How it works"
        title="From raw video to responsible insight"
        description="A four-stage research pipeline; activity scores are model outputs and require validation."
      />

      <div className="relative mt-14">
        {/* connector line */}
        <div className="absolute left-6 top-0 hidden h-full w-px bg-gradient-to-b from-emerald/50 via-line to-transparent lg:left-0 lg:top-6 lg:h-px lg:w-full lg:bg-gradient-to-r" />

        <div className="grid gap-8 lg:grid-cols-4">
          {STEPS.map((item, i) => (
            <motion.div
              key={item.step}
              initial={{ opacity: 0, y: 26 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, amount: 0.3 }}
              transition={{ duration: 0.45, delay: i * 0.1 }}
              className="relative pl-16 lg:pl-0 lg:pt-16"
            >
              <span className="absolute left-0 top-0 flex h-12 w-12 items-center justify-center rounded-xl border border-emerald/40 bg-card font-display text-sm font-800 text-light shadow-glow-sm lg:left-0">
                {item.step}
              </span>
              <h3 className="text-lg font-bold text-ink">{item.title}</h3>
              <p className="mt-2 text-sm leading-relaxed text-muted">{item.body}</p>
            </motion.div>
          ))}
        </div>
      </div>
    </section>
  )
}
