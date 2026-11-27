import { motion } from 'framer-motion'
import { Camera, Film, LineChart, FlaskConical, Lock, Plug } from 'lucide-react'
import SectionHeading from '../common/SectionHeading.jsx'

const SERVICES = [
  {
    icon: Camera,
    title: 'Live Monitoring',
    body: 'Start a webcam session with live bounding boxes, behaviour labels and continuous logging.',
  },
  {
    icon: Film,
    title: 'Recorded Video Analysis',
    body: 'Process lecture recordings in batches and export annotated review copies.',
  },
  {
    icon: LineChart,
    title: 'Behaviour Reporting',
    body: 'Generate distribution, group and temporal reports for research documentation.',
  },
  {
    icon: FlaskConical,
    title: 'Model Evaluation',
    body: 'Validate checkpoints and review precision, recall and mAP against your dataset.',
  },
  {
    icon: Lock,
    title: 'Privacy Governance',
    body: 'Retention windows, one-click purge and zero-biometric guarantees by default.',
  },
  {
    icon: Plug,
    title: 'REST Integration',
    body: 'A documented FastAPI surface lets you embed analytics into other institutional tools.',
  },
]

export default function Services() {
  return (
    <section id="services" className="section-pad scroll-mt-24 py-20">
      <SectionHeading
        eyebrow="Services"
        title="A complete classroom vision workflow"
        description="Purpose-built modules that cover capture, analysis, reporting and governance end to end."
      />

      <div className="mt-12 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
        {SERVICES.map((service, i) => (
          <motion.div
            key={service.title}
            initial={{ opacity: 0, y: 24 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, amount: 0.25 }}
            transition={{ duration: 0.4, delay: i * 0.06 }}
            className="glass group flex gap-4 p-5 transition-all duration-300 hover:-translate-y-1 hover:border-emerald/40 hover:shadow-glow-sm"
          >
            <span className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-primary to-emerald text-[#04120A] shadow-glow-sm">
              <service.icon className="h-5 w-5" />
            </span>
            <div>
              <h3 className="text-[1rem] font-bold text-ink">{service.title}</h3>
              <p className="mt-1 text-sm leading-relaxed text-muted">{service.body}</p>
            </div>
          </motion.div>
        ))}
      </div>
    </section>
  )
}
