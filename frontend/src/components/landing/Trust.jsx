import { motion } from 'framer-motion'
import { ShieldCheck, Lock, EyeOff, Server } from 'lucide-react'
import SectionHeading from '../common/SectionHeading.jsx'

/**
 * NOTE: The brief asked for testimonials "if genuine testimonials are
 * available". This project has no verified user testimonials, so none are
 * fabricated. Instead this section presents the project's real, verifiable
 * governance commitments, which serve the same trust-building purpose honestly.
 */
const PRINCIPLES = [
  {
    icon: EyeOff,
    title: 'No facial recognition',
    body: 'Models are trained on body posture and desk interaction only. Facial features are never extracted, compared or stored.',
  },
  {
    icon: Lock,
    title: 'Data minimisation',
    body: 'Raw footage is processed in memory and discarded. Only anonymised technical metadata reaches the database.',
  },
  {
    icon: Server,
    title: 'On-premise by default',
    body: 'Everything runs locally on your workstation with a SQLite store. No classroom data leaves the institution.',
  },
  {
    icon: ShieldCheck,
    title: 'No automated decisions',
    body: 'Estimates are for educational research. They must never be used for grading, attendance scoring or discipline.',
  },
]

export default function Trust() {
  return (
    <section className="section-pad py-20">
      <SectionHeading
        eyebrow="Trust & governance"
        title="Built for responsible educational research"
        description="Privacy and ethics are architectural decisions here, not afterthoughts."
      />

      <div className="mt-12 grid gap-5 sm:grid-cols-2">
        {PRINCIPLES.map((p, i) => (
          <motion.div
            key={p.title}
            initial={{ opacity: 0, y: 22 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, amount: 0.25 }}
            transition={{ duration: 0.4, delay: i * 0.07 }}
            className="card flex gap-4 p-6"
          >
            <span className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl border border-emerald/30 bg-emerald/10 text-emerald">
              <p.icon className="h-5 w-5" />
            </span>
            <div>
              <h3 className="text-[1rem] font-bold text-ink">{p.title}</h3>
              <p className="mt-1 text-sm leading-relaxed text-muted">{p.body}</p>
            </div>
          </motion.div>
        ))}
      </div>
    </section>
  )
}
