import { motion } from 'framer-motion'
import { CheckCircle2 } from 'lucide-react'
import SectionHeading from '../common/SectionHeading.jsx'

const BENEFITS = [
  'Detects and tracks multiple students simultaneously with persistent IDs',
  'Uses an eight-class checkpoint; unsupported or uncertain results remain unknown',
  'Turns raw video into structured, queryable analytics',
  'Runs entirely on-premise with no cloud biometric transmission',
]

// Realistic classroom scene generated via the workspace text-to-image service.
const ABOUT_IMAGE =
  'https://coresg-normal.trae.ai/api/ide/v1/text_to_image?prompt=' +
  encodeURIComponent(
    'Realistic modern university classroom, diverse students seated at desks taking notes, ' +
      'bright natural light, clean minimal interior, shallow depth of field, professional editorial photography, ' +
      'subtle green ambient accent lighting, high detail',
  ) +
  '&image_size=landscape_4_3'

export default function About() {
  return (
    <section id="about" className="section-pad scroll-mt-24 py-20">
      <div className="grid items-center gap-12 lg:grid-cols-2">
        <motion.div
          initial={{ opacity: 0, x: -30 }}
          whileInView={{ opacity: 1, x: 0 }}
          viewport={{ once: true, amount: 0.3 }}
          transition={{ duration: 0.5 }}
        >
          <SectionHeading
            align="left"
            eyebrow="About the project"
            title="Turning classroom video into meaningful, ethical insight"
            description="Classroom AI is a computer-vision research prototype for person tracking and visible activity estimates. It does not identify students, and its predictions require independent validation."
          />

          <ul className="mt-8 space-y-3.5">
            {BENEFITS.map((item, i) => (
              <motion.li
                key={item}
                initial={{ opacity: 0, x: -16 }}
                whileInView={{ opacity: 1, x: 0 }}
                viewport={{ once: true }}
                transition={{ duration: 0.35, delay: i * 0.08 }}
                className="flex items-start gap-3 text-sm text-muted"
              >
                <CheckCircle2 className="mt-0.5 h-4.5 w-4.5 shrink-0 text-emerald" />
                <span>{item}</span>
              </motion.li>
            ))}
          </ul>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, x: 30 }}
          whileInView={{ opacity: 1, x: 0 }}
          viewport={{ once: true, amount: 0.3 }}
          transition={{ duration: 0.5 }}
          className="relative"
        >
          <div className="absolute -inset-4 rounded-[2rem] bg-gradient-to-tr from-primary/20 via-emerald/10 to-transparent blur-2xl" />
          <div className="relative overflow-hidden rounded-3xl border border-line">
            <img
              src={ABOUT_IMAGE}
              alt="Students seated in a modern classroom"
              loading="lazy"
              className="h-72 w-full object-cover sm:h-96"
            />
            <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-base via-base/20 to-transparent" />
            <span className="absolute bottom-5 left-5 rounded-full border border-line bg-base/80 px-3 py-1.5 text-[11px] font-semibold text-muted backdrop-blur">
              Illustrative image · no detection overlay
            </span>
          </div>
        </motion.div>
      </div>
    </section>
  )
}
