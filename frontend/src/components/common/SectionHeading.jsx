import { motion } from 'framer-motion'

export default function SectionHeading({ eyebrow, title, description, align = 'center', className = '' }) {
  const alignment =
    align === 'left' ? 'text-left items-start' : 'text-center items-center mx-auto'
  return (
    <motion.div
      initial={{ opacity: 0, y: 24 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.4 }}
      transition={{ duration: 0.5 }}
      className={`flex max-w-3xl flex-col ${alignment} ${className}`}
    >
      {eyebrow && (
        <span className="mb-3 inline-flex items-center gap-2 rounded-full border border-emerald/30 bg-emerald/10 px-3.5 py-1.5 text-xs font-semibold uppercase tracking-widest text-light">
          {eyebrow}
        </span>
      )}
      <h2 className="text-3xl font-800 text-ink sm:text-4xl">{title}</h2>
      {description && <p className="mt-4 text-[1rem] leading-relaxed text-muted">{description}</p>}
    </motion.div>
  )
}
