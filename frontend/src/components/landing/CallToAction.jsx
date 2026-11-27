import { motion } from 'framer-motion'
import { Link } from 'react-router-dom'
import { ArrowRight } from 'lucide-react'
import Button from '../common/Button.jsx'

export default function CallToAction() {
  return (
    <section className="section-pad pb-24 pt-8">
      <motion.div
        initial={{ opacity: 0, y: 28 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, amount: 0.3 }}
        transition={{ duration: 0.5 }}
        className="relative overflow-hidden rounded-3xl border border-emerald/30 bg-gradient-to-br from-primary/25 via-emerald/10 to-transparent p-8 text-center sm:p-14"
      >
        <div className="pointer-events-none absolute -right-16 -top-16 h-56 w-56 rounded-full bg-emerald/25 blur-3xl" />
        <div className="pointer-events-none absolute -bottom-20 -left-10 h-56 w-56 rounded-full bg-primary/20 blur-3xl" />

        <h2 className="relative text-3xl font-800 text-ink sm:text-4xl">
          Ready to transform your classroom insights?
        </h2>
        <p className="relative mx-auto mt-4 max-w-xl text-[1rem] text-muted">
          Create a researcher account and start turning classroom video into structured, ethical
          analytics in minutes.
        </p>
        <div className="relative mt-8 flex flex-col items-center justify-center gap-3 sm:flex-row">
          <Link to="/register" className="w-full sm:w-auto">
            <Button variant="primary" size="lg" iconRight={ArrowRight} fullWidth>
              Get Started Free
            </Button>
          </Link>
          <Link to="/login" className="w-full sm:w-auto">
            <Button variant="secondary" size="lg" fullWidth>
              Sign In
            </Button>
          </Link>
        </div>
      </motion.div>
    </section>
  )
}
