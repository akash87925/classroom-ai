import Navbar from '../components/layout/Navbar.jsx'
import Footer from '../components/layout/Footer.jsx'
import Hero from '../components/landing/Hero.jsx'
import About from '../components/landing/About.jsx'
import Features from '../components/landing/Features.jsx'
import Services from '../components/landing/Services.jsx'
import HowItWorks from '../components/landing/HowItWorks.jsx'
import Stats from '../components/landing/Stats.jsx'
import Trust from '../components/landing/Trust.jsx'
import CallToAction from '../components/landing/CallToAction.jsx'

export default function Home() {
  return (
    <div className="min-h-screen bg-base">
      <Navbar />
      <main>
        <Hero />
        <About />
        <Features />
        <Services />
        <HowItWorks />
        <Stats />
        <Trust />
        <CallToAction />
      </main>
      <Footer />
    </div>
  )
}
