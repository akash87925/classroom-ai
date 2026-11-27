/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        base: '#080D0A',
        surface: '#101A13',
        card: '#142019',
        'card-alt': '#17241C',
        primary: '#16A34A',
        emerald: '#10B981',
        light: '#86EFAC',
        ink: '#FFFFFF',
        muted: '#A7B5AA',
        line: '#26382C',
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'Segoe UI', 'sans-serif'],
        display: ['Sora', 'Inter', 'system-ui', 'sans-serif'],
      },
      boxShadow: {
        glow: '0 0 24px rgba(16, 185, 129, 0.28)',
        'glow-sm': '0 0 14px rgba(16, 185, 129, 0.22)',
        'glow-lg': '0 0 60px rgba(16, 185, 129, 0.22)',
        card: '0 18px 40px -24px rgba(0, 0, 0, 0.85)',
      },
      // Extra opacity steps used by the design system's translucent surfaces
      // and badges (e.g. bg-emerald/12, border-emerald/35).
      opacity: {
        8: '0.08',
        12: '0.12',
        15: '0.15',
        18: '0.18',
        22: '0.22',
        35: '0.35',
        45: '0.45',
        55: '0.55',
        65: '0.65',
        85: '0.85',
      },
      backgroundImage: {
        'grid-glow':
          'radial-gradient(circle at 50% 0%, rgba(16,185,129,0.16), transparent 55%)',
        'brand-gradient': 'linear-gradient(135deg, #16A34A 0%, #10B981 55%, #86EFAC 120%)',
        'card-gradient': 'linear-gradient(150deg, #142019 0%, #101A13 100%)',
      },
      keyframes: {
        float: {
          '0%, 100%': { transform: 'translateY(0px)' },
          '50%': { transform: 'translateY(-14px)' },
        },
        pulseGlow: {
          '0%, 100%': { opacity: '0.5' },
          '50%': { opacity: '1' },
        },
        shimmer: {
          '100%': { transform: 'translateX(100%)' },
        },
      },
      animation: {
        float: 'float 6s ease-in-out infinite',
        'pulse-glow': 'pulseGlow 2.4s ease-in-out infinite',
        shimmer: 'shimmer 1.6s infinite',
      },
    },
  },
  plugins: [],
}
