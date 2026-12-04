import { lazy, Suspense, useEffect, useState } from 'react'
import { NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { Leaf, Moon, Sun, CircleHelp } from 'lucide-react'
import { MotionConfig, motion, useReducedMotion } from 'motion/react'
import { Classifier } from './pages/Classifier'
import { useBackend } from './components/backend-state'

const Insights = lazy(() => import('./pages/Insights').then(module => ({ default: module.Insights })))
const About = lazy(() => import('./pages/About').then(module => ({ default: module.About })))

export function App() {
  const location = useLocation()
  const reduced = useReducedMotion()
  const backend = useBackend()
  const [theme, setTheme] = useState(() => {
    try { const stored = localStorage.getItem('ecosort-theme'); if (stored === 'dark' || stored === 'light') return stored } catch { /* private browsing */ }
    return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
  })
  useEffect(() => {
    document.documentElement.dataset.theme = theme
    document.documentElement.style.colorScheme = theme
    try { localStorage.setItem('ecosort-theme', theme) } catch { /* persistence unavailable */ }
  }, [theme])
  useEffect(() => {
    const label = location.pathname === '/insights' ? 'Model Insights' : location.pathname === '/about' ? 'About the Project' : 'Classifier'
    document.title = `${label} · EcoSort AI`
    window.scrollTo({ top: 0 })
  }, [location.pathname])
  return <MotionConfig reducedMotion="user">
    <a href="#main-content" className="skip-link">Skip to content</a>
    <header className="site-header"><div className="header-inner">
      <NavLink to="/" className="brand" aria-label="EcoSort AI home"><span className="brand-mark"><Leaf size={23} /></span><span>EcoSort<span className="brand-ai"> AI</span></span></NavLink>
      <nav aria-label="Main navigation"><NavLink to="/" end>Classifier</NavLink><NavLink to="/insights">Model Insights</NavLink><NavLink to="/about">About</NavLink></nav>
      <div className="header-actions"><span className={`connection ${backend.connection}`} role="status" aria-label="Backend connection status"><span aria-hidden="true" />{{ connecting: 'Connecting', connected: 'API connected', degraded: 'API degraded', disconnected: 'API disconnected' }[backend.connection]}</span>
        <button className="icon-button theme-toggle" onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')} aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}>{theme === 'light' ? <Moon size={19} /> : <Sun size={19} />}</button>
      </div>
    </div></header>
    <motion.main id="main-content" tabIndex={-1} className="page" key={location.pathname} initial={reduced ? false : { opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: .25 }}>
      <Suspense fallback={<p className="notice" role="status">Loading page…</p>}><Routes><Route path="/" element={<Classifier />} /><Route path="/insights" element={<Insights />} /><Route path="/about" element={<About />} /><Route path="*" element={<section className="empty-state"><CircleHelp size={32} /><h1>That page isn’t here.</h1><NavLink to="/" className="button primary">Return to classifier</NavLink></section>} /></Routes></Suspense>
    </motion.main>
    <footer className="site-footer"><span className="footer-brand"><Leaf size={16} /> A little clarity. A lighter footprint.</span><span>Academic research · TrashNet dataset</span><NavLink to="/about">Understand the limitations</NavLink></footer>
  </MotionConfig>
}
