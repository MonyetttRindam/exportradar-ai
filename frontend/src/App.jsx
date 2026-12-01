import React, { useEffect, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import {
  Activity,
  Compass,
  Globe2,
  Home,
  Landmark,
  Moon,
  Sliders,
  Store,
  Sun,
  TrendingUp,
} from 'lucide-react'
import AnimatedNumber from './components/AnimatedNumber'
import LandingHero from './components/LandingHero'
import OverviewTab from './components/OverviewTab'
import ForecastTab from './components/ForecastTab'
import RadarTab from './components/RadarTab'
import SimulatorTab from './components/SimulatorTab'
import { apiFetch, fmtNum, fmtUSD } from './utils/format'

const TABS = [
  { id: 'overview', label: '1. Ringkasan & Peta Dunia', icon: Globe2 },
  { id: 'forecast', label: '2. Proyeksi & Risiko Exit', icon: TrendingUp },
  { id: 'radar', label: '3. Radar Peluang Pasar', icon: Compass },
  { id: 'simulator', label: '4. Simulasi Kebijakan (ML)', icon: Sliders },
]

export default function App() {
  const [darkMode, setDarkMode] = useState(false)
  const [view, setView] = useState('landing')
  const [activeTab, setActiveTab] = useState('overview')
  const [persona, setPersona] = useState('umkm')
  const [country, setCountry] = useState('IDN')

  const [health, setHealth] = useState(null)
  const [countries, setCountries] = useState([])
  const [overview, setOverview] = useState(null)
  const [radarDeepFilter, setRadarDeepFilter] = useState(null)
  const [simHs6, setSimHs6] = useState('090111')

  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode)
  }, [darkMode])

  useEffect(() => {
    apiFetch('/api/health').then(setHealth).catch(() => {})
    apiFetch('/api/countries')
      .then((res) => setCountries(res.items || []))
      .catch(() => {})
  }, [])

  useEffect(() => {
    let active = true
    apiFetch(`/api/overview?country=${country}&persona=${persona}`)
      .then((res) => {
        if (active) setOverview(res)
      })
      .catch(() => {})
    return () => {
      active = false
    }
  }, [country, persona])

  const handleEnter = (selectedPersona) => {
    setPersona(selectedPersona)
    setCountry('IDN')
    setView('dashboard')
  }

  const handleSelectDestination = (iso3, hs6) => {
    setRadarDeepFilter({ importer: iso3, hs6: hs6 || null })
    setActiveTab('radar')
  }

  const handleOpenRadarForHs6 = (hs6) => {
    setRadarDeepFilter({ hs6, importer: null })
    setActiveTab('radar')
  }

  const handleOpenSimForHs6 = (hs6) => {
    setSimHs6(hs6)
    setActiveTab('simulator')
  }

  return (
    <AnimatePresence mode="wait">
      {view === 'landing' ? (
        <motion.div
          key="landing"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0, y: -12 }}
          transition={{ duration: 0.3 }}
        >
          <button
            onClick={() => setDarkMode((d) => !d)}
            className="fixed top-4 right-4 z-50 p-2 rounded-lg bg-white/15 hover:bg-white/25 text-white border border-white/20 backdrop-blur-md cursor-pointer"
            title="Ganti Mode Gelap / Terang"
          >
            {darkMode ? <Sun className="w-4 h-4 text-amber-300" /> : <Moon className="w-4 h-4 text-slate-100" />}
          </button>
          <LandingHero onEnter={handleEnter} health={health} />
        </motion.div>
      ) : (
        <motion.div
          key="dashboard"
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.3 }}
          className="min-h-screen bg-gov-grid pb-12"
        >
          {/* Sticky Official Institutional Top Bar */}
          <header className="sticky top-0 z-40 shadow-sm">
            {/* Accent Top Stripe */}
            <div className="h-1 w-full bg-gradient-to-r from-[#0b2247] via-[#1d4ed8] to-[#d97706]" />

            {/* Deep Diplomatic Navy Primary Header */}
            <div className="bg-[#0b2247] text-white">
              <div className="max-w-[1440px] mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
                {/* Brand & Institutional Emblem */}
                <div className="flex items-center gap-3">
                  <button
                    onClick={() => setView('landing')}
                    className="w-9 h-9 rounded-lg bg-white/10 border border-amber-400/50 text-amber-300 flex items-center justify-center hover:bg-white/20 transition-colors cursor-pointer"
                    title="Kembali ke Beranda Portal"
                  >
                    <Landmark className="w-5 h-5" />
                  </button>
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="font-extrabold text-sm sm:text-base tracking-tight text-white">
                        ExportRadar AI
                      </span>
                      <span className="hidden sm:inline-flex items-center gap-1 text-[10px] font-mono-num px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-400/30 font-semibold">
                        <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                        {health?.ml_loaded ? 'LIVE ML AKTIF' : 'SATU DATA API'}
                      </span>
                    </div>
                    <div className="text-[11px] text-slate-300">
                      Portal Intelijen Ekspor &amp; Peluang Pasar · BACI HS17 · CEPII · WDI
                    </div>
                  </div>
                </div>

                {/* Right Controls: Dual Mode Switcher + Country Picker + Theme */}
                <div className="flex flex-wrap items-center gap-2.5">
                  <div className="inline-flex p-1 rounded-lg bg-white/10 border border-white/15 text-xs relative">
                    {[
                      { id: 'umkm', label: 'Mode UMKM', icon: Store },
                      { id: 'macro', label: 'Mode Makro', icon: Globe2 },
                    ].map((p) => {
                      const active = persona === p.id
                      return (
                        <button
                          key={p.id}
                          onClick={() => {
                            setPersona(p.id)
                            if (p.id === 'umkm') setCountry('IDN')
                          }}
                          className={`relative px-3 py-1.5 rounded-md font-bold inline-flex items-center gap-1.5 transition-colors cursor-pointer z-10 ${
                            active ? 'text-[#0b2247]' : 'text-slate-200 hover:text-white'
                          }`}
                        >
                          {active && (
                            <motion.span
                              layoutId="govPersonaPill"
                              transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                              className="absolute inset-0 rounded-md -z-10 bg-white shadow-xs"
                            />
                          )}
                          <p.icon className="w-3.5 h-3.5" />
                          {p.label}
                        </button>
                      )
                    })}
                  </div>

                  <select
                    value={country}
                    onChange={(e) => setCountry(e.target.value)}
                    className="text-xs font-semibold px-3 py-2 rounded-lg bg-white/10 border border-white/20 text-white max-w-[185px] focus:outline-none"
                    title="Pilih Negara Eksportir (226 Negara BACI)"
                  >
                    <option value="IDN" className="text-slate-900">Indonesia (IDN)</option>
                    {countries
                      .filter((c) => c.iso3 !== 'IDN')
                      .slice(0, 60)
                      .map((c) => (
                        <option key={c.iso3} value={c.iso3} className="text-slate-900">
                          {c.name} ({c.iso3}) · ${c.actual_2024_b}B
                        </option>
                      ))}
                  </select>

                  <button
                    onClick={() => setDarkMode((d) => !d)}
                    className="p-2 rounded-lg bg-white/10 border border-white/20 hover:bg-white/20 text-white cursor-pointer"
                    title="Ganti Mode Terang / Gelap"
                  >
                    {darkMode ? <Sun className="w-4 h-4 text-amber-300" /> : <Moon className="w-4 h-4 text-slate-100" />}
                  </button>

                  <button
                    onClick={() => setView('landing')}
                    className="p-2 rounded-lg bg-white/10 border border-white/20 hover:bg-white/20 text-white cursor-pointer"
                    title="Beranda Portal"
                  >
                    <Home className="w-4 h-4" />
                  </button>
                </div>
              </div>
            </div>

            {/* Clean White/Surface Secondary Navigation Bar */}
            <div className="bg-[var(--bg-surface-solid)] border-b border-[var(--border-subtle)]">
              <div className="max-w-[1440px] mx-auto px-4 sm:px-6 flex items-center gap-1 overflow-x-auto">
                {TABS.map((t) => {
                  const active = activeTab === t.id
                  return (
                    <button
                      key={t.id}
                      onClick={() => setActiveTab(t.id)}
                      className={`relative px-4 py-3 text-xs font-bold inline-flex items-center gap-1.5 shrink-0 transition-colors cursor-pointer ${
                        active
                          ? 'text-[#0b2247] dark:text-cyan-400'
                          : 'text-[var(--text-secondary)] hover:text-[#0b2247] dark:hover:text-white'
                      }`}
                    >
                      <t.icon className="w-3.5 h-3.5" />
                      <span>{t.label}</span>
                      {active && (
                        <motion.span
                          layoutId="govActiveTabUnderline"
                          transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                          className="absolute left-0 right-0 bottom-0 h-[3px] rounded-t-full bg-[#1d4ed8] dark:bg-cyan-400"
                        />
                      )}
                    </button>
                  )
                })}
              </div>
            </div>
          </header>

          {/* Main Dashboard Workspace */}
          <main className="max-w-[1440px] mx-auto px-4 sm:px-6 pt-5 space-y-5">
            {/* Executive KPI Strip (Institutional Top-Accent Cards) */}
            <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
              <div className="gov-card gov-card-hover rounded-xl p-4 border-t-[3px] border-t-[#0b2247] dark:border-t-sky-400 space-y-1">
                <div className="flex items-center justify-between text-xs font-medium text-[var(--text-secondary)]">
                  <span>
                    Realisasi Ekspor {overview?.country_name || country} 2024 ({persona === 'umkm' ? 'UMKM' : 'Total'})
                  </span>
                  <span className="font-mono-num text-[11px] font-bold px-2 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-[#0b2247] dark:text-slate-200">
                    {fmtNum(overview?.kpi?.total_hs6 || 0)} HS6
                  </span>
                </div>
                <div className="text-2xl font-extrabold text-[#0b2247] dark:text-white">
                  <AnimatedNumber value={overview?.kpi?.actual_2024_usd || 0} formatter={fmtUSD} />
                </div>
                <div className="text-[11px] text-[var(--text-muted)]">
                  Total nasional: ${overview?.kpi?.full_2024_b?.toFixed(2) || '0.00'}B · BACI V202601
                </div>
              </div>

              <div className="gov-card gov-card-hover rounded-xl p-4 border-t-[3px] border-t-[#1d4ed8] dark:border-t-cyan-400 space-y-1">
                <div className="flex items-center justify-between text-xs font-medium text-[var(--text-secondary)]">
                  <span>Proyeksi 2025 (Risk-Adjusted)</span>
                  <span className="font-mono-num text-[11px] font-bold px-2 py-0.5 rounded bg-blue-50 dark:bg-cyan-500/20 text-[#1d4ed8] dark:text-cyan-300">
                    WAPE 17.83%
                  </span>
                </div>
                <div className="text-2xl font-extrabold text-[#1d4ed8] dark:text-cyan-400">
                  <AnimatedNumber value={overview?.kpi?.pred_2025_exp_usd || 0} formatter={fmtUSD} />
                </div>
                <div className="text-[11px] text-[var(--text-muted)]">
                  Rata-rata Survival {overview?.kpi?.avg_survival_pct || 0}% · {overview?.kpi?.at_risk_count || 0} produk berisiko
                </div>
              </div>

              <div className="gov-card gov-card-hover rounded-xl p-4 border-t-[3px] border-t-[#047857] dark:border-t-emerald-400 space-y-1">
                <div className="flex items-center justify-between text-xs font-medium text-[var(--text-secondary)]">
                  <span>Potensi Belum Tergarap (Top 100)</span>
                  <span className="font-mono-num text-[11px] font-bold px-2 py-0.5 rounded bg-emerald-50 dark:bg-emerald-500/20 text-[#047857] dark:text-emerald-300">
                    {persona === 'umkm' ? 'UMKM Strategis' : 'Strategis'}
                  </span>
                </div>
                <div className="text-2xl font-extrabold text-[#047857] dark:text-emerald-400">
                  <AnimatedNumber value={overview?.kpi?.top100_gap_usd || 0} formatter={fmtUSD} />
                </div>
                <div className="text-[11px] text-[var(--text-muted)]">
                  {fmtNum(overview?.kpi?.strategic_candidates || 0)} koridor strategis di {overview?.kpi?.target_countries || 0} negara
                </div>
              </div>

              <div className="gov-card gov-card-hover rounded-xl p-4 border-t-[3px] border-t-[#d97706] space-y-1">
                <div className="flex items-center justify-between text-xs font-medium text-[var(--text-secondary)]">
                  <span>Audit Keandalan 2 Model</span>
                  <span className="inline-flex items-center gap-1 font-mono-num text-[11px] font-bold px-2 py-0.5 rounded bg-amber-50 dark:bg-amber-500/20 text-[#b45309] dark:text-amber-300">
                    <Activity className="w-3 h-3" /> Terverifikasi
                  </span>
                </div>
                <div className="text-2xl font-extrabold font-mono-num text-[#0b2247] dark:text-white">
                  R² 0.841 <span className="text-sm font-normal text-[var(--text-muted)]">/ 0.630</span>
                </div>
                <div className="text-[11px] text-[var(--text-muted)]">
                  Model 1 (5-Fold) · Survival AUC 0.929 · Gravity OOT 2024
                </div>
              </div>
            </section>

            {/* Active Tab Content */}
            <AnimatePresence mode="wait">
              {activeTab === 'overview' && (
                <OverviewTab
                  key="overview"
                  overview={overview}
                  persona={persona}
                  country={country}
                  onSelectDestination={handleSelectDestination}
                />
              )}
              {activeTab === 'forecast' && (
                <ForecastTab
                  key="forecast"
                  country={country}
                  persona={persona}
                  shapGlobal={overview?.shap_global || []}
                  onOpenRadarForHs6={handleOpenRadarForHs6}
                  onOpenSimForHs6={handleOpenSimForHs6}
                />
              )}
              {activeTab === 'radar' && (
                <RadarTab
                  key="radar"
                  persona={persona}
                  initialFilter={radarDeepFilter}
                  onClearInitialFilter={() => setRadarDeepFilter(null)}
                  onOpenSimForHs6={handleOpenSimForHs6}
                />
              )}
              {activeTab === 'simulator' && (
                <SimulatorTab
                  key="simulator"
                  country={country}
                  initialHs6={simHs6}
                  onMlLoaded={(ready) => setHealth((h) => (h ? { ...h, ml_loaded: ready } : h))}
                />
              )}
            </AnimatePresence>
          </main>

          {/* Subtle Institutional Footer */}
          <footer className="max-w-[1440px] mx-auto px-4 sm:px-6 pt-8 mt-6 border-t border-[var(--border-subtle)] flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--text-muted)]">
            <span>ExportRadar AI · Sistem Analitik Perdagangan &amp; Identifikasi Peluang Pasar Nasional</span>
            <span className="font-mono-num">Data: CEPII BACI HS17 V202601 (2017–2024) · CEPII Gravity V202211 · World Bank WDI</span>
          </footer>
        </motion.div>
      )}
    </AnimatePresence>
  )
}
