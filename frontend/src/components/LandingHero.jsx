import React from 'react'
import { motion } from 'framer-motion'
import {
  ArrowRight,
  Building2,
  CheckCircle2,
  Compass,
  Cpu,
  Globe2,
  Landmark,
  Radar,
  ShieldCheck,
  Store,
  TrendingUp,
} from 'lucide-react'

const BLIPS = [
  { x: 256, y: 94, label: 'KOR · Kopi +$7.5M', color: '#1d4ed8' },
  { x: 96, y: 118, label: 'USA · Instan +$4.1M', color: '#047857' },
  { x: 278, y: 218, label: 'JPN · Alas Kaki +$36M', color: '#1d4ed8' },
  { x: 110, y: 244, label: 'MEX · Kopi +$4.2M', color: '#b45309' },
  { x: 196, y: 72, label: 'DEU · Garmen +$21M', color: '#047857' },
]

export default function LandingHero({ onEnter, health }) {
  const container = {
    hidden: { opacity: 0 },
    show: { opacity: 1, transition: { staggerChildren: 0.06 } },
  }
  const item = {
    hidden: { opacity: 0, y: 14 },
    show: { opacity: 1, y: 0, transition: { duration: 0.42, ease: [0.22, 1, 0.36, 1] } },
  }

  return (
    <div className="min-h-screen flex flex-col bg-gov-grid">
      {/* Official Top Ribbon Stripe */}
      <div className="h-1.5 w-full bg-gradient-to-r from-[#0b2247] via-[#1d4ed8] to-[#d97706]" />

      {/* Top Official Institutional Masthead */}
      <div className="bg-[#0b2247] text-white border-b border-white/10">
        <div className="max-w-7xl mx-auto px-5 sm:px-8 py-3.5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-white/10 border border-amber-400/50 flex items-center justify-center">
              <Landmark className="w-5 h-5 text-amber-400" />
            </div>
            <div>
              <div className="text-xs font-bold tracking-wider uppercase text-amber-300">
                Portal Intelijen Perdagangan Nasional
              </div>
              <div className="text-sm font-extrabold tracking-tight text-white">
                ExportRadar AI · Satu Data Proyeksi &amp; Peluang Ekspor
              </div>
            </div>
          </div>

          <div className="flex items-center gap-3 text-xs pr-12">
            <span className="hidden md:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-white/10 text-slate-200 border border-white/10">
              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
              Sumber: CEPII BACI HS17 · Gravity · World Bank WDI
            </span>
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-emerald-500/20 text-emerald-300 font-mono-num font-semibold border border-emerald-400/30">
              <span className="w-2 h-2 rounded-full bg-emerald-400" />
              API AKTIF
            </span>
          </div>
        </div>
      </div>

      {/* Main Executive Hero Section */}
      <div className="flex-1 flex items-center">
        <div className="max-w-7xl mx-auto px-5 sm:px-8 py-10 w-full">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-center">
            {/* Left Institutional Narrative & Dual Portal Cards */}
            <motion.div
              variants={container}
              initial="hidden"
              animate="show"
              className="lg:col-span-7 space-y-6"
            >
              <motion.div
                variants={item}
                className="inline-flex items-center gap-2 px-3 py-1.5 rounded-md bg-blue-50 dark:bg-blue-950/60 border border-blue-200 dark:border-blue-800 text-xs font-semibold text-[#0b2247] dark:text-blue-200"
              >
                <Building2 className="w-3.5 h-3.5 text-blue-700 dark:text-cyan-400" />
                <span>Sistem Pendukung Keputusan Ekspor &amp; Hilirisasi (2017–2025)</span>
              </motion.div>

              <motion.div variants={item} className="space-y-3">
                <h1 className="text-3xl sm:text-5xl font-extrabold tracking-tight leading-[1.12] text-[#0b2247] dark:text-white">
                  Pemetaan Nilai Ekspor &amp;{' '}
                  <span className="text-[#1d4ed8] dark:text-cyan-400">
                    Peluang Pasar Global
                  </span>{' '}
                  Berbasis Machine Learning
                </h1>
                <p className="text-sm sm:text-base text-[var(--text-secondary)] max-w-2xl leading-relaxed">
                  Menganalisis <strong className="text-[var(--text-primary)]">89,2 juta transaksi perdagangan bilateral</strong> untuk
                  memprediksi nilai ekspor 2025, mendeteksi dini risiko <em>market exit</em>, dan merekomendasikan negara tujuan
                  strategis bagi eksportir UMKM maupun pengambil kebijakan nasional.
                </p>
              </motion.div>

              {/* Official KPI Verification Strip */}
              <motion.div variants={item} className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                {[
                  { label: 'Akurasi Model 1', value: 'R² 0.841', sub: 'WAPE 17.83% (2024)', icon: TrendingUp, accent: 'border-t-[#1d4ed8] text-[#1d4ed8] dark:text-cyan-400' },
                  { label: 'Deteksi Exit Risk', value: 'AUC 0.929', sub: 'Survival Hurdle ML', icon: ShieldCheck, accent: 'border-t-[#047857] text-[#047857] dark:text-emerald-400' },
                  { label: 'Spatial Gravity', value: 'R² 0.630', sub: 'OOT 2024 · 0 Leakage', icon: Compass, accent: 'border-t-[#0b2247] text-[#0b2247] dark:text-sky-400' },
                  { label: 'Cakupan Data', value: '226 Negara', sub: '555K Forecast · 24K Peluang', icon: Globe2, accent: 'border-t-[#d97706] text-[#b45309] dark:text-amber-400' },
                ].map((m) => (
                  <div
                    key={m.label}
                    className={`gov-card gov-card-hover hover:-translate-y-0.5 rounded-xl p-3.5 border-t-[3px] space-y-1 ${m.accent.split(' ')[0]}`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-medium text-[var(--text-muted)]">{m.label}</span>
                      <m.icon className={`w-3.5 h-3.5 ${m.accent.split(' ').slice(1).join(' ')}`} />
                    </div>
                    <div className={`text-lg font-extrabold font-mono-num ${m.accent.split(' ').slice(1).join(' ')}`}>
                      {m.value}
                    </div>
                    <div className="text-[11px] text-[var(--text-secondary)] truncate">{m.sub}</div>
                  </div>
                ))}
              </motion.div>

              {/* Two Authoritative Portal Entry Cards */}
              <motion.div variants={item} className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-1">
                <button
                  onClick={() => onEnter('umkm')}
                  className="text-left group gov-card gov-card-hover hover:-translate-y-1 rounded-xl p-5 border-l-4 border-l-[#047857] cursor-pointer space-y-2.5"
                >
                  <div className="flex items-center justify-between">
                    <span className="inline-flex items-center gap-1.5 text-xs font-bold px-2.5 py-1 rounded-md bg-emerald-50 dark:bg-emerald-950/60 text-[#047857] dark:text-emerald-300 border border-emerald-200 dark:border-emerald-800">
                      <Store className="w-3.5 h-3.5" /> Portal UMKM &amp; Eksportir
                    </span>
                    <ArrowRight className="w-4 h-4 text-[#047857] dark:text-emerald-400 transition-transform group-hover:translate-x-1" />
                  </div>
                  <div className="text-base font-bold text-[#0b2247] dark:text-white">
                    Kurasi Komoditas Non-Tambang
                  </div>
                  <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
                    Fokus pada <strong>921 HS6</strong> &amp; <strong>3.445 koridor peluang</strong> kopi, rempah, kakao, alas kaki, fesyen, furnitur kayu/rotan &amp; perikanan.
                  </p>
                </button>

                <button
                  onClick={() => onEnter('macro')}
                  className="text-left group gov-card gov-card-hover hover:-translate-y-1 rounded-xl p-5 border-l-4 border-l-[#0b2247] dark:border-l-cyan-400 cursor-pointer space-y-2.5"
                >
                  <div className="flex items-center justify-between">
                    <span className="inline-flex items-center gap-1.5 text-xs font-bold px-2.5 py-1 rounded-md bg-blue-50 dark:bg-blue-950/60 text-[#0b2247] dark:text-cyan-300 border border-blue-200 dark:border-blue-800">
                      <Globe2 className="w-3.5 h-3.5" /> Portal Analis Kebijakan
                    </span>
                    <ArrowRight className="w-4 h-4 text-[#1d4ed8] dark:text-cyan-400 transition-transform group-hover:translate-x-1" />
                  </div>
                  <div className="text-base font-bold text-[#0b2247] dark:text-white">
                    Trade Intelligence Makro (226 Negara)
                  </div>
                  <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
                    Akses penuh seluruh <strong>4.830 HS6</strong> Indonesia, <strong>11.667 peluang strategis</strong> (termasuk energi &amp; mineral), plus komparasi global.
                  </p>
                </button>
              </motion.div>

              <motion.div variants={item} className="flex flex-wrap items-center gap-4 text-xs text-[var(--text-muted)]">
                <span className="inline-flex items-center gap-1.5">
                  <Cpu className="w-3.5 h-3.5 text-[#1d4ed8] dark:text-cyan-400" />
                  Engine Lokal: FastAPI + DuckDB · {health?.ml_loaded ? '4-Model ML Siap' : '4-Model ML Standby (Hemat RAM)'}
                </span>
              </motion.div>
            </motion.div>

            {/* Right GPU-Accelerated Institutional Radar Card (Zero SVG Sweep Repaint!) */}
            <motion.div
              initial={{ opacity: 0, scale: 0.96 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
              className="lg:col-span-5 flex items-center justify-center"
            >
              <div className="relative w-full max-w-[400px] gov-card rounded-2xl p-5 space-y-3">
                <div className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-2.5">
                  <div className="flex items-center gap-2 text-xs font-bold text-[#0b2247] dark:text-white">
                    <Radar className="w-4 h-4 text-[#1d4ed8] dark:text-cyan-400" />
                    PEMANTAUAN KORIDOR STRATEGIS
                  </div>
                  <span className="text-[10px] font-mono-num font-bold px-2 py-0.5 rounded bg-emerald-50 dark:bg-emerald-950/60 text-[#047857] dark:text-emerald-300 border border-emerald-200 dark:border-emerald-800">
                    LIVE SCAN
                  </span>
                </div>

                {/* Pure GPU Conic-Gradient Rotating Radar Under Static Vector Overlay */}
                <div className="relative w-full aspect-[360/340] flex items-center justify-center overflow-hidden rounded-xl">
                  {/* GPU-Composited Rotating Sweep Disc */}
                  <div
                    className="pointer-events-none absolute w-[86%] aspect-square rounded-full animate-radar-spin"
                    style={{
                      background:
                        'conic-gradient(from 0deg, rgba(29,78,216,0.22) 0deg, rgba(29,78,216,0.06) 55deg, transparent 75deg, transparent 360deg)',
                    }}
                  />

                  <svg viewBox="0 0 360 340" className="w-full h-full relative z-10 gpu-layer">
                    {[46, 88, 130, 158].map((r) => (
                      <circle
                        key={r}
                        cx="180"
                        cy="170"
                        r={r}
                        fill="none"
                        stroke="var(--border-subtle)"
                        strokeWidth="1.1"
                        strokeDasharray={r === 130 ? '4 4' : undefined}
                      />
                    ))}
                    <line x1="20" y1="170" x2="340" y2="170" stroke="var(--border-subtle)" />
                    <line x1="180" y1="12" x2="180" y2="328" stroke="var(--border-subtle)" />

                    {/* Crisp static curved arcs (zero CPU dash repaint) */}
                    {BLIPS.map((b) => (
                      <path
                        key={b.label}
                        d={`M180,170 Q${(180 + b.x) / 2},${(170 + b.y) / 2 - 22} ${b.x},${b.y}`}
                        fill="none"
                        stroke={b.color}
                        strokeWidth="1.6"
                        strokeOpacity="0.58"
                        strokeDasharray="4 4"
                      />
                    ))}

                    {/* Center Hub: Indonesia (single smooth GPU pulse) */}
                    <circle cx="180" cy="170" r="12" fill="rgba(29,78,216,0.18)" className="animate-pulse-ring" />
                    <circle cx="180" cy="170" r="7" fill="#0b2247" stroke="#d97706" strokeWidth="2.2" />
                    <text x="180" y="193" textAnchor="middle" fontSize="9.5" fontWeight="800" fill="var(--text-primary)">
                      INDONESIA HUB
                    </text>

                    {/* Target Blips */}
                    {BLIPS.map((b) => (
                      <g key={b.label}>
                        <circle cx={b.x} cy={b.y} r="4.8" fill={b.color} stroke="#ffffff" strokeWidth="1.5" />
                        <rect
                          x={b.x > 180 ? b.x - 108 : b.x - 4}
                          y={b.y - 24}
                          width="112"
                          height="18"
                          rx="4"
                          fill="var(--bg-surface-solid)"
                          stroke="var(--border-subtle)"
                        />
                        <text
                          x={b.x > 180 ? b.x - 52 : b.x + 52}
                          y={b.y - 12}
                          textAnchor="middle"
                          fontSize="8.8"
                          fontWeight="700"
                          fill="var(--text-primary)"
                        >
                          {b.label}
                        </text>
                      </g>
                    ))}
                  </svg>
                </div>

                <div className="flex items-center justify-between text-[11px] font-mono-num text-[var(--text-secondary)] border-t border-[var(--border-subtle)] pt-2.5">
                  <span>Spatial Structural Gravity V2</span>
                  <span className="font-bold text-[#047857] dark:text-emerald-400">24.349 Koridor Terindeks</span>
                </div>
              </div>
            </motion.div>
          </div>
        </div>
      </div>
    </div>
  )
}
