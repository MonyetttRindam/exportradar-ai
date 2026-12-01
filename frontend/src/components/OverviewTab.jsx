import React, { useState } from 'react'
import { motion } from 'framer-motion'
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Award, BarChart3, Layers, TrendingUp } from 'lucide-react'
import WorldTradeMap from './WorldTradeMap'

function GovTooltip({ active, payload, label, suffix = '' }) {
  if (!active || !payload?.length) return null
  return (
    <div className="gov-card rounded-lg px-3 py-2 text-xs">
      <div className="font-mono-num font-bold text-[var(--text-primary)] mb-1">{label}</div>
      {payload.map((p) => (
        <div key={p.dataKey} className="flex items-center justify-between gap-4 font-mono-num">
          <span style={{ color: p.color }} className="font-medium">{p.name}:</span>
          <span className="font-bold text-[var(--text-primary)]">
            {p.value}
            {suffix}
          </span>
        </div>
      ))}
    </div>
  )
}

export default function OverviewTab({ overview, persona, country, onSelectDestination }) {
  const [cvMetric, setCvMetric] = useState('r2')

  if (!overview) {
    return (
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 animate-pulse">
        <div className="lg:col-span-12 h-[380px] rounded-xl gov-card" />
        <div className="lg:col-span-7 h-[280px] rounded-xl gov-card" />
        <div className="lg:col-span-5 h-[280px] rounded-xl gov-card" />
      </div>
    )
  }

  const macroData = [
    ...(overview.macro_series || []).map((m) => ({
      year: String(m.year),
      aktual: m.trade_b,
      proyeksi: m.year === 2024 ? m.trade_b : null,
    })),
    {
      year: '2025*',
      aktual: null,
      proyeksi: overview.kpi.full_2025_exp_b,
    },
  ]

  const maxSector = Math.max(...(overview.sectors || []).map((s) => s.actual_2024_b), 0.01)

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3 }}
      className="space-y-5"
    >
      {/* Interactive World Trade Map */}
      <WorldTradeMap persona={persona} onSelectDestination={onSelectDestination} />

      {/* Row 2: Macro Trajectory + Top 8 Sectors */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-7 gov-card rounded-xl p-5 space-y-3">
          <div className="flex items-center justify-between flex-wrap gap-2 border-b border-[var(--border-subtle)] pb-2.5">
            <div>
              <div className="flex items-center gap-2">
                <TrendingUp className="w-4 h-4 text-[#1d4ed8] dark:text-cyan-400" />
                <h3 className="text-sm font-bold text-[#0b2247] dark:text-white">
                  Tren Realisasi Ekspor {overview.country_name} (2017–2024) &amp; Proyeksi 2025
                </h3>
              </div>
              <p className="text-xs text-[var(--text-secondary)]">
                Miliar USD ($B) · Garis putus-putus menunjukkan proyeksi Ensemble + Survival Hurdle
              </p>
            </div>
            <span className="text-xs font-mono-num px-2.5 py-1 rounded-md bg-blue-50 dark:bg-blue-950/60 text-[#1d4ed8] dark:text-cyan-300 border border-blue-200 dark:border-blue-800 font-bold">
              Proyeksi 2025*: ${overview.kpi.full_2025_exp_b.toFixed(2)}B
            </span>
          </div>

          <div className="h-[250px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={macroData} margin={{ top: 10, right: 16, left: -12, bottom: 0 }}>
                <defs>
                  <linearGradient id="govMacroGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#1d4ed8" stopOpacity={0.26} />
                    <stop offset="100%" stopColor="#1d4ed8" stopOpacity={0.01} />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke="var(--border-subtle)" strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="year" tick={{ fill: 'var(--text-muted)', fontSize: 11 }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fill: 'var(--text-muted)', fontSize: 11 }} axisLine={false} tickLine={false} tickFormatter={(v) => `$${v}B`} />
                <Tooltip content={<GovTooltip suffix="B" />} />
                <Area
                  type="monotone"
                  dataKey="aktual"
                  name="Realisasi ($B)"
                  stroke="#1d4ed8"
                  strokeWidth={2.5}
                  fill="url(#govMacroGrad)"
                  animationDuration={420}
                  dot={{ r: 4, fill: '#1d4ed8', strokeWidth: 2, stroke: '#ffffff' }}
                  activeDot={{ r: 6 }}
                />
                <Area
                  type="monotone"
                  dataKey="proyeksi"
                  name="Proyeksi 2025 ($B)"
                  stroke="#047857"
                  strokeWidth={2.5}
                  strokeDasharray="6 4"
                  fill="none"
                  animationDuration={420}
                  dot={{ r: 5, fill: '#047857', strokeWidth: 2, stroke: '#ffffff' }}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Top 8 HS2 Sectors */}
        <div className="lg:col-span-5 gov-card rounded-xl p-5 space-y-3">
          <div className="border-b border-[var(--border-subtle)] pb-2.5">
            <div className="flex items-center gap-2">
              <Layers className="w-4 h-4 text-[#047857] dark:text-emerald-400" />
              <h3 className="text-sm font-bold text-[#0b2247] dark:text-white">
                Top 8 Sektor HS2 ({persona === 'umkm' ? 'Kurasi UMKM' : 'Nasional'})
              </h3>
            </div>
            <p className="text-xs text-[var(--text-secondary)]">
              Realisasi 2024 &rarr; Proyeksi 2025 ($B) · Indeks Keberlanjutan
            </p>
          </div>

          <div className="space-y-2.5 pt-1">
            {(overview.sectors || []).map((s, idx) => {
              const w25 = Math.min(100, (s.pred_2025_b / maxSector) * 100)
              return (
                <div key={`${persona}-${country}-${s.hs2}`} className="space-y-1">
                  <div className="flex items-center justify-between text-xs gap-2">
                    <span className="font-semibold text-[var(--text-primary)] truncate">{s.name}</span>
                    <span className="font-mono-num text-[11px] text-[var(--text-secondary)] shrink-0">
                      ${s.actual_2024_b.toFixed(2)}B &rarr;{' '}
                      <strong className="text-[var(--text-primary)]">${s.pred_2025_b.toFixed(2)}B</strong> ·{' '}
                      <span className="font-semibold text-[#047857] dark:text-emerald-400">{s.avg_surv}%</span>
                    </span>
                  </div>
                  <div className="h-2 rounded-full bg-[var(--bg-subtle)] overflow-hidden">
                    <motion.div
                      initial={{ width: 0 }}
                      animate={{ width: `${w25}%` }}
                      transition={{ duration: 0.6, delay: idx * 0.04, ease: [0.22, 1, 0.36, 1] }}
                      className="h-full rounded-full"
                      style={{
                        background:
                          persona === 'umkm'
                            ? 'linear-gradient(90deg, #047857, #10b981)'
                            : 'linear-gradient(90deg, #0b2247, #1d4ed8)',
                      }}
                    />
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      </div>

      {/* Row 3: Validation Proof Strip */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-6 gov-card rounded-xl p-5 space-y-3">
          <div className="flex items-center justify-between flex-wrap gap-2 border-b border-[var(--border-subtle)] pb-2.5">
            <div>
              <div className="flex items-center gap-2">
                <BarChart3 className="w-4 h-4 text-[#1d4ed8] dark:text-cyan-400" />
                <h3 className="text-sm font-bold text-[#0b2247] dark:text-white">
                  Audit Akurasi 5-Fold Expanding Window — Model 1
                </h3>
              </div>
              <p className="text-xs text-[var(--text-secondary)]">
                Mengungguli Naive Baseline di 4/5 tahun uji pada WAPE USD (2024: 17.83% vs 18.00%)
              </p>
            </div>
            <div className="inline-flex rounded-lg p-0.5 bg-[var(--bg-subtle)] border border-[var(--border-subtle)] text-xs">
              {[
                { id: 'r2', label: 'R² (log1p)' },
                { id: 'wape', label: 'WAPE USD (%)' },
              ].map((b) => (
                <button
                  key={b.id}
                  onClick={() => setCvMetric(b.id)}
                  className={`px-2.5 py-1 rounded-md font-semibold transition-all cursor-pointer ${
                    cvMetric === b.id
                      ? 'bg-[#0b2247] text-white dark:bg-cyan-500 dark:text-slate-950'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                  }`}
                >
                  {b.label}
                </button>
              ))}
            </div>
          </div>

          <div className="h-[210px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={overview.cv_folds || []} margin={{ top: 10, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="var(--border-subtle)" strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="year" tick={{ fill: 'var(--text-muted)', fontSize: 11 }} axisLine={false} tickLine={false} />
                <YAxis
                  domain={cvMetric === 'r2' ? [0.76, 0.87] : [15, 31]}
                  tick={{ fill: 'var(--text-muted)', fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                  tickFormatter={(v) => (cvMetric === 'r2' ? v.toFixed(2) : `${v}%`)}
                />
                <Tooltip content={<GovTooltip suffix={cvMetric === 'wape' ? '%' : ''} />} />
                <Line
                  type="monotone"
                  dataKey={cvMetric === 'r2' ? 'ens_r2' : 'ens_wape'}
                  name="Ensemble (LGB+CB+XGB+WDI)"
                  stroke="#1d4ed8"
                  strokeWidth={2.6}
                  dot={{ r: 4.5, fill: '#1d4ed8', stroke: '#ffffff', strokeWidth: 2 }}
                />
                <Line
                  type="monotone"
                  dataKey={cvMetric === 'r2' ? 'naive_r2' : 'naive_wape'}
                  name="Naive Baseline (y_t)"
                  stroke="#94a3b8"
                  strokeWidth={2}
                  strokeDasharray="5 4"
                  dot={{ r: 3.5, fill: '#94a3b8' }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-6 gov-card rounded-xl p-5 space-y-3">
          <div className="border-b border-[var(--border-subtle)] pb-2.5">
            <div className="flex items-center gap-2">
              <Award className="w-4 h-4 text-[#b45309] dark:text-amber-400" />
              <h3 className="text-sm font-bold text-[#0b2247] dark:text-white">
                Evaluasi Out-of-Time 2024 — Model 2 Spatial Gravity
              </h3>
            </div>
            <p className="text-xs text-[var(--text-secondary)]">
              Latih 2021–2023 &rarr; Uji 2024 (500.000 pasang bilateral, 0 kebocoran · +0.0526 R² vs Baseline)
            </p>
          </div>

          <div className="space-y-3 pt-1">
            {(overview.gravity_eval || []).map((g, idx) => {
              const pct = Math.min(100, (g.OOT_2024_R2 / 0.72) * 100)
              const isBest = idx === 0
              return (
                <div key={g.Model} className="space-y-1">
                  <div className="flex items-center justify-between text-xs gap-2">
                    <span className={`truncate ${isBest ? 'font-bold text-[#0b2247] dark:text-cyan-400' : 'text-[var(--text-secondary)]'}`}>
                      {g.Model}
                    </span>
                    <span className="font-mono-num shrink-0 text-[11px] text-[var(--text-primary)]">
                      R² <strong>{g.OOT_2024_R2.toFixed(4)}</strong> · RMSE {g.OOT_2024_RMSE.toFixed(3)}
                    </span>
                  </div>
                  <div className="h-2.5 rounded-full bg-[var(--bg-subtle)] overflow-hidden">
                    <motion.div
                      initial={{ width: 0 }}
                      animate={{ width: `${pct}%` }}
                      transition={{ duration: 0.65, delay: idx * 0.06 }}
                      className="h-full rounded-full"
                      style={{
                        background: isBest
                          ? 'linear-gradient(90deg, #0b2247, #1d4ed8)'
                          : g.Model.includes('Baseline')
                          ? '#94a3b8'
                          : '#3b82f6',
                      }}
                    />
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      </div>
    </motion.div>
  )
}
