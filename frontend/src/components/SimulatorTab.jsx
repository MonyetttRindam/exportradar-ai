import React, { useEffect, useRef, useState } from 'react'
import { motion } from 'framer-motion'
import { Cpu, Loader2, RotateCcw, Search, Zap } from 'lucide-react'
import { apiFetch, fmtPct, fmtUSD } from '../utils/format'

const PRESET_PRODUCTS = [
  { hs6: '090111', label: '090111 · Kopi Biji' },
  { hs6: '210112', label: '210112 · Kopi 3-in-1' },
  { hs6: '640399', label: '640399 · Alas Kaki' },
  { hs6: '180400', label: '180400 · Lemak Kakao' },
  { hs6: '711319', label: '711319 · Perhiasan' },
  { hs6: '270119', label: '270119 · Batubara' },
]

const SCENARIO_PRESETS = [
  {
    label: 'Ekspansi UMKM',
    vals: { delta_buyers: 12, delta_rca_pct: 20, delta_global_demand_pct: 10, delta_hhi_pct: -20, delta_imp_gdp_growth_pp: 1.0, delta_scale_pct: 15 },
  },
  {
    label: 'Boom Global',
    vals: { delta_buyers: 6, delta_rca_pct: 10, delta_global_demand_pct: 30, delta_hhi_pct: -10, delta_imp_gdp_growth_pp: 2.5, delta_scale_pct: 20 },
  },
  {
    label: 'Shock Resesi',
    vals: { delta_buyers: -8, delta_rca_pct: -15, delta_global_demand_pct: -20, delta_hhi_pct: 25, delta_imp_gdp_growth_pp: -3.0, delta_scale_pct: -15 },
  },
]

const DEFAULT_PARAMS = {
  delta_buyers: 0,
  delta_rca_pct: 0,
  delta_global_demand_pct: 0,
  delta_hhi_pct: 0,
  delta_imp_gdp_growth_pp: 0,
  delta_scale_pct: 0,
}

export default function SimulatorTab({ country, initialHs6, onMlLoaded }) {
  const [hs6, setHs6] = useState(initialHs6 || '090111')
  const [params, setParams] = useState(DEFAULT_PARAMS)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const [prodQuery, setProdQuery] = useState('')
  const [prodOptions, setProdOptions] = useState([])
  const [dropdownOpen, setDropdownOpen] = useState(false)
  const reqIdRef = useRef(0)

  useEffect(() => {
    if (initialHs6) setHs6(initialHs6)
  }, [initialHs6])

  useEffect(() => {
    if (!prodQuery.trim()) {
      setProdOptions([])
      return
    }
    const t = setTimeout(() => {
      apiFetch(`/api/forecast?country=${country}&q=${encodeURIComponent(prodQuery)}&limit=10`)
        .then((res) => setProdOptions(res.items || []))
        .catch(() => setProdOptions([]))
    }, 200)
    return () => clearTimeout(t)
  }, [prodQuery, country])

  useEffect(() => {
    const rid = ++reqIdRef.current
    const t = setTimeout(() => {
      setLoading(true)
      setError(null)
      apiFetch('/api/simulate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          country,
          hs6,
          ...params,
        }),
      })
        .then((res) => {
          if (rid !== reqIdRef.current) return
          setResult(res)
          onMlLoaded?.(true)
        })
        .catch((err) => {
          if (rid !== reqIdRef.current) return
          setError(err.message)
        })
        .finally(() => {
          if (rid === reqIdRef.current) setLoading(false)
        })
    }, 220)
    return () => clearTimeout(t)
  }, [country, hs6, params])

  const sliders = [
    { key: 'delta_buyers', label: 'Ekspansi Negara Pembeli Baru', min: -20, max: 40, step: 1, fmt: (v) => `${v >= 0 ? '+' : ''}${v} negara` },
    { key: 'delta_scale_pct', label: 'Kapasitas Suplai / Harga Ekspor (t)', min: -35, max: 60, step: 1, fmt: (v) => `${v >= 0 ? '+' : ''}${v}%` },
    { key: 'delta_rca_pct', label: 'Perubahan Daya Saing (RCA)', min: -40, max: 100, step: 2, fmt: (v) => `${v >= 0 ? '+' : ''}${v}%` },
    { key: 'delta_global_demand_pct', label: 'Permintaan Pasar Global HS6', min: -30, max: 60, step: 2, fmt: (v) => `${v >= 0 ? '+' : ''}${v}%` },
    { key: 'delta_hhi_pct', label: 'Konsentrasi Pembeli (HHI · negatif = lebih merata)', min: -50, max: 50, step: 2, fmt: (v) => `${v >= 0 ? '+' : ''}${v}%` },
    { key: 'delta_imp_gdp_growth_pp', label: 'Pertumbuhan GDP Mitra Impor', min: -4, max: 4, step: 0.5, fmt: (v) => `${v >= 0 ? '+' : ''}${v.toFixed(1)} pp` },
  ]

  const maxBar = result
    ? Math.max(result.baseline.actual_2024_usd, result.baseline.expected_usd, result.scenario.expected_usd, 1)
    : 1

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.28 }}
      className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start"
    >
      {/* Left Policy Control Panel */}
      <div className="lg:col-span-5 gov-card rounded-xl p-5 border-t-[3px] border-t-[#0b2247] dark:border-t-cyan-400 space-y-4">
        <div className="border-b border-[var(--border-subtle)] pb-3">
          <div className="flex items-center gap-2">
            <Cpu className="w-4 h-4 text-[#1d4ed8] dark:text-cyan-400" />
            <h2 className="text-sm font-extrabold text-[#0b2247] dark:text-white">
              Simulasi Kebijakan &amp; Skenario Ekspor (Live ML)
            </h2>
          </div>
          <p className="text-xs text-[var(--text-secondary)] mt-0.5">
            Setiap perubahan parameter dijalankan langsung pada model <strong>LightGBM + CatBoost + XGBoost + Survival</strong> asli.
          </p>
        </div>

        {/* Searchable HS6 Selector */}
        <div className="space-y-2 relative">
          <label className="text-[11px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
            Komoditas Target ({country})
          </label>
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-[var(--text-muted)] absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              value={prodQuery}
              onFocus={() => setDropdownOpen(true)}
              onBlur={() => setTimeout(() => setDropdownOpen(false), 180)}
              onChange={(e) => {
                setProdQuery(e.target.value)
                setDropdownOpen(true)
              }}
              placeholder={`Cari dari 4.830 HS6 (aktif: HS ${hs6})...`}
              className="w-full pl-8 pr-3 py-2 text-xs rounded-lg bg-[var(--bg-subtle)] border border-[var(--border-subtle)] text-[var(--text-primary)] focus:outline-none focus:border-[#1d4ed8]"
            />
            {dropdownOpen && prodOptions.length > 0 && (
              <div className="absolute left-0 right-0 top-10 z-30 rounded-lg gov-card max-h-60 overflow-y-auto divide-y divide-[var(--border-subtle)]">
                {prodOptions.map((item) => (
                  <button
                    key={item.hs6}
                    onMouseDown={() => {
                      setHs6(item.hs6)
                      setProdQuery('')
                      setDropdownOpen(false)
                    }}
                    className="w-full text-left px-3 py-2 hover:bg-blue-50 dark:hover:bg-slate-800 transition-colors cursor-pointer"
                  >
                    <div className="flex justify-between text-xs font-mono-num">
                      <span className="font-bold text-[#1d4ed8] dark:text-cyan-400">HS {item.hs6}</span>
                      <span className="text-[var(--text-secondary)]">{fmtUSD(item.actual_2024_usd)}</span>
                    </div>
                    <div className="text-[11px] text-[var(--text-secondary)] truncate">{item.description}</div>
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="flex flex-wrap gap-1.5">
            {PRESET_PRODUCTS.map((p) => (
              <button
                key={p.hs6}
                onClick={() => setHs6(p.hs6)}
                className={`text-[11px] font-semibold px-2.5 py-1 rounded-md border transition-all cursor-pointer ${
                  hs6 === p.hs6
                    ? 'bg-[#0b2247] text-white border-[#0b2247] dark:bg-cyan-500 dark:text-slate-950'
                    : 'bg-[var(--bg-subtle)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:border-[#1d4ed8]'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        {/* Scenario Presets */}
        <div className="space-y-1.5">
          <div className="text-[11px] font-bold uppercase tracking-wider text-[var(--text-muted)]">
            Skenario Kebijakan Cepat
          </div>
          <div className="grid grid-cols-3 gap-1.5">
            {SCENARIO_PRESETS.map((sc) => (
              <button
                key={sc.label}
                onClick={() => setParams(sc.vals)}
                className="text-[11px] font-semibold py-1.5 px-2 rounded-md bg-[var(--bg-subtle)] border border-[var(--border-subtle)] text-[var(--text-primary)] hover:border-[#1d4ed8] hover:text-[#1d4ed8] dark:hover:text-cyan-400 transition-colors cursor-pointer"
              >
                {sc.label}
              </button>
            ))}
          </div>
        </div>

        {/* Sliders */}
        <div className="space-y-3 pt-1">
          {sliders.map((s) => (
            <div key={s.key} className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-[var(--text-secondary)] font-medium">{s.label}</span>
                <span className="font-mono-num font-bold text-[#1d4ed8] dark:text-cyan-400">{s.fmt(params[s.key])}</span>
              </div>
              <input
                type="range"
                min={s.min}
                max={s.max}
                step={s.step}
                value={params[s.key]}
                onChange={(e) => setParams((p) => ({ ...p, [s.key]: Number(e.target.value) }))}
                className="w-full accent-[#1d4ed8] dark:accent-cyan-400 cursor-pointer"
              />
            </div>
          ))}
        </div>

        <button
          onClick={() => setParams(DEFAULT_PARAMS)}
          className="w-full inline-flex items-center justify-center gap-1.5 text-xs font-semibold py-2.5 rounded-lg bg-[var(--bg-subtle)] border border-[var(--border-subtle)] hover:border-[#1d4ed8] transition-colors cursor-pointer"
        >
          <RotateCcw className="w-3.5 h-3.5" /> Reset ke Baseline 2024
        </button>
      </div>

      {/* Right Live ML Output Panel */}
      <div className="lg:col-span-7 gov-card rounded-xl p-5 border-t-[3px] border-t-[#1d4ed8] space-y-5">
        {error ? (
          <div className="p-4 rounded-lg bg-rose-50 dark:bg-rose-950/50 border border-rose-200 dark:border-rose-800 text-xs text-[#be123c] dark:text-rose-300">
            Gagal menjalankan simulasi untuk HS {hs6} ({country}): {error}.
          </div>
        ) : !result ? (
          <div className="h-[420px] flex flex-col items-center justify-center gap-3 text-xs text-[var(--text-secondary)]">
            <Loader2 className="w-7 h-7 text-[#1d4ed8] animate-spin" />
            <div className="font-semibold">Memuat 4 model ML (LightGBM + CatBoost + XGBoost + Survival)...</div>
            <div className="text-[11px] text-[var(--text-muted)]">Lazy-load ~3 detik pertama kali, setelah itu ~20–30 ms per simulasi.</div>
          </div>
        ) : (
          <>
            <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--border-subtle)] pb-3.5">
              <div className="space-y-0.5 min-w-0">
                <div className="flex items-center gap-2">
                  <span className="font-mono-num text-xs font-bold px-2 py-0.5 rounded bg-[#0b2247] text-white">
                    HS {result.meta.hs6}
                  </span>
                  <span className="text-xs text-[var(--text-muted)]">
                    {result.meta.country_name} · Realisasi 2024: {fmtUSD(result.baseline.actual_2024_usd)}
                  </span>
                </div>
                <h3 className="text-base font-extrabold text-[#0b2247] dark:text-white leading-snug">
                  {result.meta.description}
                </h3>
              </div>

              <span
                className={`inline-flex items-center gap-1.5 text-[11px] font-mono-num font-bold px-2.5 py-1 rounded-md border ${
                  loading
                    ? 'bg-amber-50 border-amber-200 text-[#b45309] dark:bg-amber-500/20 dark:text-amber-300'
                    : 'bg-emerald-50 border-emerald-200 text-[#047857] dark:bg-emerald-500/20 dark:text-emerald-300'
                }`}
              >
                <Zap className={`w-3 h-3 ${loading ? 'animate-pulse' : ''}`} />
                {loading ? 'Menghitung...' : `LIVE ML · ${result.latency_ms} ms`}
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div className="rounded-lg bg-[var(--bg-subtle)] p-3.5 border border-[var(--border-subtle)]">
                <div className="text-[11px] font-medium text-[var(--text-muted)]">Baseline 2025 (Expected)</div>
                <div className="text-xl font-extrabold font-mono-num text-[var(--text-primary)] mt-0.5">
                  {fmtUSD(result.baseline.expected_usd)}
                </div>
                <div className="text-[11px] font-mono-num text-[var(--text-secondary)]">
                  Survival {result.baseline.survival_pct.toFixed(2)}%
                </div>
              </div>

              <div className="rounded-lg bg-blue-50/80 dark:bg-cyan-500/12 p-3.5 border border-blue-200 dark:border-cyan-500/40">
                <div className="text-[11px] text-[#1d4ed8] dark:text-cyan-300 font-bold">Proyeksi Skenario 2025</div>
                <div className="text-xl font-extrabold font-mono-num text-[#0b2247] dark:text-cyan-400 mt-0.5">
                  {fmtUSD(result.scenario.expected_usd)}
                </div>
                <div className="text-[11px] font-mono-num text-[var(--text-secondary)]">
                  Survival {result.scenario.survival_pct.toFixed(2)}% ({result.delta.survival_pp >= 0 ? '+' : ''}
                  {result.delta.survival_pp.toFixed(2)} pp)
                </div>
              </div>

              <div className="rounded-lg bg-[var(--bg-subtle)] p-3.5 border border-[var(--border-subtle)]">
                <div className="text-[11px] font-medium text-[var(--text-muted)]">Dampak Bersih Skenario</div>
                <div
                  className={`text-xl font-extrabold font-mono-num mt-0.5 ${
                    result.delta.expected_usd >= 0 ? 'text-[#047857] dark:text-emerald-400' : 'text-[#be123c] dark:text-rose-400'
                  }`}
                >
                  {result.delta.expected_usd >= 0 ? '+' : ''}
                  {fmtUSD(result.delta.expected_usd)}
                </div>
                <div
                  className={`text-[11px] font-mono-num font-bold ${
                    result.delta.expected_pct >= 0 ? 'text-[#047857] dark:text-emerald-400' : 'text-[#be123c] dark:text-rose-400'
                  }`}
                >
                  {fmtPct(result.delta.expected_pct, 2)} vs baseline
                </div>
              </div>
            </div>

            <div className="space-y-3">
              <div className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)]">
                Komparasi Nilai Ekspor (Realisasi vs Baseline vs Skenario Live ML)
              </div>
              {[
                { lbl: 'Realisasi 2024', val: result.baseline.actual_2024_usd, grad: 'linear-gradient(90deg, #64748b, #94a3b8)' },
                { lbl: 'Baseline Proyeksi 2025', val: result.baseline.expected_usd, grad: 'linear-gradient(90deg, #0b2247, #1d4ed8)' },
                { lbl: 'Simulasi Skenario 2025', val: result.scenario.expected_usd, grad: 'linear-gradient(90deg, #047857, #10b981)' },
              ].map((b) => (
                <div key={b.lbl} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="font-medium text-[var(--text-secondary)]">{b.lbl}</span>
                    <span className="font-mono-num font-bold text-[var(--text-primary)]">{fmtUSD(b.val)}</span>
                  </div>
                  <div className="h-3 rounded-full bg-[var(--bg-subtle)] overflow-hidden">
                    <motion.div
                      animate={{ width: `${Math.min(100, (b.val / maxBar) * 100)}%` }}
                      transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                      className="h-full rounded-full"
                      style={{ background: b.grad }}
                    />
                  </div>
                </div>
              ))}
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-1">
              <div className="rounded-lg bg-[var(--bg-subtle)] p-3.5 border border-[var(--border-subtle)] space-y-2">
                <div className="flex items-center justify-between text-xs font-bold text-[#0b2247] dark:text-white">
                  <span>Kontribusi 3 Model Ensemble</span>
                  <span className="font-mono-num text-[11px] text-[#1d4ed8] dark:text-cyan-400">
                    λ = {result.scenario.shrinkage_lambda.toFixed(3)}
                  </span>
                </div>
                <div className="space-y-1.5 text-xs font-mono-num">
                  <div className="flex justify-between">
                    <span className="text-[var(--text-secondary)]">LightGBM ({(result.weights.lgb * 100).toFixed(1)}%)</span>
                    <span className="font-bold text-[var(--text-primary)]">{fmtUSD(result.scenario.lgb_usd)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[var(--text-secondary)]">XGBoost ({(result.weights.xgb * 100).toFixed(1)}%)</span>
                    <span className="font-bold text-[var(--text-primary)]">{fmtUSD(result.scenario.xgb_usd)}</span>
                  </div>
                  {result.scenario.cb_usd != null ? (
                    <div className="flex justify-between">
                      <span className="text-[var(--text-secondary)]">CatBoost ({(result.weights.cb * 100).toFixed(1)}%)</span>
                      <span className="font-bold text-[var(--text-primary)]">{fmtUSD(result.scenario.cb_usd)}</span>
                    </div>
                  ) : (
                    <div className="flex justify-between">
                      <span className="text-[var(--text-secondary)]">Survival LightGBM</span>
                      <span className="font-bold text-[#047857] dark:text-emerald-400">{result.scenario.survival_pct.toFixed(2)}%</span>
                    </div>
                  )}
                </div>
              </div>

              <div className="rounded-lg bg-[var(--bg-subtle)] p-3.5 border border-[var(--border-subtle)] space-y-2">
                <div className="text-xs font-bold text-[#0b2247] dark:text-white">Vektor Fitur Input (Sebelum &rarr; Sesudah)</div>
                <div className="space-y-1.5 text-[11px] font-mono-num">
                  <div className="flex justify-between">
                    <span className="text-[var(--text-secondary)]">Negara Pembeli</span>
                    <span>
                      {result.features_applied.buyers.before} &rarr;{' '}
                      <strong className="text-[#1d4ed8] dark:text-cyan-400">{result.features_applied.buyers.after}</strong>
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[var(--text-secondary)]">RCA Index</span>
                    <span>
                      {result.features_applied.rca.before}x &rarr;{' '}
                      <strong className="text-[#1d4ed8] dark:text-cyan-400">{result.features_applied.rca.after}x</strong>
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[var(--text-secondary)]">HHI Konsentrasi</span>
                    <span>
                      {result.features_applied.hhi.before} &rarr;{' '}
                      <strong className="text-[#1d4ed8] dark:text-cyan-400">{result.features_applied.hhi.after}</strong>
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[var(--text-secondary)]">GDP Mitra Impor</span>
                    <span>
                      {fmtPct(result.features_applied.imp_gdp_growth_pct.before)} &rarr;{' '}
                      <strong className="text-[#1d4ed8] dark:text-cyan-400">{fmtPct(result.features_applied.imp_gdp_growth_pct.after)}</strong>
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </>
        )}
      </div>
    </motion.div>
  )
}
