import React, { useEffect, useState } from 'react'
import { motion } from 'framer-motion'
import {
  Area,
  AreaChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import {
  ChevronLeft,
  ChevronRight,
  Compass,
  Loader2,
  Search,
  ShieldAlert,
  Sliders,
} from 'lucide-react'
import { apiFetch, fmtNum, fmtPct, fmtUSD } from '../utils/format'

const QUICK_CHIPS = [
  { label: 'Kopi', q: 'kopi' },
  { label: 'Sepatu', q: 'sepatu' },
  { label: 'Kakao', q: 'kakao' },
  { label: 'Udang', q: 'udang' },
  { label: 'Furnitur', q: 'furnitur' },
  { label: 'Rempah', q: 'rempah' },
  { label: 'Batubara', q: '270119', umkm: false },
]

function SurvivalRing({ pct }) {
  const val = Math.max(0, Math.min(100, Number(pct) || 0))
  const r = 30
  const circ = 2 * Math.PI * r
  const offset = circ * (1 - val / 100)
  const color = val >= 95 ? '#047857' : val >= 78 ? '#d97706' : '#be123c'

  return (
    <div className="relative w-20 h-20 flex items-center justify-center shrink-0">
      <svg viewBox="0 0 74 74" className="w-full h-full -rotate-90">
        <circle cx="37" cy="37" r={r} fill="none" stroke="var(--border-subtle)" strokeWidth="6" />
        <motion.circle
          cx="37"
          cy="37"
          r={r}
          fill="none"
          stroke={color}
          strokeWidth="6"
          strokeLinecap="round"
          strokeDasharray={circ}
          initial={{ strokeDashoffset: circ }}
          animate={{ strokeDashoffset: offset }}
          transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1] }}
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="text-xs font-extrabold font-mono-num" style={{ color }}>
          {val.toFixed(1)}%
        </span>
        <span className="text-[9px] text-[var(--text-muted)] font-medium">Survival</span>
      </div>
    </div>
  )
}

export default function ForecastTab({ country, persona, shapGlobal, onOpenRadarForHs6, onOpenSimForHs6 }) {
  const [search, setSearch] = useState('')
  const [debouncedQ, setDebouncedQ] = useState('')
  const [umkmOnly, setUmkmOnly] = useState(persona === 'umkm')
  const [risk, setRisk] = useState('all')
  const [sort, setSort] = useState('exp25_desc')
  const [page, setPage] = useState(1)

  const [data, setData] = useState({ total: 0, total_pages: 1, items: [] })
  const [loading, setLoading] = useState(true)
  const [selectedHs6, setSelectedHs6] = useState(null)
  const [detail, setDetail] = useState(null)
  const [detailLoading, setDetailLoading] = useState(false)

  useEffect(() => {
    setUmkmOnly(persona === 'umkm')
    setPage(1)
  }, [persona])

  useEffect(() => {
    const t = setTimeout(() => {
      setDebouncedQ(search)
      setPage(1)
    }, 240)
    return () => clearTimeout(t)
  }, [search])

  useEffect(() => {
    let active = true
    setLoading(true)
    const params = new URLSearchParams({
      country,
      q: debouncedQ,
      umkm_only: String(umkmOnly),
      risk,
      sort,
      page: String(page),
      limit: '25',
    })
    apiFetch(`/api/forecast?${params.toString()}`)
      .then((res) => {
        if (!active) return
        setData(res)
        if (res.items?.length) {
          setSelectedHs6((prev) => (res.items.some((i) => i.hs6 === prev) ? prev : res.items[0].hs6))
        } else {
          setSelectedHs6(null)
          setDetail(null)
        }
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [country, debouncedQ, umkmOnly, risk, sort, page])

  useEffect(() => {
    if (!selectedHs6) return
    let active = true
    setDetailLoading(true)
    apiFetch(`/api/forecast/detail?country=${country}&hs6=${selectedHs6}`)
      .then((res) => {
        if (active) setDetail(res)
      })
      .finally(() => {
        if (active) setDetailLoading(false)
      })
    return () => {
      active = false
    }
  }, [country, selectedHs6])

  const maxShap = Math.max(...(shapGlobal || []).map((s) => s.val), 0.01)

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.28 }}
      className="space-y-4"
    >
      {/* Filter Command Bar */}
      <div className="gov-card rounded-xl p-4 space-y-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="relative flex-1 min-w-[240px]">
            <Search className="w-4 h-4 text-[var(--text-muted)] absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Cari seluruh 4.830 komoditas HS6 (mis. kopi, 090111, sepatu, kakao, 270119)..."
              className="w-full pl-9 pr-3 py-2 text-xs rounded-lg bg-[var(--bg-subtle)] border border-[var(--border-subtle)] text-[var(--text-primary)] focus:outline-none focus:border-[#1d4ed8] focus:ring-1 focus:ring-[#1d4ed8]"
            />
          </div>

          <label className="inline-flex items-center gap-1.5 text-xs font-medium px-3 py-2 rounded-lg bg-[var(--bg-subtle)] border border-[var(--border-subtle)] cursor-pointer select-none">
            <input
              type="checkbox"
              checked={umkmOnly}
              onChange={(e) => {
                setUmkmOnly(e.target.checked)
                setPage(1)
              }}
              className="accent-[#047857]"
            />
            <span>Fokus UMKM (Non-Tambang)</span>
          </label>

          <select
            value={risk}
            onChange={(e) => {
              setRisk(e.target.value)
              setPage(1)
            }}
            className="text-xs px-3 py-2 rounded-lg bg-[var(--bg-subtle)] border border-[var(--border-subtle)] text-[var(--text-primary)]"
          >
            <option value="all">Semua Tingkat Stabilitas</option>
            <option value="stable">Stabil Tinggi (&ge; 95%)</option>
            <option value="watch">Waspada (78%–95%)</option>
            <option value="at_risk">Berisiko Exit (&lt; 78%)</option>
          </select>

          <select
            value={sort}
            onChange={(e) => {
              setSort(e.target.value)
              setPage(1)
            }}
            className="text-xs px-3 py-2 rounded-lg bg-[var(--bg-subtle)] border border-[var(--border-subtle)] text-[var(--text-primary)]"
          >
            <option value="exp25_desc">Urutkan: Proyeksi 2025 Tertinggi</option>
            <option value="act24_desc">Urutkan: Realisasi 2024 Tertinggi</option>
            <option value="growth_desc">Urutkan: Pertumbuhan 2025 (%)</option>
            <option value="surv_asc">Urutkan: Risiko Exit Tertinggi</option>
            <option value="rca_desc">Urutkan: RCA Tertinggi</option>
          </select>
        </div>

        {/* Quick Search Chips + Counter */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[11px] font-medium text-[var(--text-muted)] mr-1">Filter cepat:</span>
            {QUICK_CHIPS.map((c) => (
              <button
                key={c.label}
                onClick={() => {
                  setSearch(c.q)
                  if (c.umkm === false) setUmkmOnly(false)
                }}
                className="text-[11px] font-medium px-2.5 py-1 rounded-md bg-[var(--bg-subtle)] border border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[#1d4ed8] hover:border-[#1d4ed8] transition-colors cursor-pointer"
              >
                {c.label}
              </button>
            ))}
            {search && (
              <button
                onClick={() => setSearch('')}
                className="text-[11px] font-semibold px-2.5 py-1 rounded-md bg-rose-50 dark:bg-rose-950/50 text-[#be123c] dark:text-rose-300 border border-rose-200 dark:border-rose-800 cursor-pointer"
              >
                Reset
              </button>
            )}
          </div>
          <span className="text-xs font-mono-num text-[var(--text-secondary)]">
            <strong className="text-[#0b2247] dark:text-cyan-400">{fmtNum(data.total)}</strong> komoditas terindeks ({country})
          </span>
        </div>
      </div>

      {/* Table + Sticky Inspector */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        <div className="lg:col-span-7 gov-card rounded-xl overflow-hidden">
          <div className="overflow-x-auto max-h-[610px] overflow-y-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead className="sticky top-0 z-10 bg-[#0b2247] text-slate-100">
                <tr>
                  <th className="py-3 px-3.5 font-semibold">HS6 &amp; Komoditas</th>
                  <th className="py-3 px-3 font-semibold text-right">Realisasi 2024</th>
                  <th className="py-3 px-3 font-semibold text-right">Expected 2025</th>
                  <th className="py-3 px-3 font-semibold text-right">&Delta; %</th>
                  <th className="py-3 px-3 font-semibold text-center">Survival</th>
                  <th className="py-3 px-3 font-semibold text-right">RCA</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {loading ? (
                  Array.from({ length: 8 }).map((_, i) => (
                    <tr key={i} className="animate-pulse">
                      <td colSpan={6} className="py-3.5 px-4">
                        <div className="h-4 bg-[var(--bg-subtle)] rounded w-full" />
                      </td>
                    </tr>
                  ))
                ) : data.items.length === 0 ? (
                  <tr>
                    <td colSpan={6} className="py-12 text-center text-[var(--text-muted)]">
                      Tidak ada komoditas yang cocok. Coba matikan filter <strong>Fokus UMKM</strong> atau ubah kata kunci.
                    </td>
                  </tr>
                ) : (
                  data.items.map((row) => {
                    const isSel = row.hs6 === selectedHs6
                    const sCol = row.survival_pct >= 95 ? '#047857' : row.survival_pct >= 78 ? '#b45309' : '#be123c'
                    return (
                      <tr
                        key={row.hs6}
                        onClick={() => setSelectedHs6(row.hs6)}
                        className={`cursor-pointer transition-colors ${
                          isSel
                            ? 'bg-blue-50/90 dark:bg-cyan-500/15 border-l-4 border-l-[#1d4ed8] dark:border-l-cyan-400'
                            : 'hover:bg-[var(--bg-subtle)]'
                        }`}
                      >
                        <td className="py-2.5 px-3.5">
                          <div className="flex items-center gap-1.5">
                            <span className="font-mono-num font-bold text-[#0b2247] dark:text-white">HS {row.hs6}</span>
                            {row.is_umkm && (
                              <span className="text-[10px] px-1.5 py-0.2 rounded bg-emerald-50 dark:bg-emerald-500/20 text-[#047857] dark:text-emerald-300 border border-emerald-200 dark:border-emerald-700 font-bold">
                                UMKM
                              </span>
                            )}
                          </div>
                          <div className="text-[var(--text-secondary)] truncate max-w-[240px]" title={row.description}>
                            {row.description}
                          </div>
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono-num text-[var(--text-secondary)]">
                          {fmtUSD(row.actual_2024_usd)}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono-num font-bold text-[var(--text-primary)]">
                          {fmtUSD(row.pred_2025_exp_usd)}
                        </td>
                        <td
                          className={`py-2.5 px-3 text-right font-mono-num font-bold ${
                            row.growth_pct >= 0 ? 'text-[#047857] dark:text-emerald-400' : 'text-[#be123c] dark:text-rose-400'
                          }`}
                        >
                          {fmtPct(row.growth_pct)}
                        </td>
                        <td className="py-2.5 px-3 text-center">
                          <span
                            className="px-2 py-0.5 rounded-md font-mono-num text-[11px] font-bold"
                            style={{ background: `${sCol}18`, color: sCol }}
                          >
                            {row.survival_pct.toFixed(1)}%
                          </span>
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono-num font-semibold text-[var(--text-primary)]">
                          {row.rca.toFixed(1)}x
                        </td>
                      </tr>
                    )
                  })
                )}
              </tbody>
            </table>
          </div>

          <div className="px-4 py-2.5 border-t border-[var(--border-subtle)] bg-[var(--bg-subtle)] flex items-center justify-between text-xs">
            <span className="text-[var(--text-secondary)] font-mono-num">
              Halaman {data.page} dari {data.total_pages}
            </span>
            <div className="flex items-center gap-1.5">
              <button
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="p-1.5 rounded-md bg-[var(--bg-surface-solid)] border border-[var(--border-subtle)] disabled:opacity-40 cursor-pointer"
              >
                <ChevronLeft className="w-3.5 h-3.5" />
              </button>
              <button
                disabled={page >= data.total_pages}
                onClick={() => setPage((p) => Math.min(data.total_pages, p + 1))}
                className="p-1.5 rounded-md bg-[var(--bg-surface-solid)] border border-[var(--border-subtle)] disabled:opacity-40 cursor-pointer"
              >
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </div>

        {/* Right Inspector Panel */}
        <div className="lg:col-span-5 space-y-4">
          <div className="gov-card rounded-xl p-5 border-t-[3px] border-t-[#0b2247] dark:border-t-cyan-400 space-y-4">
            {detailLoading || !detail ? (
              <div className="h-[310px] flex items-center justify-center text-xs text-[var(--text-muted)]">
                <Loader2 className="w-4 h-4 mr-2 animate-spin text-[#1d4ed8]" /> Memuat profil komoditas...
              </div>
            ) : (
              <>
                <div className="flex items-start justify-between gap-3">
                  <div className="space-y-1 min-w-0">
                    <div className="flex items-center gap-1.5 flex-wrap">
                      <span className="font-mono-num text-xs font-bold px-2 py-0.5 rounded bg-[#0b2247] text-white">
                        HS {detail.hs6}
                      </span>
                      <span className="text-[11px] font-medium px-2 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--text-secondary)] border border-[var(--border-subtle)]">
                        {detail.hs2_label}
                      </span>
                    </div>
                    <h3 className="text-sm font-extrabold text-[#0b2247] dark:text-white leading-snug">
                      {detail.description}
                    </h3>
                  </div>
                  <SurvivalRing pct={detail.survival_pct} />
                </div>

                <div className="grid grid-cols-2 gap-2.5 text-xs">
                  <div className="rounded-lg bg-[var(--bg-subtle)] p-2.5 border border-[var(--border-subtle)]">
                    <div className="text-[10px] font-medium text-[var(--text-muted)]">Realisasi 2024 &rarr; Proyeksi 2025</div>
                    <div className="font-mono-num font-bold text-[var(--text-primary)] mt-0.5">
                      {fmtUSD(detail.actual_2024_usd)} &rarr;{' '}
                      <span className="text-[#1d4ed8] dark:text-cyan-400">{fmtUSD(detail.pred_2025_exp_usd)}</span>
                    </div>
                  </div>
                  <div className="rounded-lg bg-[var(--bg-subtle)] p-2.5 border border-[var(--border-subtle)]">
                    <div className="text-[10px] font-medium text-[var(--text-muted)]">Jangkauan &amp; Daya Saing</div>
                    <div className="font-mono-num font-bold text-[var(--text-primary)] mt-0.5">
                      {detail.buyers} negara · RCA {detail.rca.toFixed(2)}x
                    </div>
                  </div>
                  {detail.diagnostics?.hhi != null && (
                    <>
                      <div className="rounded-lg bg-[var(--bg-subtle)] p-2.5 border border-[var(--border-subtle)]">
                        <div className="text-[10px] font-medium text-[var(--text-muted)]">Konsentrasi Pembeli (HHI)</div>
                        <div className="font-mono-num font-bold text-[var(--text-primary)] mt-0.5">
                          {detail.diagnostics.hhi.toFixed(3)}{' '}
                          <span className="text-[10px] font-normal text-[var(--text-secondary)]">
                            (Top {detail.diagnostics.top_buyer_share_pct}%)
                          </span>
                        </div>
                      </div>
                      <div className="rounded-lg bg-[var(--bg-subtle)] p-2.5 border border-[var(--border-subtle)]">
                        <div className="text-[10px] font-medium text-[var(--text-muted)]">Pangsa Global &amp; GDP Mitra</div>
                        <div className="font-mono-num font-bold text-[var(--text-primary)] mt-0.5">
                          {detail.diagnostics.global_share_pct}% · GDP {fmtPct(detail.diagnostics.imp_gdp_growth_pct)}
                        </div>
                      </div>
                    </>
                  )}
                </div>

                {detail.history?.length > 1 && (
                  <div className="space-y-1.5">
                    <div className="text-[11px] font-bold text-[#0b2247] dark:text-slate-200">
                      Historis Realisasi Ekspor HS {detail.hs6} (2017–2024, $M)
                    </div>
                    <div className="h-[115px] w-full rounded-lg bg-[var(--bg-subtle)] p-2 border border-[var(--border-subtle)]">
                      <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={detail.history}>
                          <defs>
                            <linearGradient id="govHistGrad" x1="0" y1="0" x2="0" y2="1">
                              <stop offset="0%" stopColor="#047857" stopOpacity={0.30} />
                              <stop offset="100%" stopColor="#047857" stopOpacity={0} />
                            </linearGradient>
                          </defs>
                          <XAxis dataKey="year" tick={{ fill: 'var(--text-muted)', fontSize: 10 }} axisLine={false} tickLine={false} />
                          <YAxis hide domain={['auto', 'auto']} />
                          <Tooltip
                            contentStyle={{
                              background: 'var(--bg-surface-solid)',
                              border: '1px solid var(--border-subtle)',
                              borderRadius: '8px',
                              fontSize: '11px',
                            }}
                            formatter={(v) => [`$${Number(v).toFixed(2)}M`, 'Nilai Ekspor']}
                          />
                          <Area type="monotone" dataKey="trade_m" stroke="#047857" strokeWidth={2.2} fill="url(#govHistGrad)" />
                        </AreaChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                )}

                <div className="grid grid-cols-2 gap-2 pt-1">
                  <button
                    onClick={() => onOpenSimForHs6(detail.hs6)}
                    className="inline-flex items-center justify-center gap-1.5 text-xs font-bold py-2.5 px-3 rounded-lg bg-[#0b2247] text-white hover:bg-[#15356b] transition-colors cursor-pointer"
                  >
                    <Sliders className="w-3.5 h-3.5" /> Simulasi Live ML
                  </button>
                  {country === 'IDN' && (
                    <button
                      onClick={() => onOpenRadarForHs6(detail.hs6)}
                      className="inline-flex items-center justify-center gap-1.5 text-xs font-bold py-2.5 px-3 rounded-lg bg-emerald-50 dark:bg-emerald-950/60 border border-emerald-300 dark:border-emerald-700 text-[#047857] dark:text-emerald-300 hover:bg-emerald-100 dark:hover:bg-emerald-900/50 transition-colors cursor-pointer"
                    >
                      <Compass className="w-3.5 h-3.5" /> Peluang Negara ({detail.top_targets?.length ? `${detail.top_targets.length}+` : '0'})
                    </button>
                  )}
                </div>
              </>
            )}
          </div>

          <div className="gov-card rounded-xl p-4 space-y-2.5">
            <div className="flex items-center gap-2 text-xs font-bold text-[#0b2247] dark:text-white border-b border-[var(--border-subtle)] pb-2">
              <ShieldAlert className="w-3.5 h-3.5 text-[#1d4ed8] dark:text-cyan-400" />
              SHAP Global Feature Importance (Model 1)
            </div>
            <div className="space-y-2">
              {(shapGlobal || []).slice(0, 6).map((s) => (
                <div key={s.raw_feature} className="space-y-0.5">
                  <div className="flex justify-between text-[11px] gap-2">
                    <span className="truncate text-[var(--text-secondary)] font-medium">{s.feature}</span>
                    <span className="font-mono-num font-semibold text-[var(--text-primary)]">{s.val.toFixed(4)}</span>
                  </div>
                  <div className="h-1.5 rounded-full bg-[var(--bg-subtle)] overflow-hidden">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-[#0b2247] to-[#1d4ed8] dark:from-cyan-400 dark:to-emerald-400"
                      style={{ width: `${(s.val / maxShap) * 100}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </motion.div>
  )
}
