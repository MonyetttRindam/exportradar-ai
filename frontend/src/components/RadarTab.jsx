import React, { useEffect, useState } from 'react'
import { motion } from 'framer-motion'
import {
  ChevronLeft,
  ChevronRight,
  Download,
  Loader2,
  Search,
  Sliders,
  X,
} from 'lucide-react'
import { apiFetch, fmtM, fmtNum, fmtPct, fmtUSD } from '../utils/format'

const QUICK_OPPS = [
  { label: 'Kopi Biji (090111)', hs6: '090111', umkm: true },
  { label: 'Kopi 3-in-1 (210112)', hs6: '210112', umkm: true },
  { label: 'Alas Kaki (640399)', hs6: '640399', umkm: true },
  { label: 'Perhiasan (711319)', hs6: '711319', umkm: true },
  { label: 'Batubara (270119)', hs6: '270119', umkm: false },
]

export default function RadarTab({ persona, initialFilter, onClearInitialFilter, onOpenSimForHs6 }) {
  const [search, setSearch] = useState('')
  const [debouncedQ, setDebouncedQ] = useState('')
  const [hs6Filter, setHs6Filter] = useState('')
  const [importerFilter, setImporterFilter] = useState('')
  const [mode, setMode] = useState('all')
  const [strategicOnly, setStrategicOnly] = useState(true)
  const [umkmOnly, setUmkmOnly] = useState(persona === 'umkm')
  const [ftaOnly, setFtaOnly] = useState(false)
  const [sort, setSort] = useState('score_desc')
  const [page, setPage] = useState(1)

  const [data, setData] = useState({ total: 0, total_gap_usd: 0, country_count: 0, product_count: 0, total_pages: 1, items: [], bubbles: [] })
  const [loading, setLoading] = useState(true)
  const [selectedKey, setSelectedKey] = useState(null)

  useEffect(() => {
    setUmkmOnly(persona === 'umkm')
    setPage(1)
  }, [persona])

  useEffect(() => {
    if (!initialFilter) return
    if (initialFilter.hs6) {
      setHs6Filter(initialFilter.hs6)
      if (['26', '27', '28', '72', '74', '75', '89'].includes(initialFilter.hs6.slice(0, 2))) {
        setUmkmOnly(false)
      }
    } else {
      setHs6Filter('')
    }
    if (initialFilter.importer) setImporterFilter(initialFilter.importer)
    else setImporterFilter('')
    setPage(1)
  }, [initialFilter])

  useEffect(() => {
    const t = setTimeout(() => {
      setDebouncedQ(search)
      setPage(1)
    }, 240)
    return () => clearTimeout(t)
  }, [search])

  const buildQueryString = (includePage = true) => {
    const params = new URLSearchParams({
      q: debouncedQ,
      mode,
      strategic_only: String(strategicOnly),
      umkm_only: String(umkmOnly),
      fta_only: String(ftaOnly),
      sort,
    })
    if (hs6Filter) params.set('hs6', hs6Filter)
    if (importerFilter) params.set('importer_iso3', importerFilter)
    if (includePage) {
      params.set('page', String(page))
      params.set('limit', '25')
    }
    return params.toString()
  }

  useEffect(() => {
    let active = true
    setLoading(true)
    apiFetch(`/api/opportunities?${buildQueryString(true)}`)
      .then((res) => {
        if (!active) return
        setData(res)
        if (res.items?.length) {
          setSelectedKey((prev) =>
            res.items.some((i) => `${i.hs6}_${i.iso3}` === prev)
              ? prev
              : `${res.items[0].hs6}_${res.items[0].iso3}`
          )
        } else {
          setSelectedKey(null)
        }
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [debouncedQ, mode, strategicOnly, umkmOnly, ftaOnly, hs6Filter, importerFilter, sort, page])

  const selectedOpp =
    data.items.find((o) => `${o.hs6}_${o.iso3}` === selectedKey) ||
    data.bubbles.find((o) => `${o.hs6}_${o.iso3}` === selectedKey) ||
    data.items[0]

  const W = 600
  const H = 285
  const padL = 48
  const padR = 20
  const padT = 18
  const padB = 34
  const minX = -0.3
  const maxX = 2.5
  const minY = -20
  const maxY = 160
  const xPos = (gap) => padL + ((Math.log10(Math.max(gap, 0.5)) - minX) / (maxX - minX)) * (W - padL - padR)
  const yPos = (cagr) => padT + (1 - (Math.min(Math.max(cagr, minY), maxY) - minY) / (maxY - minY)) * (H - padT - padB)

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.28 }}
      className="space-y-4"
    >
      {/* Filter Bar */}
      <div className="gov-card rounded-xl p-4 space-y-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="relative flex-1 min-w-[220px]">
            <Search className="w-4 h-4 text-[var(--text-muted)] absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Cari seluruh 24.349 koridor peluang (kopi, 090111, 270119, Korea, Germany, Senegal)..."
              className="w-full pl-9 pr-3 py-2 text-xs rounded-lg bg-[var(--bg-subtle)] border border-[var(--border-subtle)] text-[var(--text-primary)] focus:outline-none focus:border-[#1d4ed8] focus:ring-1 focus:ring-[#1d4ed8]"
            />
          </div>

          <select
            value={mode}
            onChange={(e) => {
              setMode(e.target.value)
              setPage(1)
            }}
            className="text-xs px-3 py-2 rounded-lg bg-[var(--bg-subtle)] border border-[var(--border-subtle)] text-[var(--text-primary)]"
          >
            <option value="all">Semua Mode Pasar</option>
            <option value="Expansion">Expansion (Sudah Masuk)</option>
            <option value="New Entry">New Entry (Pasar Baru)</option>
          </select>

          <select
            value={sort}
            onChange={(e) => {
              setSort(e.target.value)
              setPage(1)
            }}
            className="text-xs px-3 py-2 rounded-lg bg-[var(--bg-subtle)] border border-[var(--border-subtle)] text-[var(--text-primary)]"
          >
            <option value="score_desc">Skor Peluang Tertinggi</option>
            <option value="gap_desc">Untapped Gap Terbesar ($)</option>
            <option value="cagr_desc">Pertumbuhan Impor (CAGR)</option>
            <option value="rca_desc">RCA Tertinggi</option>
          </select>

          <label className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-2 rounded-lg bg-[var(--bg-subtle)] border border-[var(--border-subtle)] cursor-pointer select-none">
            <input
              type="checkbox"
              checked={strategicOnly}
              onChange={(e) => {
                setStrategicOnly(e.target.checked)
                setPage(1)
              }}
              className="accent-[#1d4ed8]"
            />
            <span>Strategic (RCA &ge; 1)</span>
          </label>

          <label className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-2 rounded-lg bg-[var(--bg-subtle)] border border-[var(--border-subtle)] cursor-pointer select-none">
            <input
              type="checkbox"
              checked={umkmOnly}
              onChange={(e) => {
                setUmkmOnly(e.target.checked)
                setPage(1)
              }}
              className="accent-[#047857]"
            />
            <span>Fokus UMKM</span>
          </label>

          <label className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-2 rounded-lg bg-[var(--bg-subtle)] border border-[var(--border-subtle)] cursor-pointer select-none">
            <input
              type="checkbox"
              checked={ftaOnly}
              onChange={(e) => {
                setFtaOnly(e.target.checked)
                setPage(1)
              }}
              className="accent-[#047857]"
            />
            <span>FTA Aktif</span>
          </label>

          <a
            href={`/api/opportunities/export?${buildQueryString(false)}`}
            className="inline-flex items-center gap-1.5 text-xs font-bold px-3.5 py-2 rounded-lg bg-[#0b2247] text-white hover:bg-[#15356b] transition-colors"
          >
            <Download className="w-3.5 h-3.5" /> Unduh CSV
          </a>
        </div>

        {/* Active Chips & Aggregate Stats */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            {hs6Filter && (
              <span className="inline-flex items-center gap-1 text-[11px] font-mono-num font-bold px-2.5 py-1 rounded-md bg-blue-50 dark:bg-cyan-500/20 text-[#1d4ed8] dark:text-cyan-300 border border-blue-200 dark:border-cyan-500/40">
                HS {hs6Filter}
                <button
                  onClick={() => {
                    setHs6Filter('')
                    onClearInitialFilter?.()
                  }}
                  className="cursor-pointer"
                >
                  <X className="w-3 h-3" />
                </button>
              </span>
            )}
            {importerFilter && (
              <span className="inline-flex items-center gap-1 text-[11px] font-mono-num font-bold px-2.5 py-1 rounded-md bg-emerald-50 dark:bg-emerald-500/20 text-[#047857] dark:text-emerald-300 border border-emerald-200 dark:border-emerald-500/40">
                Tujuan: {importerFilter}
                <button
                  onClick={() => {
                    setImporterFilter('')
                    onClearInitialFilter?.()
                  }}
                  className="cursor-pointer"
                >
                  <X className="w-3 h-3" />
                </button>
              </span>
            )}

            <span className="text-[11px] font-medium text-[var(--text-muted)] mr-0.5">Komoditas cepat:</span>
            {QUICK_OPPS.map((p) => (
              <button
                key={p.hs6}
                onClick={() => {
                  setHs6Filter(p.hs6)
                  setUmkmOnly(p.umkm)
                  setPage(1)
                }}
                className={`text-[11px] font-medium px-2.5 py-1 rounded-md border transition-colors cursor-pointer ${
                  hs6Filter === p.hs6
                    ? 'bg-[#0b2247] text-white border-[#0b2247]'
                    : 'bg-[var(--bg-subtle)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[#1d4ed8] hover:border-[#1d4ed8]'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-3 text-xs font-mono-num text-[var(--text-secondary)]">
            <span>
              <strong className="text-[#0b2247] dark:text-cyan-400">{fmtNum(data.total)}</strong> koridor
            </span>
            <span>
              <strong className="text-[#047857] dark:text-emerald-400">{fmtUSD(data.total_gap_usd)}</strong> total gap
            </span>
            <span>
              <strong>{data.country_count}</strong> negara · <strong>{data.product_count}</strong> HS6
            </span>
          </div>
        </div>
      </div>

      {/* Quadrant Chart + Detail Card */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-7 gov-card rounded-xl p-4 space-y-2">
          <div className="flex items-center justify-between flex-wrap gap-2 border-b border-[var(--border-subtle)] pb-2.5">
            <div>
              <h3 className="text-sm font-bold text-[#0b2247] dark:text-white">
                Matriks Kuadran Peluang: Untapped Gap vs CAGR Impor 3 Tahun
              </h3>
              <p className="text-xs text-[var(--text-secondary)]">
                Top {data.bubbles.length} kandidat teratas · Klik titik untuk membuka analisis koridor bilateral
              </p>
            </div>
            <div className="flex items-center gap-3 text-xs font-medium">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-[#1d4ed8]" /> Expansion
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-[#059669]" /> New Entry
              </span>
            </div>
          </div>

          <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto select-none">
            {[0, 40, 80, 120, 150].map((yv) => {
              const y = yPos(yv)
              return (
                <g key={yv}>
                  <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="var(--border-subtle)" strokeDasharray="3 3" />
                  <text x={padL - 6} y={y + 3} textAnchor="end" fontSize="10" fill="var(--text-muted)">
                    {yv >= 0 ? `+${yv}%` : `${yv}%`}
                  </text>
                </g>
              )
            })}
            {[1, 5, 20, 60, 200].map((xv) => {
              const x = xPos(xv)
              return (
                <g key={xv}>
                  <line x1={x} y1={padT} x2={x} y2={H - padB} stroke="var(--border-subtle)" strokeDasharray="3 3" />
                  <text x={x} y={H - 12} textAnchor="middle" fontSize="10" fill="var(--text-muted)">
                    ${xv}M
                  </text>
                </g>
              )
            })}
            <text x={W / 2} y={H - 1} textAnchor="middle" fontSize="10" fill="var(--text-muted)">
              Untapped Trade Gap (Skala Log USD)
            </text>

            {data.bubbles.map((o) => {
              const key = `${o.hs6}_${o.iso3}`
              const cx = xPos(o.gap_m)
              const cy = yPos(o.cagr)
              const r = Math.max(4.8, Math.min(16, Math.sqrt(Math.max(o.imp24_m, 1)) * 0.19))
              const col = o.mode === 'New Entry' ? '#059669' : '#1d4ed8'
              const isSel = key === selectedKey
              return (
                <circle
                  key={key}
                  cx={cx}
                  cy={cy}
                  r={isSel ? r + 2 : r}
                  fill={col}
                  fillOpacity={isSel ? 0.95 : 0.56}
                  stroke={isSel ? '#0b2247' : col}
                  strokeWidth={isSel ? 2.4 : 1.1}
                  className="cursor-pointer transition-all duration-150"
                  onClick={() => setSelectedKey(key)}
                >
                  <title>{`HS ${o.hs6} -> ${o.importer} (${o.mode}) | Gap: +$${o.gap_m}M | CAGR: ${fmtPct(o.cagr)} | Score: ${o.score}`}</title>
                </circle>
              )
            })}
          </svg>
        </div>

        {/* Corridor Policy Detail Card */}
        <div className="lg:col-span-5 gov-card rounded-xl p-5 border-t-[3px] border-t-[#1d4ed8] flex flex-col justify-between space-y-4">
          {!selectedOpp ? (
            <div className="h-full flex items-center justify-center text-xs text-[var(--text-muted)] py-12">
              {loading ? (
                <span className="inline-flex items-center gap-2">
                  <Loader2 className="w-4 h-4 animate-spin text-[#1d4ed8]" /> Memuat data koridor...
                </span>
              ) : (
                'Tidak ada kandidat yang cocok dengan filter aktif.'
              )}
            </div>
          ) : (
            <>
              <div className="space-y-3">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-1.5 flex-wrap">
                      <span className="font-mono-num text-xs font-bold px-2 py-0.5 rounded bg-[#0b2247] text-white">
                        HS {selectedOpp.hs6}
                      </span>
                      <span
                        className={`text-[11px] font-bold px-2 py-0.5 rounded-md ${
                          selectedOpp.mode === 'New Entry'
                            ? 'bg-emerald-50 text-[#047857] dark:bg-emerald-500/20 dark:text-emerald-300'
                            : 'bg-blue-50 text-[#1d4ed8] dark:bg-cyan-500/20 dark:text-cyan-300'
                        }`}
                      >
                        {selectedOpp.mode}
                      </span>
                      {selectedOpp.fta === 1 && (
                        <span className="text-[11px] font-bold px-2 py-0.5 rounded-md bg-amber-50 text-[#b45309] dark:bg-amber-500/20 dark:text-amber-300 border border-amber-200 dark:border-amber-700">
                          FTA Aktif
                        </span>
                      )}
                    </div>
                    <h3 className="text-lg font-extrabold text-[#0b2247] dark:text-white mt-2">
                      Indonesia &rarr; {selectedOpp.importer}
                    </h3>
                    <p className="text-xs text-[var(--text-secondary)] leading-snug">
                      {selectedOpp.description}
                    </p>
                  </div>
                  <div className="text-right shrink-0">
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                      Indeks Peluang
                    </div>
                    <div className="text-3xl font-extrabold font-mono-num text-[#1d4ed8] dark:text-cyan-400">
                      {selectedOpp.score.toFixed(1)}
                    </div>
                  </div>
                </div>

                <div className="rounded-lg bg-[var(--bg-subtle)] p-3 border border-[var(--border-subtle)] space-y-2">
                  <div className="flex justify-between text-xs">
                    <span className="font-medium text-[var(--text-secondary)]">Realisasi 2024 vs Potensi Gravity</span>
                    <span className="font-mono-num font-extrabold text-[#047857] dark:text-emerald-400">
                      +{fmtM(selectedOpp.gap_m)} Gap
                    </span>
                  </div>
                  <div className="h-2.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden flex">
                    <div
                      className="h-full bg-[#1d4ed8]"
                      style={{
                        width: `${Math.min(100, selectedOpp.exp_m > 0 ? (selectedOpp.act24_m / selectedOpp.exp_m) * 100 : 0)}%`,
                      }}
                    />
                    <div className="h-full flex-1 bg-[#10b981]/70" />
                  </div>
                  <div className="flex justify-between text-[11px] font-mono-num text-[var(--text-muted)]">
                    <span>Realisasi: {fmtM(selectedOpp.act24_m)}</span>
                    <span>Expected Gravity: {fmtM(selectedOpp.exp_m)}</span>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2.5 text-xs">
                  <div className="rounded-lg bg-[var(--bg-subtle)] p-2.5 border border-[var(--border-subtle)]">
                    <div className="text-[10px] font-medium text-[var(--text-muted)]">Impor Tujuan 2024 &amp; CAGR 3Y</div>
                    <div className="font-mono-num font-bold text-[var(--text-primary)] mt-0.5">
                      {fmtM(selectedOpp.imp24_m)}{' '}
                      <span className={selectedOpp.cagr >= 0 ? 'text-[#047857] dark:text-emerald-400' : 'text-[#be123c] dark:text-rose-400'}>
                        ({fmtPct(selectedOpp.cagr)})
                      </span>
                    </div>
                  </div>
                  <div className="rounded-lg bg-[var(--bg-subtle)] p-2.5 border border-[var(--border-subtle)]">
                    <div className="text-[10px] font-medium text-[var(--text-muted)]">Ruang Kompetisi (1 &minus; HHI)</div>
                    <div className="font-mono-num font-bold text-[var(--text-primary)] mt-0.5">
                      {((1 - selectedOpp.hhi) * 100).toFixed(1)}%{' '}
                      <span className="text-[10px] font-normal text-[var(--text-secondary)]">
                        ({selectedOpp.suppliers} pemasok)
                      </span>
                    </div>
                  </div>
                </div>
              </div>

              <div className="space-y-2.5">
                <div className="rounded-lg bg-blue-50/70 dark:bg-slate-800/60 p-3 border-l-4 border-l-[#1d4ed8] text-xs text-[var(--text-secondary)]">
                  <strong className="text-[#0b2247] dark:text-white">Rekomendasi Strategis:</strong> Indonesia memiliki keunggulan komparatif{' '}
                  <strong className="text-[#1d4ed8] dark:text-cyan-400">RCA {selectedOpp.rca}x</strong> dengan tren impor {selectedOpp.importer}{' '}
                  <strong>{fmtPct(selectedOpp.cagr)}/th</strong>
                  {selectedOpp.fta === 1 ? ' serta didukung fasilitas perjanjian FTA aktif.' : '.'}
                </div>
                <button
                  onClick={() => onOpenSimForHs6(selectedOpp.hs6)}
                  className="w-full inline-flex items-center justify-center gap-1.5 text-xs font-bold py-2.5 rounded-lg bg-[#0b2247] text-white hover:bg-[#15356b] transition-colors cursor-pointer"
                >
                  <Sliders className="w-3.5 h-3.5" /> Uji Skenario HS {selectedOpp.hs6} di Live ML What-If
                </button>
              </div>
            </>
          )}
        </div>
      </div>

      {/* Paginated Official Table */}
      <div className="gov-card rounded-xl overflow-hidden">
        <div className="overflow-x-auto max-h-[430px] overflow-y-auto">
          <table className="w-full text-xs text-left border-collapse">
            <thead className="sticky top-0 z-10 bg-[#0b2247] text-slate-100">
              <tr>
                <th className="py-3 px-3.5 font-semibold">HS6 &amp; Produk</th>
                <th className="py-3 px-3 font-semibold">Negara Tujuan</th>
                <th className="py-3 px-3 font-semibold text-center">Mode</th>
                <th className="py-3 px-3 font-semibold text-center">FTA</th>
                <th className="py-3 px-3 font-semibold text-right">RCA</th>
                <th className="py-3 px-3 font-semibold text-right">CAGR 3Y</th>
                <th className="py-3 px-3 font-semibold text-right">Realisasi 2024</th>
                <th className="py-3 px-3 font-semibold text-right">Expected</th>
                <th className="py-3 px-3 font-semibold text-right">Untapped Gap</th>
                <th className="py-3 px-3 font-semibold text-right">Score</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)]">
              {loading ? (
                Array.from({ length: 6 }).map((_, i) => (
                  <tr key={i} className="animate-pulse">
                    <td colSpan={10} className="py-3 px-4">
                      <div className="h-4 bg-[var(--bg-subtle)] rounded w-full" />
                    </td>
                  </tr>
                ))
              ) : data.items.length === 0 ? (
                <tr>
                  <td colSpan={10} className="py-10 text-center text-[var(--text-muted)]">
                    Tidak ada peluang yang cocok. Coba uncheck <strong>Fokus UMKM</strong> atau ubah filter.
                  </td>
                </tr>
              ) : (
                data.items.map((o) => {
                  const key = `${o.hs6}_${o.iso3}`
                  const isSel = key === selectedKey
                  return (
                    <tr
                      key={key}
                      onClick={() => setSelectedKey(key)}
                      className={`cursor-pointer transition-colors ${
                        isSel
                          ? 'bg-blue-50/90 dark:bg-cyan-500/15 border-l-4 border-l-[#1d4ed8] dark:border-l-cyan-400'
                          : 'hover:bg-[var(--bg-subtle)]'
                      }`}
                    >
                      <td className="py-2.5 px-3.5">
                        <div className="flex items-center gap-1.5">
                          <span className="font-mono-num font-bold text-[#0b2247] dark:text-white">HS {o.hs6}</span>
                          {o.is_umkm && (
                            <span className="text-[10px] px-1.5 rounded bg-emerald-50 dark:bg-emerald-500/20 text-[#047857] dark:text-emerald-300 border border-emerald-200 dark:border-emerald-700 font-bold">
                              UMKM
                            </span>
                          )}
                        </div>
                        <div className="text-[var(--text-secondary)] truncate max-w-[210px]" title={o.description}>
                          {o.description}
                        </div>
                      </td>
                      <td className="py-2.5 px-3 font-semibold text-[var(--text-primary)]">{o.importer}</td>
                      <td className="py-2.5 px-3 text-center">
                        <span
                          className={`px-2 py-0.5 rounded-md text-[11px] font-bold ${
                            o.mode === 'New Entry'
                              ? 'bg-emerald-50 text-[#047857] dark:bg-emerald-500/20 dark:text-emerald-300'
                              : 'bg-blue-50 text-[#1d4ed8] dark:bg-cyan-500/20 dark:text-cyan-300'
                          }`}
                        >
                          {o.mode}
                        </span>
                      </td>
                      <td className="py-2.5 px-3 text-center font-mono-num">
                        {o.fta === 1 ? (
                          <span className="text-[#047857] dark:text-emerald-400 font-bold">✓</span>
                        ) : (
                          <span className="text-[var(--text-muted)]">—</span>
                        )}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num">{o.rca.toFixed(1)}x</td>
                      <td
                        className={`py-2.5 px-3 text-right font-mono-num font-bold ${
                          o.cagr >= 0 ? 'text-[#047857] dark:text-emerald-400' : 'text-[#be123c] dark:text-rose-400'
                        }`}
                      >
                        {fmtPct(o.cagr)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num text-[var(--text-secondary)]">
                        {fmtM(o.act24_m)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num">{fmtM(o.exp_m)}</td>
                      <td className="py-2.5 px-3 text-right font-mono-num font-extrabold text-[#047857] dark:text-emerald-400">
                        +{fmtM(o.gap_m)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num font-extrabold text-[#1d4ed8] dark:text-cyan-400">
                        {o.score.toFixed(1)}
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
            Halaman {data.page} / {data.total_pages} · Total {fmtNum(data.total)} koridor peluang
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
    </motion.div>
  )
}
