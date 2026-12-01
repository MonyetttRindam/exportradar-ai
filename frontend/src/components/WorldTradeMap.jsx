import React, { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { geoNaturalEarth1, geoPath } from 'd3-geo'
import { feature } from 'topojson-client'
import worldAtlas from 'world-atlas/countries-110m.json'
import { ArrowUpRight, Filter, Globe2, Loader2 } from 'lucide-react'
import { INDONESIA_COORDS, ISO3_COORDS, baciCodeToAtlasId } from '../data/geoCoords'
import { apiFetch, fmtM, fmtPct } from '../utils/format'

const PRESET_FILTERS = [
  { id: '', label: 'Semua Peluang' },
  { id: '090111', label: 'Kopi Biji (090111)' },
  { id: '210112', label: 'Kopi 3-in-1 (210112)' },
  { id: '640399', label: 'Alas Kaki (640399)' },
  { id: '711319', label: 'Perhiasan (711319)' },
  { id: '270119', label: 'Batubara (270119)' },
]

// Pre-compute static Natural Earth SVG path strings ONCE at module load (0 d3-geo cost on render/hover!)
const PRECOMPUTED_MAP = (() => {
  const geo = feature(worldAtlas, worldAtlas.objects.countries)
  geo.features = geo.features.filter((f) => String(f.id) !== '010')
  const projection = geoNaturalEarth1().fitExtent([[12, 16], [948, 424]], geo)
  const pathGen = geoPath().projection(projection)
  const paths = geo.features.map((f) => ({
    id: String(f.id).padStart(3, '0'),
    d: pathGen(f) || '',
  }))
  const originXY = projection(INDONESIA_COORDS) || [735, 250]
  return { paths, projection, originXY }
})()

// Layer 1: Pure static cached base map (176 polygons + static subtle arcs). NEVER re-renders on hover!
const StaticMapLayer = memo(function StaticMapLayer({ flowByAtlasId, maxGap, arcItems, onHover, onSelect }) {
  return (
    <svg viewBox="0 0 960 440" className="w-full h-auto block select-none gpu-layer">
      {/* Subtle graticules */}
      {[110, 220, 330].map((y) => (
        <line key={y} x1="0" y1={y} x2="960" y2={y} stroke="var(--map-stroke)" strokeDasharray="3 5" strokeOpacity="0.45" />
      ))}
      {[192, 384, 576, 768].map((x) => (
        <line key={x} x1={x} y1="0" x2={x} y2="440" stroke="var(--map-stroke)" strokeDasharray="3 5" strokeOpacity="0.45" />
      ))}

      {/* 176 Precomputed Country Polygons */}
      <g>
        {PRECOMPUTED_MAP.paths.map((p) => {
          const isIDN = p.id === '360'
          const matched = flowByAtlasId.get(p.id)
          let fill = 'var(--map-land)'
          if (isIDN) {
            fill = '#0b2247'
          } else if (matched) {
            const intensity = 0.24 + 0.54 * Math.sqrt((matched.total_gap_m || 0) / maxGap)
            fill =
              matched.top_mode === 'New Entry'
                ? `rgba(4, 120, 87, ${intensity.toFixed(2)})`
                : `rgba(29, 78, 216, ${intensity.toFixed(2)})`
          }
          return (
            <path
              key={p.id}
              d={p.d}
              fill={fill}
              stroke={isIDN ? '#d97706' : 'var(--map-stroke)'}
              strokeWidth={isIDN ? 1.3 : 0.48}
              className={matched ? 'cursor-pointer' : ''}
              onMouseEnter={matched ? () => onHover(matched) : undefined}
              onMouseLeave={matched ? () => onHover(null) : undefined}
              onClick={matched ? () => onSelect(matched.iso3) : undefined}
            />
          )
        })}
      </g>

      {/* Static subtle curves for all corridors (zero CPU animation cost) */}
      <g pointerEvents="none">
        {arcItems.map((a) => (
          <path
            key={`base-${a.iso3}`}
            d={a.dPath}
            fill="none"
            stroke={a.col}
            strokeWidth={a.sw}
            strokeOpacity={0.28}
          />
        ))}
      </g>
    </svg>
  )
})

export default function WorldTradeMap({ persona, onSelectDestination }) {
  const [hs6Filter, setHs6Filter] = useState('')
  const [ftaOnly, setFtaOnly] = useState(false)
  const [flows, setFlows] = useState([])
  const [loading, setLoading] = useState(true)
  const [hovered, setHovered] = useState(null)

  useEffect(() => {
    let active = true
    setLoading(true)
    const params = new URLSearchParams({
      persona,
      fta_only: String(ftaOnly),
      limit: '30',
    })
    if (hs6Filter) params.set('hs6', hs6Filter)

    apiFetch(`/api/map-flows?${params.toString()}`)
      .then((res) => {
        if (active) setFlows(res.flows || [])
      })
      .catch(() => {
        if (active) setFlows([])
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [persona, hs6Filter, ftaOnly])

  const maxGap = useMemo(() => Math.max(...flows.map((f) => f.total_gap_m || 1), 1), [flows])

  const flowByAtlasId = useMemo(() => {
    const map = new Map()
    flows.forEach((f) => {
      const aid = baciCodeToAtlasId(f.importer_code)
      if (aid) map.set(aid, f)
    })
    return map
  }, [flows])

  // Precompute all projected arc paths & points whenever flows change (not on hover!)
  const arcItems = useMemo(() => {
    const [x1, y1] = PRECOMPUTED_MAP.originXY
    return flows
      .map((f, idx) => {
        const coords = ISO3_COORDS[f.iso3]
        if (!coords) return null
        const pt = PRECOMPUTED_MAP.projection(coords)
        if (!pt) return null
        const [x2, y2] = pt
        const dist = Math.hypot(x2 - x1, y2 - y1)
        const cx = (x1 + x2) / 2
        const cy = Math.min(y1, y2) - Math.min(115, dist * 0.24)
        const isNew = f.top_mode === 'New Entry'
        return {
          ...f,
          idx,
          pt,
          dPath: `M${x1.toFixed(1)},${y1.toFixed(1)} Q${cx.toFixed(1)},${cy.toFixed(1)} ${x2.toFixed(1)},${y2.toFixed(1)}`,
          col: isNew ? '#059669' : '#1d4ed8',
          r: Math.max(3.6, Math.min(8.2, 3.2 + Math.sqrt((f.total_gap_m || 0) / maxGap) * 4.8)),
          sw: Math.max(1.0, Math.min(2.1, 0.9 + ((f.total_gap_m || 0) / maxGap) * 1.4)),
        }
      })
      .filter(Boolean)
  }, [flows, maxGap])

  const onSelectRef = useRef(onSelectDestination)
  onSelectRef.current = onSelectDestination
  const handleSelect = useCallback((iso3) => onSelectRef.current(iso3, hs6Filter || null), [hs6Filter])
  const originXY = PRECOMPUTED_MAP.originXY

  // Only animate Top 8 arcs + hovered arc in lightweight overlay SVG (huge FPS boost!)
  const animatedArcs = useMemo(() => {
    const top8 = arcItems.slice(0, 8)
    if (hovered && !top8.some((a) => a.iso3 === hovered.iso3)) {
      const extra = arcItems.find((a) => a.iso3 === hovered.iso3)
      if (extra) return [...top8, extra]
    }
    return top8
  }, [arcItems, hovered])

  return (
    <div className="gov-card rounded-xl p-4 sm:p-5 space-y-3.5 relative overflow-hidden">
      {/* Header & Quick Filter Pills */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3 border-b border-[var(--border-subtle)] pb-3">
        <div>
          <div className="flex items-center gap-2">
            <span className="w-1.5 h-5 rounded-full bg-[#1d4ed8] dark:bg-cyan-400" />
            <Globe2 className="w-4 h-4 text-[#0b2247] dark:text-cyan-400" />
            <h2 className="text-sm sm:text-base font-bold text-[#0b2247] dark:text-white">
              Peta Distribusi Peluang Pasar Ekspor Indonesia (Spatial Structural Gravity)
            </h2>
          </div>
          <p className="text-xs text-[var(--text-secondary)] mt-0.5 pl-3.5">
            Visualisasi koridor ekspor dengan <em>Untapped Trade Gap</em> tertinggi. Hover untuk ringkasan, klik negara untuk buka daftar produknya.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {PRESET_FILTERS.map((p) => {
            const active = hs6Filter === p.id
            return (
              <button
                key={p.id || 'all'}
                onClick={() => setHs6Filter(p.id)}
                className={`text-[11px] font-semibold px-2.5 py-1.5 rounded-lg border transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#0b2247] text-white border-[#0b2247] dark:bg-cyan-500 dark:text-slate-950 dark:border-cyan-400'
                    : 'bg-[var(--bg-subtle)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:border-[#1d4ed8] hover:text-[#0b2247] dark:hover:text-white'
                }`}
              >
                {p.label}
              </button>
            )
          })}
          <button
            onClick={() => setFtaOnly((v) => !v)}
            className={`inline-flex items-center gap-1 text-[11px] font-semibold px-2.5 py-1.5 rounded-lg border transition-colors cursor-pointer ${
              ftaOnly
                ? 'bg-[#047857] text-white border-[#047857] dark:bg-emerald-500 dark:text-slate-950'
                : 'bg-[var(--bg-subtle)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:border-[#047857]'
            }`}
          >
            <Filter className="w-3 h-3" /> FTA Aktif
          </button>
        </div>
      </div>

      {/* Dual-Layer Map Container: Static GPU-cached base + Lightweight Animated Overlay */}
      <div
        className="relative rounded-xl border border-[var(--border-subtle)] overflow-hidden"
        style={{ background: 'var(--map-ocean)' }}
      >
        {/* LAYER 1: Static Base Map (Cached, zero repaint on hover or animation tick) */}
        <StaticMapLayer
          flowByAtlasId={flowByAtlasId}
          maxGap={maxGap}
          arcItems={arcItems}
          onHover={setHovered}
          onSelect={handleSelect}
        />

        {/* LAYER 2: Lightweight Animated Flow Arcs & Interactive Beacons Only */}
        <svg
          viewBox="0 0 960 440"
          className="absolute inset-0 w-full h-full pointer-events-none select-none"
        >
          {/* Only Top 8 + Hovered Arc animated */}
          <g>
            {animatedArcs.map((a) => {
              const isHov = hovered?.iso3 === a.iso3
              return (
                <path
                  key={`anim-${a.iso3}`}
                  d={a.dPath}
                  fill="none"
                  stroke={a.col}
                  strokeWidth={isHov ? 2.8 : a.sw + 0.3}
                  strokeOpacity={isHov ? 1 : 0.85}
                  className="animate-trade-arc"
                />
              )
            })}
          </g>

          {/* Indonesia Hub Beacon (Single smooth GPU pulse) */}
          <g>
            <circle cx={originXY[0]} cy={originXY[1]} r="11" fill="rgba(217,119,6,0.28)" className="animate-pulse-ring" />
            <circle cx={originXY[0]} cy={originXY[1]} r="5.5" fill="#0b2247" stroke="#d97706" strokeWidth="2" />
            <text
              x={originXY[0]}
              y={originXY[1] + 17}
              textAnchor="middle"
              fontSize="9.5"
              fontWeight="800"
              fill="var(--text-primary)"
              style={{ letterSpacing: '0.06em', paintOrder: 'stroke', stroke: 'var(--map-ocean)', strokeWidth: 3 }}
            >
              INDONESIA
            </text>
          </g>

          {/* Destination Beacons (clickable, pulse only on Top 3) */}
          <g className="pointer-events-auto">
            {arcItems.map((a) => {
              const isHov = hovered?.iso3 === a.iso3
              return (
                <g
                  key={`pt-${a.iso3}`}
                  className="cursor-pointer"
                  onMouseEnter={() => setHovered(a)}
                  onMouseLeave={() => setHovered(null)}
                  onClick={() => handleSelect(a.iso3)}
                >
                  {a.idx < 3 && (
                    <circle cx={a.pt[0]} cy={a.pt[1]} r={a.r + 3.5} fill={a.col} fillOpacity="0.22" className="animate-pulse-ring" />
                  )}
                  <circle
                    cx={a.pt[0]}
                    cy={a.pt[1]}
                    r={isHov ? a.r + 2.2 : a.r}
                    fill={a.col}
                    stroke="#ffffff"
                    strokeWidth="1.5"
                  />
                  {(a.idx < 6 || isHov) && (
                    <text
                      x={a.pt[0]}
                      y={a.pt[1] - a.r - 4}
                      textAnchor="middle"
                      fontSize="9"
                      fontWeight="800"
                      fill="var(--text-primary)"
                      style={{ paintOrder: 'stroke', stroke: 'var(--map-ocean)', strokeWidth: 3 }}
                    >
                      {a.iso3}
                    </text>
                  )}
                </g>
              )
            })}
          </g>
        </svg>

        {loading && (
          <div className="absolute inset-0 bg-white/45 dark:bg-slate-950/45 flex items-center justify-center">
            <div className="px-3.5 py-2 rounded-lg gov-card text-xs font-mono-num text-[#0b2247] dark:text-cyan-400 flex items-center gap-2 font-semibold">
              <Loader2 className="w-3.5 h-3.5 animate-spin" /> Memuat koridor perdagangan...
            </div>
          </div>
        )}

        {/* Lightweight Hover Card */}
        <AnimatePresence>
          {hovered && (
            <motion.div
              initial={{ opacity: 0, y: 4 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 4 }}
              transition={{ duration: 0.12 }}
              className="pointer-events-none absolute top-3 right-3 w-72 rounded-xl gov-card p-3.5 border-t-[3px] border-t-[#1d4ed8] space-y-2"
            >
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="text-[10px] font-mono-num font-bold tracking-wider text-[#1d4ed8] dark:text-cyan-400">
                    INDONESIA &rarr; {hovered.iso3}
                  </div>
                  <div className="text-sm font-extrabold text-[var(--text-primary)]">{hovered.importer}</div>
                </div>
                <span
                  className={`text-[10px] font-bold px-2 py-0.5 rounded-md ${
                    hovered.top_mode === 'New Entry'
                      ? 'bg-emerald-50 text-[#047857] dark:bg-emerald-500/20 dark:text-emerald-300'
                      : 'bg-blue-50 text-[#1d4ed8] dark:bg-cyan-500/20 dark:text-cyan-300'
                  }`}
                >
                  {hovered.top_mode}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-2 text-xs">
                <div className="rounded-lg bg-[var(--bg-subtle)] p-2">
                  <div className="text-[10px] text-[var(--text-muted)]">Untapped Gap</div>
                  <div className="font-mono-num font-extrabold text-[#047857] dark:text-emerald-400">
                    +{fmtM(hovered.total_gap_m)}
                  </div>
                </div>
                <div className="rounded-lg bg-[var(--bg-subtle)] p-2">
                  <div className="text-[10px] text-[var(--text-muted)]">Produk Potensial</div>
                  <div className="font-mono-num font-bold text-[var(--text-primary)]">
                    {hovered.product_count} HS6 {hovered.fta ? '· FTA' : ''}
                  </div>
                </div>
              </div>

              <div className="text-[11px] text-[var(--text-secondary)] border-t border-[var(--border-subtle)] pt-1.5">
                <div className="font-mono-num text-[var(--text-primary)] font-bold">
                  Top HS {hovered.top_hs6} · CAGR {fmtPct(hovered.top_cagr)}
                </div>
                <div className="truncate">{hovered.top_product}</div>
                <div className="mt-1 inline-flex items-center gap-1 text-[#1d4ed8] dark:text-cyan-400 font-semibold">
                  Klik negara untuk buka daftar peluang <ArrowUpRight className="w-3 h-3" />
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Bottom Legend */}
        <div className="absolute bottom-2.5 left-3 right-3 flex flex-wrap items-center justify-between gap-2 text-[11px] pointer-events-none">
          <div className="flex items-center gap-3 px-2.5 py-1 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-subtle)] text-[var(--text-primary)] font-medium">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-[#1d4ed8]" /> Expansion ({flows.filter((f) => f.top_mode !== 'New Entry').length})
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-[#059669]" /> New Entry ({flows.filter((f) => f.top_mode === 'New Entry').length})
            </span>
          </div>
          <div className="px-2.5 py-1 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-subtle)] text-[var(--text-secondary)] font-mono-num">
            Top {flows.length} negara tujuan · 60 FPS GPU-Cached Vector
          </div>
        </div>
      </div>
    </div>
  )
}
