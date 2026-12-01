export function fmtUSD(v) {
  if (v == null || Number.isNaN(Number(v))) return '$0'
  const n = Number(v)
  const abs = Math.abs(n)
  const sign = n < 0 ? '-' : ''
  if (abs >= 1e9) return `${sign}$${(abs / 1e9).toFixed(2)}B`
  if (abs >= 1e6) return `${sign}$${(abs / 1e6).toFixed(2)}M`
  if (abs >= 1e3) return `${sign}$${(abs / 1e3).toFixed(1)}K`
  return `${sign}$${abs.toFixed(0)}`
}

export function fmtM(m) {
  if (m == null || Number.isNaN(Number(m))) return '$0M'
  const n = Number(m)
  const abs = Math.abs(n)
  const sign = n < 0 ? '-' : ''
  if (abs >= 1000) return `${sign}$${(abs / 1000).toFixed(2)}B`
  if (abs >= 1) return `${sign}$${abs.toFixed(2)}M`
  return `${sign}$${(abs * 1000).toFixed(0)}K`
}

export function fmtNum(n) {
  if (n == null || Number.isNaN(Number(n))) return '0'
  return new Intl.NumberFormat('id-ID').format(Math.round(Number(n)))
}

export function fmtPct(v, digits = 1) {
  if (v == null || Number.isNaN(Number(v))) return '0%'
  const n = Number(v)
  return `${n >= 0 ? '+' : ''}${n.toFixed(digits)}%`
}

export async function apiFetch(path, options = {}) {
  const res = await fetch(path, options)
  if (!res.ok) {
    let msg = `HTTP ${res.status}`
    try {
      const err = await res.json()
      if (err.detail) msg = err.detail
    } catch {}
    throw new Error(msg)
  }
  return res.json()
}
