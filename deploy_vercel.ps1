# ExportRadar AI — 1-Click Deploy ke Vercel (Full-Stack Vercel Services: Vite + FastAPI + 4-Model ML)
$ErrorActionPreference = "Stop"
$WebRoot = "D:\Coding Vscode\Projek Dataset Eskpor\exportradar-web"
$env:NPM_CONFIG_CACHE = "D:\Coding Vscode\tmp_cache\npm_cache"

Set-Location $WebRoot
Write-Host ""
Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "  ExportRadar AI — Vercel Full-Stack Deploy (Services Beta)" -ForegroundColor Cyan
Write-Host "==============================================================" -ForegroundColor Cyan

# 1. Cek login Vercel (jika belum, buka browser OAuth login)
$null = npx --yes vercel@latest whoami 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[1/2] Belum login Vercel — membuka halaman login..." -ForegroundColor Yellow
    npx --yes vercel@latest login
}

# 2. Deploy langsung ke production (Vercel otomatis membaca vercel.json Services)
Write-Host "[2/2] Mengunggah & build Frontend (Vite) + Backend (FastAPI Python 3.12) di Vercel..." -ForegroundColor Green
npx --yes vercel@latest --prod
