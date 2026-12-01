# ExportRadar AI — 1-Click Local Demo Launcher (Single-Process FastAPI + Compiled React SPA)
$ErrorActionPreference = "Stop"
$BackendDir = "D:\Coding Vscode\Projek Dataset Eskpor\exportradar-web\backend"
$PythonExe  = "D:\Coding Vscode\myenv\Scripts\python.exe"

Write-Host ""
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  ExportRadar AI — Local Trade Intelligence Command Center" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  URL     : http://127.0.0.1:8000" -ForegroundColor Green
Write-Host "  API Doc : http://127.0.0.1:8000/docs" -ForegroundColor DarkGray
Write-Host "  Threads : Capped at 4 CPU threads (laptop-friendly)" -ForegroundColor DarkGray
Write-Host "  Stop    : Press Ctrl+C" -ForegroundColor Yellow
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host ""

Set-Location $BackendDir
& $PythonExe -m uvicorn main:app --host 127.0.0.1 --port 8000
