$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "[setup] Creating virtual environment..." -ForegroundColor Cyan
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv" }
}

if (-not (Test-Path ".venv\Scripts\uvicorn.exe")) {
    Write-Host "[setup] Installing dependencies..." -ForegroundColor Cyan
    .\.venv\Scripts\pip.exe install -e ".[dev]"
    if ($LASTEXITCODE -ne 0) { throw "Failed to install dependencies" }
}

if (-not (Test-Path ".env") -and (Test-Path ".env.example")) {
    Copy-Item ".env.example" ".env"
    Write-Host "[setup] Created .env from .env.example. Fill in RUNPOD_API_KEY, CIVITAI_API_KEY, HF_TOKEN, HF_PRIVATE_REPO." -ForegroundColor Yellow
}

$Port = 8780
Write-Host "[start] Diffusion Studio Launcher -> http://127.0.0.1:$Port" -ForegroundColor Green
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port $Port
