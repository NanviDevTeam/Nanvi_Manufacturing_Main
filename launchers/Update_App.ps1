# Windows one-click updater (no .bat needed)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Candidates = @(
    (Join-Path $RepoRoot ".venv\Scripts\python.exe"),
    (Join-Path $RepoRoot "venv\Scripts\python.exe")
)
$Py = $Candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Py) {
    $Py = (Get-Command python -ErrorAction SilentlyContinue).Source
}
if (-not $Py) {
    Write-Host "Python not found." -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

& $Py (Join-Path $RepoRoot "launcher.py") --update
Read-Host "Press Enter to close"
