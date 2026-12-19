# Windows launcher for Nanvi Drawing-to-3D (no .bat needed)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Candidates = @(
    (Join-Path $RepoRoot ".venv\Scripts\pythonw.exe"),
    (Join-Path $RepoRoot ".venv\Scripts\python.exe"),
    (Join-Path $RepoRoot "venv\Scripts\pythonw.exe"),
    (Join-Path $RepoRoot "venv\Scripts\python.exe")
)

$Py = $Candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Py) {
    $Py = (Get-Command python -ErrorAction SilentlyContinue).Source
}
if (-not $Py) {
    Write-Host "Python not found. Please install Python 3.11 and create .venv first." -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

$Launcher = Join-Path $RepoRoot "launcher.py"
if ($Py -like "*pythonw.exe") {
    Start-Process -FilePath $Py -ArgumentList "`"$Launcher`"" -WorkingDirectory $RepoRoot
} else {
    & $Py $Launcher
}
