# Creates double-clickable Desktop shortcuts on Windows (no .bat, never opens in VS Code).
# Run once per PC:
#   powershell -ExecutionPolicy Bypass -File .\launchers\Create_Windows_Shortcuts.ps1

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Launcher = Join-Path $RepoRoot "launcher.py"

$Candidates = @(
    (Join-Path $RepoRoot ".venv\Scripts\pythonw.exe"),
    (Join-Path $RepoRoot ".venv\Scripts\python.exe"),
    (Join-Path $RepoRoot "venv\Scripts\pythonw.exe"),
    (Join-Path $RepoRoot "venv\Scripts\python.exe")
)
$Py = $Candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Py) {
    $Py = (Get-Command pythonw -ErrorAction SilentlyContinue).Source
}
if (-not $Py) {
    $Py = (Get-Command python -ErrorAction SilentlyContinue).Source
}
if (-not $Py) {
    throw "Python not found. Install Python 3.11 and create .venv first."
}

$Desktop = [Environment]::GetFolderPath("Desktop")
$WshShell = New-Object -ComObject WScript.Shell

$Shortcuts = @(
    @{
        Name = "Nanvi Open App.lnk"
        Args = "`"$Launcher`" --auto-open"
        Desc = "Start Nanvi Drawing-to-3D server and open it in your browser"
    },
    @{
        Name = "Nanvi Update App.lnk"
        Args = "`"$Launcher`" --auto-update"
        Desc = "Pull latest Nanvi updates from Git and refresh dependencies if needed"
    }
)

foreach ($s in $Shortcuts) {
    $ShortcutPath = Join-Path $Desktop $s.Name
    $sc = $WshShell.CreateShortcut($ShortcutPath)
    $sc.TargetPath = $Py
    $sc.Arguments = $s.Args
    $sc.WorkingDirectory = $RepoRoot
    $sc.Description = $s.Desc
    $sc.Save()
    Write-Host "Created: $ShortcutPath" -ForegroundColor Green
}

Write-Host "`nDone! Double-click 'Nanvi Open App' or 'Nanvi Update App' on your Desktop." -ForegroundColor Cyan
