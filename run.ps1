# Start Nanvi Drawing-to-3D (Windows PowerShell). Run from the project folder.
Set-Location $PSScriptRoot
Write-Host "Starting Nanvi Drawing to 3D CAD server at http://127.0.0.1:8000..." -ForegroundColor Green
& "$PSScriptRoot\.venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
