$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Check-Exit { if ($LASTEXITCODE -ne 0) { throw "Command failed with exit code $LASTEXITCODE" } }
if (-not (Test-Path .venv\Scripts\python.exe)) { python -m venv .venv; Check-Exit }
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-dev.txt; Check-Exit
& $py -m app.train; Check-Exit
& $py -m pytest -q; Check-Exit
Write-Host 'Open http://127.0.0.1:8000 in your browser.'
& $py -m uvicorn app.main:app --host 127.0.0.1 --port 8000
Check-Exit
