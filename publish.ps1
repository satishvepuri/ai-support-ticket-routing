# Run from the extracted project, or invoke this file by its full path.
# Creates a NEW private repository in your authenticated GitHub account.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed (exit code $LASTEXITCODE)." }
}
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw 'Git is required. Install Git for Windows first.' }
$gh = Get-Command gh -ErrorAction SilentlyContinue
if (-not $gh) {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) { throw 'Install GitHub CLI from https://cli.github.com/ and rerun this script.' }
    Invoke-Checked -Exe 'winget' -Arguments @('install','--id','GitHub.cli','--exact','--accept-package-agreements','--accept-source-agreements')
    $env:Path = [Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User') + ';' + $env:Path
    $gh = Get-Command gh -ErrorAction SilentlyContinue
    if (-not $gh) {
        $candidate = Join-Path $env:ProgramFiles 'GitHub CLI\gh.exe'
        if (Test-Path $candidate) { $gh = Get-Item $candidate } else { throw 'GitHub CLI installed but not on PATH. Open a new PowerShell and rerun.' }
    }
}
$ghExe = if ($gh.Source) { $gh.Source } else { $gh.FullName }
& $ghExe auth status --hostname github.com
if ($LASTEXITCODE -ne 0) { Invoke-Checked -Exe $ghExe -Arguments @('auth','login','--hostname','github.com','--git-protocol','https','--web') }
Invoke-Checked -Exe $ghExe -Arguments @('auth','setup-git','--hostname','github.com')
$owner = & $ghExe api user --jq '.login'
if ($LASTEXITCODE -ne 0 -or -not $owner) { throw 'Cannot determine the authenticated GitHub user.' }
$repo = "$owner/ai-support-ticket-routing"
if (Test-Path .git) { throw 'A Git repository already exists here. Refusing to overwrite or reuse its remote.' }
& $ghExe repo view $repo --json name 2>$null
if ($LASTEXITCODE -eq 0) { throw "Repository $repo already exists. No remote changes were made." }
Invoke-Checked -Exe 'git' -Arguments @('init','-b','main')
# Use a GitHub no-reply identity only when no Git identity is configured.
$name = & git config user.name
if (-not $name) { Invoke-Checked -Exe 'git' -Arguments @('config','--local','user.name',"$owner") }
$email = & git config user.email
if (-not $email) {
    $uid = & $ghExe api user --jq '.id'
    if ($LASTEXITCODE -ne 0 -or -not $uid) { throw 'Cannot retrieve GitHub user ID.' }
    Invoke-Checked -Exe 'git' -Arguments @('config','--local','user.email',"$uid+$owner@users.noreply.github.com")
}
Invoke-Checked -Exe 'git' -Arguments @('add','.')
Invoke-Checked -Exe 'git' -Arguments @('commit','-m','Add support ticket classification and routing project')
Invoke-Checked -Exe $ghExe -Arguments @('repo','create',$repo,'--private','--source','.','--remote','origin','--push','--description','TF-IDF customer support ticket classification and confidence-based routing')
Write-Host "Published: https://github.com/$repo" -ForegroundColor Green
