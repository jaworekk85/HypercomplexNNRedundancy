param([string]$Tectonic = '', [string]$Python = '', [switch]$FetchMissingResources)
$ErrorActionPreference = 'Stop'
$taskPaperRoot = $PSScriptRoot
$taskRepoRoot = Split-Path -Parent (Split-Path -Parent $taskPaperRoot)
if (-not $Python) { $Python = Join-Path $taskRepoRoot '.venv-cuda/Scripts/python.exe' }
if (-not $Tectonic) { $Tectonic = Join-Path $taskRepoRoot '.cache/paper-tooling/tectonic/tectonic.exe' }
& $Python (Join-Path $taskPaperRoot 'prepare.py')
if ($LASTEXITCODE -ne 0) { throw 'Compensation evidence preparation failed.' }
$taskPreviousCache = $env:TECTONIC_CACHE_DIR
try {
    $env:TECTONIC_CACHE_DIR = Join-Path $taskRepoRoot '.cache/paper-tooling/tex-cache'
    New-Item -ItemType Directory -Path (Join-Path $taskPaperRoot 'build') -Force | Out-Null
    Push-Location $taskPaperRoot
    try {
        $taskCompilerArgs = @('--untrusted','--keep-logs','--keep-intermediates','--outdir','build')
        if (-not $FetchMissingResources) { $taskCompilerArgs += '--only-cached' }
        & $Tectonic @taskCompilerArgs main.tex
        if ($LASTEXITCODE -ne 0) { throw 'Compensation LaTeX compilation failed.' }
        Copy-Item -LiteralPath 'build/main.pdf' -Destination 'draft.pdf' -Force
    } finally { Pop-Location }
} finally { $env:TECTONIC_CACHE_DIR = $taskPreviousCache }
& $Python (Join-Path $taskPaperRoot 'check.py')
if ($LASTEXITCODE -ne 0) { throw 'Compensation draft verification failed.' }
