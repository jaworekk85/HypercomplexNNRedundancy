param([string]$Tectonic = '', [string]$Python = '', [switch]$FetchMissingResources)
$ErrorActionPreference = 'Stop'
$nextPaperRoot = $PSScriptRoot
$nextRepoRoot = Split-Path -Parent $nextPaperRoot
if (-not $Python) { $Python = Join-Path $nextRepoRoot '.venv-cuda/Scripts/python.exe' }
if (-not $Tectonic) { $Tectonic = Join-Path $nextRepoRoot '.cache/paper-tooling/tectonic/tectonic.exe' }
& $Python -B (Join-Path $nextPaperRoot 'prepare.py')
if ($LASTEXITCODE -ne 0) { throw 'Audited evidence preparation failed.' }
$nextPreviousCache = $env:TECTONIC_CACHE_DIR
try {
    $env:TECTONIC_CACHE_DIR = Join-Path $nextRepoRoot '.cache/paper-tooling/tex-cache'
    New-Item -ItemType Directory -Path (Join-Path $nextPaperRoot 'build') -Force | Out-Null
    Push-Location $nextPaperRoot
    try {
        foreach ($nextSource in @('main', 'changelog')) {
            $nextCompilerArgs = @('--untrusted','--keep-logs','--keep-intermediates','--outdir','build')
            if (-not $FetchMissingResources) { $nextCompilerArgs += '--only-cached' }
            & $Tectonic @nextCompilerArgs ($nextSource + '.tex')
            if ($LASTEXITCODE -ne 0) { throw ('LaTeX compilation failed: ' + $nextSource) }
        }
        Copy-Item -LiteralPath 'build/main.pdf' -Destination 'draft.pdf' -Force
        Copy-Item -LiteralPath 'build/changelog.pdf' -Destination 'changelog.pdf' -Force
    } finally { Pop-Location }
} finally { $env:TECTONIC_CACHE_DIR = $nextPreviousCache }
& $Python -B (Join-Path $nextPaperRoot 'check.py')
if ($LASTEXITCODE -ne 0) { throw 'Manuscript PDF verification failed.' }
