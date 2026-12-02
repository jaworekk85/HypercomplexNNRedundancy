param(
    [DateTimeOffset]$At = [DateTimeOffset]::Now,
    [switch]$PlanOnly
)

# Operational STOP only. No changes to frozen numerical code or checkpoints.
$ErrorActionPreference = 'Stop'
$diagnosticRoot = Split-Path -Parent $PSScriptRoot
$diagnosticOut = Join-Path $diagnosticRoot 'results\compensation_diagnostics'
$diagnosticState = Join-Path $diagnosticOut 'state.json'
$diagnosticStop = Join-Path $diagnosticOut 'STOP'
$initialState = Get-Content -LiteralPath $diagnosticState -Raw | ConvertFrom-Json
$workerId = [int]$initialState.pid
if ($initialState.status -ne 'running') {
    Write-Output ('Queue is already ' + $initialState.status + '; no STOP created.')
    exit 0
}
if ($PlanOnly) {
    Write-Output ('Would request STOP at ' + $At.ToString('o') + ' for worker ' + $workerId)
    exit 0
}

Write-Output ('Waiting until ' + $At.ToString('o') + ' for worker ' + $workerId)
while ($true) {
    $currentState = Get-Content -LiteralPath $diagnosticState -Raw | ConvertFrom-Json
    if ($currentState.status -ne 'running' -or [int]$currentState.pid -ne $workerId) {
        Write-Output ('Original worker is no longer running; no STOP created. Status: ' + $currentState.status)
        exit 0
    }
    if (-not (Get-Process -Id $workerId -ErrorAction SilentlyContinue)) {
        throw 'Original worker process disappeared; inspect runner.err.'
    }
    $remaining = ($At - [DateTimeOffset]::Now).TotalSeconds
    if ($remaining -le 0) { break }
    Start-Sleep -Seconds ([int][Math]::Min(15, [Math]::Max(1, [Math]::Ceiling($remaining))))
}

[IO.File]::WriteAllText($diagnosticStop, ('Travel pause requested at ' + [DateTimeOffset]::Now.ToString('o')))
Write-Output 'STOP requested. Waiting for worker exit; do not close the laptop yet.'
while ($true) {
    $currentState = Get-Content -LiteralPath $diagnosticState -Raw | ConvertFrom-Json
    if ($currentState.status -ne 'running' -and -not (Get-Process -Id $workerId -ErrorAction SilentlyContinue)) {
        Write-Output ('Worker exited; saved completed epochs are retained. Status: ' + $currentState.status)
        exit 0
    }
    Start-Sleep -Seconds 2
}
