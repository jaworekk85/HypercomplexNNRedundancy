# Transient system-sleep request for this explicitly authorized overnight job.
# No power-plan setting is changed and the display is allowed to turn off.
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskOutput = Join-Path $taskRoot 'results/go_no_go'
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class GoNoGoPowerRequest {
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern uint SetThreadExecutionState(uint flags);
}
'@
$taskAcquired = [GoNoGoPowerRequest]::SetThreadExecutionState([uint32]2147483649)
if ($taskAcquired -eq 0) { throw 'Could not acquire the overnight system-sleep request.' }
$taskDeadline = [DateTime]::UtcNow.AddHours(53)
try {
    while ([DateTime]::UtcNow -lt $taskDeadline) {
        $taskState = Get-Content -LiteralPath (Join-Path $taskOutput 'night_queue_state.json') -Raw | ConvertFrom-Json
        @{pid=$PID;system_sleep_request=$true;display_may_turn_off=$true;queue_status=$taskState.status;updated_utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskOutput 'keep_awake_state.json') -Encoding UTF8
        if ($taskState.status -in @('completed','failed','paused')) { break }
        if (Test-Path -LiteralPath (Join-Path $taskOutput 'STOP')) { break }
        Start-Sleep -Seconds 30
    }
} finally {
    [void][GoNoGoPowerRequest]::SetThreadExecutionState([uint32]2147483648)
    @{pid=$PID;system_sleep_request=$false;updated_utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskOutput 'keep_awake_state.json') -Encoding UTF8
}
