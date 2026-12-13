# Every-two-days unattended check of the sorting pipeline, for Windows Task Scheduler.
#
# Why this exists alongside the Claude-side cron job: that one lives only inside a
# Claude session and dies with it, so the two-day check Gil asked for on 2026-12-11
# silently stops existing the moment the session ends. This file does not need Claude
# running. It cannot upload or sort -- it only LOOKS and writes down what it found --
# but that is the half that was missing on 2026-12-11, when a dead sort job and a
# PEND job with an unsatisfiable dependency went unnoticed for 29 hours.
#
# It never changes anything: no uploads, no deletes, no submits. Read-only by design,
# so it is safe to run while a recording or a transfer is in progress.
#
# Register it with scripts/register_pipeline_watch.cmd. Read the report with:
#   Get-Content D:\Gil\spike_sorting_agent\outputs\pipeline_watch_report.txt -Tail 80

$ErrorActionPreference = 'Continue'
$repo   = 'D:\Gil\spike_sorting_agent'
$report = Join-Path $repo 'outputs\pipeline_watch_report.txt'
$py     = 'C:\Users\Adam\anaconda3\envs\phy2_ky\python.exe'
$bash   = 'C:\Program Files\Git\bin\bash.exe'

Set-Location $repo

$lines = @()
$lines += ''
$lines += '################################################################'
$lines += ("# pipeline watch -- {0}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
$lines += '################################################################'

# --- is anything in flight broken? -------------------------------------------
$lines += ''
$lines += '===== ris_health_check.sh ====='
if (Test-Path $bash) {
    $out = & $bash 'scripts/ris_health_check.sh' 2>&1
    $code = $LASTEXITCODE
    $lines += $out
    if ($code -eq 0) {
        $lines += 'VERDICT: everything in flight is healthy.'
    } else {
        $lines += 'VERDICT: SOMETHING NEEDS ATTENTION (see the !! lines above).'
    }
} else {
    $lines += ("cannot run it: no bash at {0}" -f $bash)
}

# --- what still needs doing? --------------------------------------------------
$lines += ''
$lines += '===== pipeline_audit.py ====='
if (Test-Path $py) {
    $lines += (& $py 'scripts/pipeline_audit.py' 2>&1)
} else {
    $lines += ("cannot run it: no python at {0}" -f $py)
}

# --- is the pipeline process itself alive? ------------------------------------
# It is started inside a Claude session and dies with it, so after a reboot or a
# closed session there may be staged sessions with nobody watching them.
$lines += ''
$lines += '===== is a serial pipeline process running? ====='
$procs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
         Where-Object { $_.CommandLine -and $_.CommandLine -match 'ris_serial_pipeline' }
if ($procs) {
    foreach ($p in $procs) { $lines += ("  pid {0}: {1}" -f $p.ProcessId, $p.CommandLine) }
} else {
    $lines += '  NONE. If sessions are staged or queued above, nothing is advancing them;'
    $lines += '  a Claude session has to restart scripts/ris_serial_pipeline.sh.'
}

$lines += ''
$lines += ('(this check only looks; it never uploads, submits or deletes)')

$lines | Out-File -FilePath $report -Append -Encoding utf8
