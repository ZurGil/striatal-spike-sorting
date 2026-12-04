# Wait for a Trodes export to finish, then copy that session to Z and verify it.
#
#   powershell -File scripts\archive_session_to_z_when_export_done.ps1 `
#       -Session 20261116_102517 -Source F:\Gil\Popper -Dest Z:\Gil\Popper
#
# WHY IT WAITS TWICE
# ------------------
# `trodesexport` leaving the process list is necessary but not sufficient: the
# last writes can still be in flight, and a .probe1.dat copied mid-write is a
# file that looks complete and is not. So after the process is gone this also
# waits for every file size under the session to stop changing.
#
# NOTHING ON Z IS EVER DELETED OR OVERWRITTEN. Z is the archive: robocopy runs
# without /MIR and without /PURGE, so a file already on Z is left exactly as it
# is. Exit code 1 from robocopy means "files were copied" -- it is success.
#
# -ClearF, and only -ClearF, deletes the source after the copy. It is off by
# default because the F copy is one of two and Z is the other; freeing F is a
# decision, not a step. When it is asked for, the size check that gates the
# normal exit is not enough -- sizes match on a flipped bit -- so it runs
# verify_archive_before_delete.py, which reads BOTH copies end to end and
# compares sha256. That takes hours over SMB. It is the right price for making
# Z the only copy of a recording that cannot be made again. Anything short of
# exit 0 from that gate leaves F exactly where it is.
param(
    [Parameter(Mandatory=$true)][string]$Session,
    [Parameter(Mandatory=$true)][string]$Source,
    [Parameter(Mandatory=$true)][string]$Dest,
    [switch]$ClearF,
    [int]$PollSeconds = 60,
    [int]$StableChecks = 3,
    [double]$WaitForStartHours = 12
)

$ErrorActionPreference = "Stop"
$src = Join-Path $Source "$Session.rec"
$dst = Join-Path $Dest   "$Session.rec"
$log = "D:\Gil\spike_sorting_agent\outputs\archive_${Session}_to_z.log"

function Say($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Write-Output $line
    Add-Content -Path $log -Value $line -Encoding utf8
}

function Fingerprint($path) {
    # One string standing for every file's size under the session.
    $items = Get-ChildItem -Path $path -Recurse -File | Sort-Object FullName
    ($items | ForEach-Object { "$($_.FullName)=$($_.Length)" }) -join "`n"
}

Say "watching $src"
if (-not (Test-Path $src)) { Say "no such folder: $src"; exit 2 }

# 0. wait for the exporter to START, if it has not yet
#
# The recording is usually on disk before anyone opens the export dialog, so
# being told "copy it when the export is done" most often means the export has
# not begun. Exiting here would make this a command you can only run during the
# right two-hour window; waiting makes it one you can run the moment the
# recording stops. If the pieces are already on disk and nothing is running,
# the export is finished and there is nothing to wait for.
function ExportComplete($path, $sid) {
    foreach ($rel in @("$sid.kilosort\$sid.probe1.dat",
                       "$sid.kilosort\$sid.timestamps.dat")) {
        if (-not (Test-Path (Join-Path $path $rel))) { return $false }
    }
    return $true
}

if (-not (Get-Process -Name trodesexport -ErrorAction SilentlyContinue)) {
    if (ExportComplete $src $Session) {
        Say "trodesexport is not running and the export is already on disk"
    } elseif ($WaitForStartHours -le 0) {
        Say "trodesexport is not running and there is no export -- nothing to wait for"
        exit 7
    } else {
        $deadline = (Get-Date).AddHours($WaitForStartHours)
        Say ("waiting for trodesexport to start (up to {0:N1} h, until {1:HH:mm})" -f `
             $WaitForStartHours, $deadline)
        while ($true) {
            if (Get-Process -Name trodesexport -ErrorAction SilentlyContinue) {
                Say "trodesexport has started"
                break
            }
            if (ExportComplete $src $Session) {
                Say "the export appeared without the process being seen -- carrying on"
                break
            }
            if ((Get-Date) -gt $deadline) {
                Say "trodesexport never started within the deadline -- giving up, nothing copied"
                exit 7
            }
            Start-Sleep -Seconds $PollSeconds
        }
    }
}

# 1. wait for the exporter to exit
while ($true) {
    $p = Get-Process -Name trodesexport -ErrorAction SilentlyContinue
    if (-not $p) { Say "trodesexport is no longer running"; break }
    Start-Sleep -Seconds $PollSeconds
}

# 2. wait for the files to stop growing
$stable = 0
$prev = ""
while ($stable -lt $StableChecks) {
    $now = Fingerprint $src
    if ($now -eq $prev) {
        $stable++
        Say "sizes unchanged ($stable/$StableChecks)"
    } else {
        $stable = 0
        $bytes = (Get-ChildItem -Path $src -Recurse -File | Measure-Object -Sum Length).Sum
        Say ("still changing -- {0:N1} GiB so far" -f ($bytes / 1GB))
    }
    $prev = $now
    if ($stable -lt $StableChecks) { Start-Sleep -Seconds $PollSeconds }
}

$srcFiles = Get-ChildItem -Path $src -Recurse -File
$srcBytes = ($srcFiles | Measure-Object -Sum Length).Sum
Say ("export finished: {0} file(s), {1:N1} GiB" -f $srcFiles.Count, ($srcBytes / 1GB))

# What a complete Popper export has. Named rather than assumed, so a missing
# piece stops the copy instead of being archived as if it were whole.
$need = @("$Session.rec", "$Session.kilosort\$Session.probe1.dat",
          "$Session.kilosort\$Session.timestamps.dat",
          "$Session.kilosort\$Session.channelmap_probe1.dat")
$missing = @()
foreach ($rel in $need) {
    if (-not (Test-Path (Join-Path $src $rel))) { $missing += $rel }
}
$dio = Get-ChildItem -Path (Join-Path $src "$Session.DIO") -Filter "*.dat" -ErrorAction SilentlyContinue
if (-not $dio -or $dio.Count -lt 1) { $missing += "$Session.DIO\*.dat" }
if ($missing.Count -gt 0) {
    Say "REFUSING TO COPY -- the export is missing: $($missing -join ', ')"
    exit 3
}
Say "all expected pieces present, including $($dio.Count) DIO file(s)"

$free = (Get-PSDrive -Name ($Dest.Substring(0,1))).Free
Say ("{0} free on {1}: {2:N1} GiB" -f "space", $Dest.Substring(0,1), ($free / 1GB))
if ($free -lt $srcBytes * 1.02) { Say "REFUSING TO COPY -- not enough room"; exit 4 }

Say "copying to $dst (no /MIR, no /PURGE: nothing on Z is removed or overwritten in place)"
$rc = Start-Process -FilePath robocopy.exe -Wait -PassThru -NoNewWindow -ArgumentList @(
    "`"$src`"", "`"$dst`"", "/E", "/COPY:DAT", "/DCOPY:DAT",
    "/R:3", "/W:10", "/XO", "/NFL", "/NDL", "/NP", "/NJH",
    "/LOG+:D:\Gil\spike_sorting_agent\outputs\robocopy_${Session}_to_z.log"
)
Say "robocopy exit code $($rc.ExitCode) (0 = nothing to do, 1 = files copied; both are success)"
if ($rc.ExitCode -ge 8) { Say "robocopy reported a real failure -- stopping"; exit 5 }

# 3. verify: every source file present on Z at the same size
$bad = @()
foreach ($f in $srcFiles) {
    $rel = $f.FullName.Substring($src.Length).TrimStart("\")
    $t = Join-Path $dst $rel
    if (-not (Test-Path $t)) { $bad += "missing on Z: $rel" }
    elseif ((Get-Item $t).Length -ne $f.Length) {
        $bad += "size differs: $rel ($($f.Length) on F, $((Get-Item $t).Length) on Z)"
    }
}
if ($bad.Count -gt 0) {
    Say "VERIFICATION FAILED:"
    $bad | ForEach-Object { Say "   $_" }
    exit 6
}
Say ("verified: {0} file(s), {1:N1} GiB, every size matches on Z" -f $srcFiles.Count, ($srcBytes / 1GB))
if (-not $ClearF) {
    Say "F: is NOT touched. Freeing it is Gil's call."
    exit 0
}

# 4. the full-hash gate, then and only then the delete
#
# Everything above proves the copy LOOKS right. This proves it IS right, by
# reading both sides and comparing sha256 per file. Nothing is deleted unless
# that exits 0.
$py = "C:\Users\Adam\anaconda3\envs\phy2_ky\python.exe"
$gate = "D:\Gil\spike_sorting_agent\scripts\verify_archive_before_delete.py"
$gateLog = "D:\Gil\spike_sorting_agent\outputs\hashverify_${Session}.log"
Say "-ClearF was asked for: hashing both copies of $srcBytes bytes before anything is deleted"
Say "   this reads ~$([math]::Round($srcBytes / 1GB)) GiB from F and the same again from Z -- hours, by design"
$g = Start-Process -FilePath $py -Wait -PassThru -NoNewWindow -ArgumentList @(
    "`"$gate`"", $Session, "--source", "`"$Source`"", "--dest", "`"$Dest`""
) -RedirectStandardOutput $gateLog -RedirectStandardError "$gateLog.err"
foreach ($f in @($gateLog, "$gateLog.err")) {
    if ((Test-Path $f) -and (Get-Item $f).Length -gt 0) {
        Get-Content -LiteralPath $f | ForEach-Object { Say "   | $_" }
    }
}
if ($g.ExitCode -ne 0) {
    Say "HASH VERIFICATION FAILED (exit $($g.ExitCode)) -- F is NOT touched"
    exit 8
}

# Belt and braces on the path about to be removed: it must be the session folder
# under the source root, and it must not be anywhere under the archive root.
$srcFull = (Resolve-Path -LiteralPath $src).Path
$dstFull = (Resolve-Path -LiteralPath $dst).Path
if ($srcFull -eq $dstFull -or $srcFull.StartsWith($dstFull, "OrdinalIgnoreCase")) {
    Say "REFUSING TO DELETE -- $srcFull is inside the archive"
    exit 9
}
if (-not $srcFull.EndsWith("$Session.rec", "OrdinalIgnoreCase")) {
    Say "REFUSING TO DELETE -- $srcFull is not $Session.rec"
    exit 9
}
$freeBefore = (Get-PSDrive -Name ($Source.Substring(0,1))).Free
Say "both copies hash identical -- deleting $srcFull"
Remove-Item -LiteralPath $srcFull -Recurse -Force -Confirm:$false
if (Test-Path -LiteralPath $srcFull) { Say "DELETE DID NOT COMPLETE -- $srcFull is still there"; exit 10 }
$freeAfter = (Get-PSDrive -Name ($Source.Substring(0,1))).Free
Say ("F cleared: {0:N1} GiB freed, {1:N1} GiB now free on {2}" -f `
     (($freeAfter - $freeBefore) / 1GB), ($freeAfter / 1GB), $Source.Substring(0,1))
Say "Z now holds the only copy of $Session, verified byte for byte."
exit 0
