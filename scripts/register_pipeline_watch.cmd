@echo off
REM Re-register the every-two-days pipeline watch with Windows Task Scheduler.
REM
REM Run this if the task is ever deleted, or on a new machine. It is idempotent:
REM /F overwrites an existing task of the same name rather than erroring.
REM
REM The task only LOOKS -- it never uploads, submits, copies or deletes -- so it is
REM safe to leave running during a recording or a transfer. It appends to
REM outputs\pipeline_watch_report.txt.
REM
REM Read the latest report with:
REM   powershell -c "Get-Content D:\Gil\spike_sorting_agent\outputs\pipeline_watch_report.txt -Tail 80"
schtasks /Create /TN "GilSortingPipelineWatch" ^
  /TR "powershell.exe -NoProfile -ExecutionPolicy Bypass -File \"D:\Gil\spike_sorting_agent\scripts\pipeline_watch.ps1\"" ^
  /SC DAILY /MO 2 /ST 09:20 /F
schtasks /Query /TN "GilSortingPipelineWatch" /FO LIST
