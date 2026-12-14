param(
    [string]$RunName = 'full_20261206_212103',
    [switch]$PlanOnly
)
$ErrorActionPreference = 'Stop'
if ($RunName -notmatch '^full_\d{8}_\d{6}$') { throw 'Invalid full run name.' }
$destination = Join-Path $PSScriptRoot "downloaded\$RunName"
$remoteRun = "weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments/joint_spatiotemporal_v1/runs/$RunName"
$remoteFiles = @("$remoteRun/suite_result.json", "$remoteRun/partial_results.json", "$remoteRun/plan.json", "$remoteRun/conclusions.txt", "$remoteRun.log")
if ($PlanOnly) {
    Write-Host "Destination: $destination"
    $remoteFiles | ForEach-Object { Write-Host $_ }
    Write-Host 'JOINT_DOWNLOAD_PLAN_OK: 5 summary/log files; per-frame evidence stays on server.'
    return
}
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
New-Item -ItemType Directory -Force -Path $destination | Out-Null
Write-Host 'Downloading completed run summaries and main log; no GPU evaluation starts.'
$ErrorActionPreference = 'Continue'
& $scpExe -o ConnectTimeout=15 -o ConnectionAttempts=1 -P 8022 @remoteFiles $destination
$downloadExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($downloadExit -ne 0) { throw 'Results download failed; inspect the SCP diagnostics above.' }
Write-Host "JOINT_RESULTS_DOWNLOADED: $destination"
Write-Host 'Complete predictions.zip and frames.jsonl remain in each server case directory.'
