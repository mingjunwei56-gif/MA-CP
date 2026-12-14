$ErrorActionPreference = 'Stop'
$runName = 'full_20261128_003539'
$destination = Join-Path $PSScriptRoot "downloaded/$runName"
New-Item -ItemType Directory -Force -Path $destination | Out-Null
$remoteRoot = "weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments/pose_sensitivity_v1/runs/$runName"
$remoteFiles = @("$remoteRoot/suite_result.json", "$remoteRoot/factor_summary.json", "$remoteRoot/partial_results.json", "$remoteRoot/plan.json")
& scp.exe -P 8022 @remoteFiles $destination
if ($LASTEXITCODE -ne 0) { throw 'Results download failed; inspect scp diagnostics above.' }
Write-Output "RESULTS_DOWNLOADED: $destination"
