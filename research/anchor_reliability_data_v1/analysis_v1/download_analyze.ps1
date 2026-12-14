$ErrorActionPreference = 'Stop'
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
python "$PSScriptRoot\analysis_release.py"
if ($LASTEXITCODE -ne 0) { throw 'Local analysis release verification failed.' }
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$destination = Join-Path $PSScriptRoot "downloaded\pilot_20261207_061436\download_$stamp"
New-Item -ItemType Directory -Path $destination -ErrorAction Stop | Out-Null
Write-Host 'Downloading the completed data pilot; no server GPU work or training starts.'
$ErrorActionPreference = 'Continue'
& $scpExe -o ConnectTimeout=15 -o ConnectionAttempts=1 -P 8022 'weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/anchor_reliability_data_v1/runs/pilot_20261207_061436/*' "$destination/"
$downloadExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($downloadExit -ne 0) { throw "Download failed. Partial evidence retained at: $destination" }
python -u "$PSScriptRoot\analyze.py" --input-run $destination
if ($LASTEXITCODE -ne 0) { throw "Evidence verification/analysis failed. Download retained at: $destination" }
Write-Host 'RELIABILITY_DOWNLOAD_AND_DIAGNOSIS_OK'
