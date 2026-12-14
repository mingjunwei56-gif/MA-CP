$ErrorActionPreference = 'Stop'
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
python "$PSScriptRoot\analysis_release.py"
if ($LASTEXITCODE -ne 0) { throw 'Shape analysis release verification failed.' }
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$destination = Join-Path $PSScriptRoot "downloaded\download_$stamp"
New-Item -ItemType Directory -Path $destination -ErrorAction Stop | Out-Null
Write-Host 'Downloading completed geometry capture and reproduced pilot; no server computation starts.'
$ErrorActionPreference = 'Continue'
& $scpExe -r -o ConnectTimeout=15 -o ConnectionAttempts=1 -P 8022 'weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/anchor_geometry_patch_v1/runs/capture_20261207_081531' "$destination/"
$downloadExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($downloadExit -ne 0) { throw "Download failed. Partial evidence retained at: $destination" }
$capture = Join-Path $destination 'capture_20261207_081531'
python -u "$PSScriptRoot\run_shape_analysis.py" --input-capture $capture
if ($LASTEXITCODE -ne 0) { throw "Capture verification/shape analysis failed. Download retained at: $capture" }
Write-Host 'GEOMETRY_DOWNLOAD_AND_SHAPE_ANALYSIS_OK'
