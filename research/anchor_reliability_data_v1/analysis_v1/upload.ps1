$ErrorActionPreference = 'Stop'
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
python "$PSScriptRoot\analysis_release.py" --pack
if ($LASTEXITCODE -ne 0) { throw 'Analysis packing failed.' }
$archive = Join-Path $PSScriptRoot 'reliability_analysis_v1_20261207.tar.gz'
$ErrorActionPreference = 'Continue'
& $scpExe -o ConnectTimeout=15 -o ConnectionAttempts=1 -P 8022 $archive 'weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/anchor_reliability_data_v1/'
$uploadExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($uploadExit -ne 0) { throw 'Upload failed. Inspect preceding SCP output.' }
Write-Host 'RELIABILITY_ANALYSIS_UPLOAD_OK; no GPU work/training started.'
Write-Host 'Server alternative: cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/anchor_reliability_data_v1 && tar -xzf reliability_analysis_v1_20261207.tar.gz && python -u analysis_v1/analyze.py --input-run runs/pilot_20261207_061436'
