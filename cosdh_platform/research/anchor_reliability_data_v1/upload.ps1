$ErrorActionPreference = 'Stop'
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
python "$PSScriptRoot\data_release.py" --pack
if ($LASTEXITCODE -ne 0) { throw 'Reliability data release verification/packing failed.' }
$archive = Join-Path $PSScriptRoot 'anchor_reliability_data_v1_20261207.tar.gz'
Write-Host 'Uploading independent data sampler. No GPU work or training starts on upload.'
$ErrorActionPreference = 'Continue'
& $scpExe -o ConnectTimeout=15 -o ConnectionAttempts=1 -P 8022 $archive 'weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/'
$uploadExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($uploadExit -ne 0) { throw 'Upload failed. Inspect preceding SCP output.' }
Write-Host 'RELIABILITY_DATA_UPLOAD_OK'
Write-Host 'Server cosdh environment: cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research && tar -xzf anchor_reliability_data_v1_20261207.tar.gz && python -u anchor_reliability_data_v1/collect_samples.py --task collect'
