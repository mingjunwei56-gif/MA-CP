$ErrorActionPreference = 'Stop'
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
python "$PSScriptRoot\release.py" --pack
if ($LASTEXITCODE -ne 0) { throw 'Local release verification or packing failed.' }
$archive = Join-Path $PSScriptRoot 'anchor_summary_v1_20261207.tar.gz'
Write-Host 'Uploading isolated geometry prototype. Upload does not start GPU evaluation.'
$ErrorActionPreference = 'Continue'
& $scpExe -o ConnectTimeout=15 -o ConnectionAttempts=1 -P 8022 $archive 'weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/'
$uploadExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($uploadExit -ne 0) { throw 'Upload failed. Inspect the preceding SCP output.' }
Write-Host 'ANCHOR_SUMMARY_UPLOAD_OK'
Write-Host 'Server cosdh environment: cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research && tar -xzf anchor_summary_v1_20261207.tar.gz && python -u anchor_summary_v1/run_geometry.py --task smoke'
