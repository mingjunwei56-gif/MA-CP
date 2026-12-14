$ErrorActionPreference = 'Stop'
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
python "$PSScriptRoot\capture_release.py" --pack
if ($LASTEXITCODE -ne 0) { throw 'Local capture verification or packing failed.' }
$archive = Join-Path $PSScriptRoot 'anchor_capture_v1_20261207.tar.gz'
Write-Host 'Uploading observer only. Original algorithm is not overwritten; upload starts no GPU work.'
$ErrorActionPreference = 'Continue'
& $scpExe -o ConnectTimeout=15 -o ConnectionAttempts=1 -P 8022 $archive 'weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/anchor_summary_v1/'
$uploadExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($uploadExit -ne 0) { throw 'Upload failed. Inspect preceding SCP output.' }
Write-Host 'ANCHOR_CAPTURE_UPLOAD_OK'
Write-Host 'Server cosdh environment: cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/anchor_summary_v1 && tar -xzf anchor_capture_v1_20261207.tar.gz && python -u capture_v1/run_capture.py --task smoke'
