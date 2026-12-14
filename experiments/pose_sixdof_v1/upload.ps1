$ErrorActionPreference = 'Stop'
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
python "$PSScriptRoot\se3_release.py" --pack
if ($LASTEXITCODE -ne 0) { throw 'Local verification/packing failed.' }
$archive = Join-Path $PSScriptRoot 'pose_sixdof_v1_20261208.tar.gz'
Write-Host 'Uploading isolated baseline. Upload does not start GPU evaluation.'
& $scpExe -o ConnectTimeout=15 -o ConnectionAttempts=1 -P 8022 $archive 'weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments/'
if ($LASTEXITCODE -ne 0) { throw 'Upload failed; see the preceding SCP diagnostic.' }
Write-Host 'SIXDOF_UPLOAD_OK'
Write-Host 'Server cosdh environment: cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments && tar -xzf pose_sixdof_v1_20261208.tar.gz && python pose_sixdof_v1/launch_full.py'
