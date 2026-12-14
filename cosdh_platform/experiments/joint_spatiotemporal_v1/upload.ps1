$ErrorActionPreference = 'Stop'
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
python "$PSScriptRoot\release.py" --pack
if ($LASTEXITCODE -ne 0) { throw 'Local release verification/packing failed.' }
$archive = Join-Path $PSScriptRoot 'joint_spatiotemporal_v1_20261206.tar.gz'
Write-Host 'Uploading independent joint baseline. Upload does not start GPU evaluation.'
& $scpExe -o ConnectTimeout=15 -o ConnectionAttempts=1 -P 8022 $archive 'weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments/'
if ($LASTEXITCODE -ne 0) { throw 'Upload failed; the preceding SCP diagnostic identifies the cause.' }
Write-Host 'JOINT_SPATIOTEMPORAL_UPLOAD_OK'
Write-Host 'Server cosdh environment: cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments && tar -xzf joint_spatiotemporal_v1_20261206.tar.gz && python -u joint_spatiotemporal_v1/run.py --stage smoke'
