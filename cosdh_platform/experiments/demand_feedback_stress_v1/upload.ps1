$ErrorActionPreference = 'Stop'
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
python "$PSScriptRoot\stress_release.py" --pack
if ($LASTEXITCODE -ne 0) { throw 'Local release verification/packing failed.' }
$archive = Join-Path $PSScriptRoot 'demand_feedback_stress_v1_20261209.tar.gz'
Write-Host 'Uploading independent larger-error demand experiment. Upload does not start GPU evaluation.'
& $scpExe -o ConnectTimeout=15 -o ConnectionAttempts=1 -P 8022 $archive 'weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments/'
if ($LASTEXITCODE -ne 0) { throw 'Upload failed; see the preceding SCP diagnostic.' }
Write-Host 'DEMAND_STRESS_UPLOAD_OK'
Write-Host 'Server cosdh environment: cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments && tar -xzf demand_feedback_stress_v1_20261209.tar.gz && python demand_feedback_stress_v1/launch.py'
