$ErrorActionPreference = 'Stop'
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
python "$PSScriptRoot\run_joint.py" --task plan
if ($LASTEXITCODE -ne 0) { throw 'Local joint sender release verification failed.' }
$target = 'weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/'
Write-Host 'Uploading isolated joint_sender_v1; upload does not start training.'
& $scpExe -P 8022 -r "$PSScriptRoot" $target
if ($LASTEXITCODE -ne 0) { throw 'Joint sender upload failed.' }
Write-Host 'JOINT_SENDER_UPLOAD_OK'
