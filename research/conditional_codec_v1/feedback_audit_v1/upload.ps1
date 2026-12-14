$ErrorActionPreference = 'Stop'
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
$target = 'weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/'
Write-Host 'Uploading isolated feedback_audit_v1 only. Existing training, models and evaluation results are preserved.'
& $scpExe -P 8022 -r "$PSScriptRoot" $target
if ($LASTEXITCODE -ne 0) { throw 'Feedback audit upload failed; no evaluation was started.' }
Write-Host 'FEEDBACK_AUDIT_UPLOAD_OK'
