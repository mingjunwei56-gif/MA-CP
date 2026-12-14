$ErrorActionPreference = 'Stop'
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
$target = 'weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/'
Write-Host 'Uploading isolated budget130_v1. Existing models and results are preserved; training is not started by upload.'
& $scpExe -P 8022 -r "$PSScriptRoot" $target
if ($LASTEXITCODE -ne 0) { throw 'Budget130 upload failed. No training was started.' }
Write-Host 'BUDGET130_UPLOAD_OK'
