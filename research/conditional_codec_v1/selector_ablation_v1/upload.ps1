$ErrorActionPreference = 'Stop'
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
$target = 'weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/'
python "$PSScriptRoot\run_control.py" --task plan
if ($LASTEXITCODE -ne 0) { throw 'Local release check failed.' }
Write-Host 'Uploading isolated selector control; upload does not launch training.'
& $scpExe -P 8022 -r "$PSScriptRoot" $target
if ($LASTEXITCODE -ne 0) { throw 'Upload failed; no job launched.' }
Write-Host 'SELECTOR_ABLATION_UPLOAD_OK'
