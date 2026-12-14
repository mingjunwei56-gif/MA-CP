$ErrorActionPreference = 'Stop'
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
python "$PSScriptRoot\run_diagnostic.py" --task plan
if ($LASTEXITCODE -ne 0) { throw 'Local diagnostic release verification failed.' }
$target = 'weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/'
Write-Host 'Uploading isolated all-open diagnostic; no training or remote job starts on upload.'
& $scpExe -P 8022 -r "$PSScriptRoot" $target
if ($LASTEXITCODE -ne 0) { throw 'Diagnostic upload failed.' }
Write-Host 'JOINT_DIAGNOSTIC_UPLOAD_OK'
