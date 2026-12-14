$ErrorActionPreference = 'Stop'
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
$target = 'weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/'
Write-Host 'Uploading semantic_increment_v1 only. Original CoSDH, codecs and past results are preserved. No job is launched by upload.'
& $scpExe -P 8022 -r "$PSScriptRoot" $target
if ($LASTEXITCODE -ne 0) { throw 'Semantic increment upload failed; no job started.' }
Write-Host 'SEMANTIC_INCREMENT_UPLOAD_OK'
