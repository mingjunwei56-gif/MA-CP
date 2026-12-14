$ErrorActionPreference = 'Stop'
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
python "$PSScriptRoot\release.py" --pack
if ($LASTEXITCODE -ne 0) { throw 'Local release verification/packing failed.' }
$archive = Join-Path $PSScriptRoot 'summary_spatial_error_v1_20261205.tar.gz'
$target = 'weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/'
Write-Host 'Uploading isolated summary spatial error release. Upload does not start evaluation.'
& $scpExe -P 8022 $archive $target
if ($LASTEXITCODE -ne 0) { throw 'Summary spatial error upload failed.' }
Write-Host 'SUMMARY_SPATIAL_UPLOAD_OK'
Write-Host 'Server command (cosdh environment):'
Write-Host 'tar -xzf /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/summary_spatial_error_v1_20261205.tar.gz -C /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1 && python -u /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/summary_spatial_error_v1/run_error.py --task smoke'
