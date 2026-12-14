$ErrorActionPreference = 'Stop'
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
python "$PSScriptRoot\object_release.py" --pack
if ($LASTEXITCODE -ne 0) { throw 'Object-anchor release verification/packing failed.' }
$archive = Join-Path $PSScriptRoot 'object_anchor_reference_v1_20261208_dtypefix.tar.gz'
Write-Host 'Uploading frozen-local-detector capture only. Upload does not start GPU work or training.'
$ErrorActionPreference = 'Continue'
& $scpExe -o ConnectTimeout=15 -o ConnectionAttempts=1 -P 8022 $archive 'weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/'
$uploadExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($uploadExit -ne 0) { throw 'Upload failed. Inspect preceding SCP output.' }
Write-Host 'OBJECT_ANCHOR_UPLOAD_OK'
Write-Host 'Server cosdh environment: cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research && tar -xzf object_anchor_reference_v1_20261208_dtypefix.tar.gz && python -u object_anchor_reference_v1/collect_objects.py --task collect'
