$ErrorActionPreference = 'Stop'
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
python "$PSScriptRoot\diagnostic_release.py" --pack
if ($LASTEXITCODE -ne 0) { throw 'Local diagnostic release verification/packing failed.' }
$archive = Join-Path $PSScriptRoot 'selection_alignment_diagnostic_v1_20261207.tar.gz'
Write-Host 'Uploading isolated offline diagnosis. No GPU evaluation starts on upload.'
$ErrorActionPreference = 'Continue'
& $scpExe -o ConnectTimeout=15 -o ConnectionAttempts=1 -P 8022 $archive 'weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments/'
$uploadExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($uploadExit -ne 0) { throw 'Upload failed; inspect the preceding SCP diagnostics.' }
Write-Host 'SELECTION_ALIGNMENT_UPLOAD_OK'
Write-Host 'Server cosdh environment: cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments && tar -xzf selection_alignment_diagnostic_v1_20261207.tar.gz && python -u selection_alignment_diagnostic_v1/run_diagnostic.py --task smoke'
